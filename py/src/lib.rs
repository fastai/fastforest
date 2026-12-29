use arrow_array::RecordBatch;
use arrow_pyarrow::PyArrowType;
use ndarray::{Array2, ArrayView2};

use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyString};

use fastforest::{
    ClassifierForest, Config, EncodedData, Encoder, EncoderOptions, Encoding, FileFitOptions, FitOptions, Forest, ForestError, MaxFeatures, ModelRef,
    MultiLabelSplit, SavedModel, SavedValue, StatTarget, Task, plan_fit,
};
const PREDICTION_BLOCK_BYTES: usize = 64 << 20;

fn prediction_block_rows(rows: usize, features: usize, outputs: usize) -> usize {
    let bytes_per_row = 4 * (features + outputs).max(1);
    (PREDICTION_BLOCK_BYTES / bytes_per_row).max(1_024).min(rows.max(1))
}

fn predict_encoded<T>(
    encoder: &Encoder, batch: &RecordBatch, outputs: usize, predict: impl Fn(ArrayView2<'_, f32>) -> Result<Vec<T>, ForestError>
) -> Result<Vec<T>, ForestError> {
    let rows = batch.num_rows();
    if rows == 0 { return Err(ForestError::new("X must contain at least one row")); }
    let block_rows = prediction_block_rows(rows, encoder.n_features(), outputs);
    let mut result = Vec::with_capacity(rows * outputs);
    for start in (0..rows).step_by(block_rows) {
        let n_rows = block_rows.min(rows - start);
        let block = encoder.transform_arrow(&batch.slice(start, n_rows))?;
        result.extend(predict(block.view())?);
    }
    Ok(result)
}

struct PySaved(SavedValue);

fn py_scalar(obj: &Bound<'_, PyAny>) -> PyResult<Option<SavedValue>> {
    Ok(if obj.is_none() { Some(SavedValue::Null) }
    else if obj.is_instance_of::<PyBool>() { Some(SavedValue::Bool(obj.extract()?)) }
    else if obj.is_instance_of::<PyInt>() { Some(SavedValue::Int(obj.extract()?)) }
    else if obj.is_instance_of::<PyFloat>() { Some(SavedValue::Float(obj.extract()?)) }
    else if obj.is_instance_of::<PyString>() { Some(SavedValue::Text(obj.extract()?)) }
    else { None })
}

impl<'a, 'py> FromPyObject<'a, 'py> for PySaved {
    type Error = PyErr;
    fn extract(obj: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if let Some(v) = py_scalar(&obj)? { return Ok(Self(v)); }
        let generic = obj.py().import("numpy")?.getattr("generic")?;
        if obj.is_instance(&generic)? && let Some(v) = py_scalar(&obj.call_method0("item")?)? { return Ok(Self(v)); }
        Err(PyTypeError::new_err(format!("model metadata value {obj:?} is not a portable scalar")))
    }
}

impl<'py> IntoPyObject<'py> for PySaved {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;
    fn into_pyobject(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        Ok(match self.0 {
            SavedValue::Null => py.None().into_bound(py), SavedValue::Bool(v) => v.into_pyobject(py)?.to_owned().into_any(),
            SavedValue::Int(v) => v.into_pyobject(py)?.into_any(), SavedValue::Float(v) => v.into_pyobject(py)?.into_any(),
            SavedValue::Text(v) => v.into_pyobject(py)?.into_any()
        })
    }
}

fn unwrap_saved(values: Vec<PySaved>) -> Vec<SavedValue> { values.into_iter().map(|v| v.0).collect() }

fn unwrap_params(parameters: Vec<(String, PySaved)>) -> Vec<(String, SavedValue)> { parameters.into_iter().map(|(k, v)| (k, v.0)).collect() }

#[pyfunction(name = "_fit_plan")]
#[pyo3(signature = (n_rows, n_trees, bootstrap_fraction, bootstrap_max, replacement, oob, output_dimensions, classification))]
#[allow(clippy::too_many_arguments)]
fn py_fit_plan(
    n_rows: usize, n_trees: Option<usize>, bootstrap_fraction: Option<f32>, bootstrap_max: Option<usize>, replacement: Option<bool>, oob: bool,
    output_dimensions: usize, classification: bool) -> PyResult<(usize, usize, usize, bool)> {
    let plan = plan_fit(n_rows, n_trees, bootstrap_fraction, bootstrap_max, replacement, oob, output_dimensions, classification).map_err(value_error)?;
    Ok((plan.n_trees, plan.rows_per_tree, plan.pool_rows, plan.replacement))
}

#[pyfunction(name = "_sample_indices")]
#[pyo3(signature = (n_rows, sample_rows, seed=None, stream=0))]
fn py_sample_indices<'py>(py: Python<'py>, n_rows: usize, sample_rows: usize, seed: Option<u64>, stream: u64) -> Bound<'py, PyArray1<usize>> {
    fastforest::uniform_sample_indices(n_rows, sample_rows.min(n_rows), seed, stream).into_pyarray(py)
}

#[pyfunction(name = "_defaults")]
fn py_defaults(py: Python<'_>, classification: bool) -> PyResult<Py<PyDict>> {
    let opts = FileFitOptions::for_task(if classification { Task::Classification } else { Task::Regression });
    let result = PyDict::new(py);
    for (k, v) in opts.parameters() { result.set_item(k, PySaved(v))?; }
    if let MaxFeatures::CappedSqrt(fraction) = opts.config.max_features {
        result.set_item("capped_sqrt_fraction", fraction.to_string().parse::<f64>().unwrap())?;
    }
    Ok(result.unbind())
}

type PyExplanation<'py> = (Bound<'py, PyArray1<f32>>, f32, Bound<'py, PyArray2<f32>>);
/// Name, whether numeric, cardinality, whether all integers, whether training had missing values, median, encodings and input positions.
type PyColumn<'py> = (String, bool, usize, bool, bool, Bound<'py, PyAny>, Vec<(&'static str, u8)>, Vec<usize>);
type PyOob<'py> = (Bound<'py, PyAny>, Bound<'py, PyArray1<u32>>, Bound<'py, PyArray1<usize>>);
type PyLoadedModel = (bool, PyEncoder, PyForest, Vec<(String, PySaved)>, Vec<PySaved>);

#[pyfunction(name = "_load_model")]
fn py_load_model(py: Python<'_>, path: String) -> PyResult<PyLoadedModel> {
    let params = |p: Vec<(String, SavedValue)>| p.into_iter().map(|(k, v)| (k, PySaved(v))).collect();
    Ok(match py.detach(|| SavedModel::load(path)).map_err(value_error)? {
        SavedModel::Regression { encoder, forest, parameters } => {
            (false, PyEncoder { inner: encoder }, PyForest { inner: NativeForest::Regression(forest) }, params(parameters), Vec::new())
        }
        SavedModel::Classification { encoder, forest, parameters, classes } => (true, PyEncoder { inner: encoder },
            PyForest { inner: NativeForest::Classification(forest) }, params(parameters), classes.into_iter().map(PySaved).collect()),
    })
}

fn value_error(error: ForestError) -> PyErr { PyValueError::new_err(error.to_string()) }

fn parse_max_features(obj: &Bound<'_, PyAny>, default: MaxFeatures) -> PyResult<MaxFeatures> {
    let err = || PyValueError::new_err("max_features must be 'capped_sqrt', 'sqrt', or a float in (0, 1]");
    if obj.is_instance_of::<PyString>() {
        return match obj.extract::<String>()?.as_str() { "capped_sqrt" => Ok(default), "sqrt" => Ok(MaxFeatures::Sqrt), _ => Err(err()) };
    }
    let val = if obj.is_instance_of::<PyFloat>() { Some(obj.extract::<f64>()?) }
    else if obj.is_instance(&obj.py().import("numpy")?.getattr("floating")?)? { Some(obj.call_method0("item")?.extract::<f64>()?) }
    else { None };
    val.map(|v| v as f32).filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0).map(MaxFeatures::Fraction).ok_or_else(err)
}

#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct PyEncoderOptions {
    target_statistics: bool, min_rows_per_level: usize, min_stat_agreement: f32, stat_components: usize, frequency: bool, natural_sort: bool
}

#[pyclass(name = "EncodedData", frozen)]
struct PyEncodedData { inner: EncodedData }

#[pymethods]
impl PyEncodedData {
    #[getter]
    fn n_columns(&self) -> usize { self.inner.n_columns() }

    #[getter]
    fn n_projected(&self) -> usize { self.inner.n_projected() }
}

#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct PyBatchConfig {
    n_trees: usize, min_node_size: usize, bootstrap_fraction: Option<f32>, bootstrap_max: Option<usize>, sample_rows: Option<usize>, replacement: bool,
    max_node_samples: usize, max_cuts: Option<usize>, split_prior_rows: f32, class_weight_power: f32, cutoff_divisor: f32, seed: Option<u64>, oob: bool,
    random_splitter: bool, max_features: Py<PyAny>, max_labels: Option<usize>, multilabel_split: String
}

impl PyBatchConfig {
    fn into_config(self, py: Python<'_>, default_max_features: MaxFeatures) -> PyResult<Config> {
        let max_features = parse_max_features(self.max_features.bind(py), default_max_features)?;
        Ok(Config { n_trees: self.n_trees, min_node_size: self.min_node_size, bootstrap_fraction: self.bootstrap_fraction, bootstrap_max: self.bootstrap_max,
            sample_rows: self.sample_rows, replacement: self.replacement, max_node_samples: self.max_node_samples, max_cuts: self.max_cuts,
            split_prior_rows: self.split_prior_rows, class_weight_power: self.class_weight_power, cutoff_divisor: self.cutoff_divisor, seed: self.seed,
            oob: self.oob, random_splitter: self.random_splitter, max_features, max_labels: self.max_labels,
            multilabel_split: MultiLabelSplit::parse(&self.multilabel_split).map_err(value_error)? })
    }
}

fn parse_configs(py: Python<'_>, configs: Vec<PyBatchConfig>, classification: bool) -> PyResult<Vec<Config>> {
    let default_max_features = if classification { Config::classification().max_features } else { Config::default().max_features };
    configs.into_iter().map(|config| config.into_config(py, default_max_features)).collect()
}

#[pyclass(name = "Encoder", frozen)]
struct PyEncoder { inner: Encoder }

#[pymethods]
impl PyEncoder {
    #[staticmethod]
    #[pyo3(signature = (batch, markers, allow_new_missing, date_columns, seed, y=None, y_class=None, y_multilabel=None, *, stats=None, order_column=None, agreement_sample_rows=None))]
    #[allow(clippy::too_many_arguments)]
    fn fit(
        py: Python<'_>, batch: PyArrowType<RecordBatch>, markers: Vec<PySaved>, allow_new_missing: bool, date_columns: Option<Vec<(usize, String)>>,
        seed: Option<u64>, y: Option<PyReadonlyArray1<'_, f32>>, y_class: Option<(PyReadonlyArray1<'_, u32>, usize)>,
        y_multilabel: Option<(PyReadonlyArray2<'_, u8>, Option<PyReadonlyArray1<'_, f32>>)>, stats: Option<PyEncoderOptions>, order_column: Option<usize>,
        agreement_sample_rows: Option<usize>) -> PyResult<(Self, PyEncodedData)> {
        let markers = unwrap_saved(markers);
        let y_slice = y.as_ref().map(PyReadonlyArray1::as_slice).transpose()?;
        let y_class_slice = y_class.as_ref().map(|(y, k)| y.as_slice().map(|s| (s, *k))).transpose()?;
        let y_ml_view = y_multilabel.as_ref().map(|(y, _)| y.as_array());
        let y_ml_std = y_ml_view.as_ref().map(|a| a.as_standard_layout());
        let y_ml_weights = y_multilabel.as_ref().and_then(|(_, w)| w.as_ref()).map(PyReadonlyArray1::as_slice).transpose()?;
        let target = match (y_slice, y_class_slice, &y_ml_std) {
            (Some(y), _, _) => Some(StatTarget::Regression(y)), (None, Some((codes, k)), _) => Some(StatTarget::Classes { codes, k }),
            (None, None, Some(arr)) => Some(StatTarget::MultiLabel { labels: arr.as_slice().unwrap(), m: arr.ncols(), weights: y_ml_weights }),
            (None, None, None) => None
        };
        let stats = stats.map_or_else(EncoderOptions::default, |s| EncoderOptions { target_statistics: s.target_statistics,
            min_rows_per_level: s.min_rows_per_level, min_stat_agreement: s.min_stat_agreement, stat_components: s.stat_components, frequency: s.frequency,
            natural_sort: s.natural_sort });
        let options =
            FitOptions { markers: Some(&markers), allow_new_missing, date_columns: date_columns.as_deref(), order_column, agreement_sample_rows, seed, stats };
        let (inner, encoded) = py.detach(|| Encoder::fit_arrow(&batch.0, target, &options)).map_err(value_error)?;
        Ok((Self { inner }, PyEncodedData { inner: encoded }))
    }

    fn transform<'py>(&self, py: Python<'py>, batch: PyArrowType<RecordBatch>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let transformed = py.detach(|| self.inner.transform_arrow(&batch.0)).map_err(value_error)?;
        Ok(transformed.into_pyarray(py))
    }

    #[pyo3(signature = (batch, columns=None))]
    fn display(&self, py: Python<'_>, batch: PyArrowType<RecordBatch>, columns: Option<Vec<usize>>) -> PyResult<Vec<Vec<PySaved>>> {
        let cols = py.detach(|| self.inner.display_arrow(&batch.0, columns.as_deref())).map_err(value_error)?;
        Ok(cols.into_iter().map(|col| col.into_iter().map(PySaved).collect()).collect())
    }

    #[getter]
    fn columns<'py>(&self, py: Python<'py>) -> PyResult<Vec<PyColumn<'py>>> {
        self.inner.columns_with_inputs().map(|(column, indices)| {
            let median = if column.is_numeric() { column.median_numeric().into_pyobject(py)? } else { column.median_text().into_pyobject(py)? };
            let encodings = column.encodings().iter().map(|encoding| match encoding {
                Encoding::Ordered => ("ordered", 0), Encoding::Statistic(component) => ("stat", *component), Encoding::Counter => ("count", 0)
            }).collect();
            Ok((column.name().to_owned(), column.is_numeric(), column.cardinality(), column.all_int(), column.had_missing(), median, encodings, indices.to_vec()
            ))
        }).collect()
    }

    #[getter]
    fn input_names(&self) -> Vec<String> { self.inner.input_names().to_vec() }

    #[getter]
    fn markers(&self) -> Vec<PySaved> { self.inner.markers().iter().cloned().map(PySaved).collect() }

    #[getter]
    fn date_columns(&self) -> Vec<(usize, String)> { self.inner.date_columns().to_vec() }

    #[getter]
    fn auto_dates(&self) -> bool { self.inner.auto_dates() }
}

enum NativeForest { Regression(Forest), Classification(ClassifierForest) }

#[pyclass(name = "Forest", frozen)]
struct PyForest { inner: NativeForest }

impl PyForest {
    fn regression(&self) -> PyResult<&Forest> {
        match &self.inner { NativeForest::Regression(f) => Ok(f), _ => Err(PyValueError::new_err("operation requires a regression forest")) }
    }

    fn classifier(&self) -> PyResult<&ClassifierForest> {
        match &self.inner { NativeForest::Classification(f) => Ok(f), _ => Err(PyValueError::new_err("operation requires a classification forest")) }
    }

    fn model_ref<'a>(&'a self, encoder: &'a Encoder, parameters: &'a [(String, SavedValue)], classes: &'a [SavedValue]) -> ModelRef<'a> {
        match &self.inner {
            NativeForest::Regression(forest) => ModelRef::Regression { encoder, forest, parameters },
            NativeForest::Classification(forest) => ModelRef::Classification { encoder, forest, parameters, classes },
        }
    }
}

#[pymethods]
impl PyForest {
    #[staticmethod]
    #[pyo3(signature = (x, y, configs, *, oob_rows=None, tracking=None))]
    fn fit(
        py: Python<'_>, x: &PyEncodedData, y: PyReadonlyArray1<'_, f32>, configs: Vec<PyBatchConfig>, oob_rows: Option<usize>,
        tracking: Option<PyReadonlyArray1<'_, usize>>) -> PyResult<Vec<Self>> {
        let configs = parse_configs(py, configs, false)?;
        let (y, tracking) = (y.as_array(), tracking.as_ref().map(PyReadonlyArray1::as_slice).transpose()?);
        let forests = py.detach(|| Forest::fit_batch(&x.inner, y, &configs, oob_rows, tracking)).map_err(value_error)?;
        Ok(forests.into_iter().map(|f| Self { inner: NativeForest::Regression(f) }).collect())
    }

    #[staticmethod]
    #[pyo3(signature = (x, y, n_classes, configs, *, oob_rows=None, tracking=None))]
    fn fit_classification(
        py: Python<'_>, x: &PyEncodedData, y: PyReadonlyArray1<'_, u32>, n_classes: usize, configs: Vec<PyBatchConfig>, oob_rows: Option<usize>,
        tracking: Option<PyReadonlyArray1<'_, usize>>) -> PyResult<Vec<Self>> {
        let configs = parse_configs(py, configs, true)?;
        let (y, tracking) = (y.as_array(), tracking.as_ref().map(PyReadonlyArray1::as_slice).transpose()?);
        let forests = py.detach(|| ClassifierForest::fit_batch(&x.inner, y, n_classes, &configs, oob_rows, tracking)).map_err(value_error)?;
        Ok(forests.into_iter().map(|f| Self { inner: NativeForest::Classification(f) }).collect())
    }

    #[staticmethod]
    #[pyo3(signature = (x, y, configs, *, label_weights=None, oob_rows=None, tracking=None))]
    fn fit_multilabel(
        py: Python<'_>, x: &PyEncodedData, y: PyReadonlyArray2<'_, u8>, configs: Vec<PyBatchConfig>, label_weights: Option<PyReadonlyArray1<'_, f32>>,
        oob_rows: Option<usize>, tracking: Option<PyReadonlyArray1<'_, usize>>) -> PyResult<Vec<Self>> {
        let configs = parse_configs(py, configs, true)?;
        let y = y.as_array();
        let weights = label_weights.as_ref().map(PyReadonlyArray1::as_slice).transpose()?;
        let tracking = tracking.as_ref().map(PyReadonlyArray1::as_slice).transpose()?;
        let forests = py.detach(|| ClassifierForest::fit_multilabel_batch(&x.inner, y, weights, &configs, oob_rows, tracking)).map_err(value_error)?;
        Ok(forests.into_iter().map(|f| Self { inner: NativeForest::Classification(f) }).collect())
    }

    fn combined(&self, other: PyRef<'_, PyForest>) -> PyResult<Self> {
        let inner = match (&self.inner, &other.inner) {
            (NativeForest::Regression(a), NativeForest::Regression(b)) => NativeForest::Regression(a.combined(b).map_err(value_error)?),
            (NativeForest::Classification(a), NativeForest::Classification(b)) => NativeForest::Classification(a.combined(b).map_err(value_error)?),
            _ => return Err(PyValueError::new_err("cannot combine regression and classification forests")),
        };
        Ok(Self { inner })
    }

    fn predict<'py>(&self, py: Python<'py>, x: PyReadonlyArray2<'_, f32>) -> PyResult<Bound<'py, PyAny>> {
        let x = x.as_array();
        Ok(match &self.inner {
            NativeForest::Regression(f) => py.detach(|| f.predict(x)).map_err(value_error)?.into_pyarray(py).into_any(),
            NativeForest::Classification(f) => py.detach(|| f.predict(x)).map_err(value_error)?.into_pyarray(py).into_any(),
        })
    }

    fn predict_encoded<'py>(&self, py: Python<'py>, encoder: &PyEncoder, batch: PyArrowType<RecordBatch>) -> PyResult<Bound<'py, PyAny>> {
        Ok(match &self.inner {
            NativeForest::Regression(f) => {
                py.detach(|| predict_encoded(&encoder.inner, &batch.0, 1, |block| f.predict(block))).map_err(value_error)?.into_pyarray(py).into_any()
            }
            NativeForest::Classification(f) => {
                py.detach(|| predict_encoded(&encoder.inner, &batch.0, 1, |block| f.predict(block))).map_err(value_error)?.into_pyarray(py).into_any()
            }
        })
    }

    fn predict_trees<'py>(&self, py: Python<'py>, x: PyReadonlyArray2<'_, f32>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let forest = self.regression()?;
        let x = x.as_array();
        let predictions = py.detach(|| forest.predict_trees(x)).map_err(value_error)?;
        let predictions = Array2::from_shape_vec((x.nrows(), forest.n_trees()), predictions).expect("prediction matrix has the wrong size");
        Ok(predictions.into_pyarray(py))
    }

    fn explain<'py>(&self, py: Python<'py>, x: PyReadonlyArray2<'_, f32>) -> PyResult<PyExplanation<'py>> {
        let forest = self.regression()?;
        let x = x.as_array();
        let (predictions, bias, contributions) = py.detach(|| forest.explain(x)).map_err(value_error)?;
        let contributions = Array2::from_shape_vec((x.nrows(), forest.n_features()), contributions).expect("contribution matrix has the wrong size");
        Ok((predictions.into_pyarray(py), bias, contributions.into_pyarray(py)))
    }

    fn predict_proba<'py>(&self, py: Python<'py>, x: PyReadonlyArray2<'_, f32>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let forest = self.classifier()?;
        let x = x.as_array();
        let probabilities = py.detach(|| forest.predict_proba(x)).map_err(value_error)?;
        let probabilities = Array2::from_shape_vec((x.nrows(), forest.n_classes()), probabilities).expect("probability matrix has the wrong size");
        Ok(probabilities.into_pyarray(py))
    }

    fn predict_proba_encoded<'py>(&self, py: Python<'py>, encoder: &PyEncoder, batch: PyArrowType<RecordBatch>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let forest = self.classifier()?;
        let classes = forest.n_classes();
        let probabilities = py.detach(|| predict_encoded(&encoder.inner, &batch.0, classes, |block| forest.predict_proba(block))).map_err(value_error)?;
        let probabilities = Array2::from_shape_vec((probabilities.len() / classes, classes), probabilities).expect("probability matrix has the wrong size");
        Ok(probabilities.into_pyarray(py))
    }

    #[pyo3(signature = (path, encoder, parameters, classes=Vec::new()))]
    fn save(&self, py: Python<'_>, path: String, encoder: &PyEncoder, parameters: Vec<(String, PySaved)>, classes: Vec<PySaved>) -> PyResult<()> {
        let (parameters, classes) = (unwrap_params(parameters), unwrap_saved(classes));
        py.detach(|| self.model_ref(&encoder.inner, &parameters, &classes).save(path)).map_err(value_error)
    }

    #[pyo3(signature = (encoder, input, output, batch_size=65_536, proba=false, classes=Vec::new()))]
    #[allow(clippy::too_many_arguments)]
    fn predict_file(
        &self, py: Python<'_>, encoder: &PyEncoder, input: String, output: String, batch_size: usize, proba: bool, classes: Vec<PySaved>) -> PyResult<()> {
        let classes = unwrap_saved(classes);
        let model = self.model_ref(&encoder.inner, &[], &classes);
        py.detach(|| fastforest::predict_file(model, input, output, batch_size, proba)).map_err(value_error)
    }

    #[pyo3(signature = (output, encoder, parameters, classes=Vec::new()))]
    fn compile(&self, py: Python<'_>, output: String, encoder: &PyEncoder, parameters: Vec<(String, PySaved)>, classes: Vec<PySaved>) -> PyResult<()> {
        let (parameters, classes) = (unwrap_params(parameters), unwrap_saved(classes));
        let model = self.model_ref(&encoder.inner, &parameters, &classes);
        py.detach(|| fastforest::compile_model(model, output)).map_err(value_error)
    }

    #[getter]
    fn n_trees(&self) -> usize { match &self.inner { NativeForest::Regression(f) => f.n_trees(), NativeForest::Classification(f) => f.n_trees() } }

    #[getter]
    fn tree_structures(&self) -> Vec<(usize, usize, usize)> {
        match &self.inner { NativeForest::Regression(f) => f.tree_structures(), NativeForest::Classification(f) => f.tree_structures() }
    }

    #[getter]
    fn split_counts_by_depth(&self) -> Option<Vec<Vec<(usize, usize)>>> {
        match &self.inner { NativeForest::Regression(f) => Some(f.split_counts_by_depth()), NativeForest::Classification(_) => None }
    }

    #[getter]
    fn feature_importances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        let values = match &self.inner { NativeForest::Regression(f) => f.feature_importances(), NativeForest::Classification(f) => f.feature_importances() };
        values.to_vec().into_pyarray(py)
    }

    #[getter]
    fn is_multilabel(&self) -> bool { match &self.inner { NativeForest::Regression(_) => false, NativeForest::Classification(f) => f.is_multilabel() } }

    #[getter]
    fn prediction_trees_per_batch(&self) -> PyResult<usize> { Ok(self.classifier()?.prediction_trees_per_batch()) }

    #[getter]
    fn oob<'py>(&self, py: Python<'py>) -> Option<PyOob<'py>> {
        let (oob, classes) = match &self.inner {
            NativeForest::Regression(f) => (f.oob()?, None), NativeForest::Classification(f) => (f.oob()?, Some(f.n_classes()))
        };
        let values = match classes {
            None => oob.values.clone().into_pyarray(py).into_any(), Some(k) => Array2::from_shape_vec((oob.values.len() / k, k), oob.values.clone())
                .expect("OOB probability matrix has the wrong size").into_pyarray(py).into_any()
        };
        Some((values, oob.counts.clone().into_pyarray(py), oob.indices.clone().into_pyarray(py)))
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyForest>()?;
    m.add_class::<PyEncoder>()?;
    m.add_class::<PyEncodedData>()?;
    m.add_function(wrap_pyfunction!(py_fit_plan, m)?)?;
    m.add_function(wrap_pyfunction!(py_sample_indices, m)?)?;
    m.add_function(wrap_pyfunction!(py_defaults, m)?)?;
    m.add_function(wrap_pyfunction!(py_load_model, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
