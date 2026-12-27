use arrow_array::RecordBatch;
use arrow_pyarrow::PyArrowType;
use ndarray::{Array2, ArrayView2};

use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyString};

use fastforest::{
    ClassifierForest, Config, Encoder, EncoderOptions, Encoding, Forest, ForestError, MaxFeatures, ModelRef, MultiLabelSplit, SavedModel, SavedValue,
    StatContext, StatTarget, Trend, plan_fit,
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
    let config = if classification { Config::classification() } else { Config::default() };
    let result = PyDict::new(py);
    result.set_item("n_trees", py.None())?;
    result.set_item("min_node_size", config.min_node_size)?;
    result.set_item("bootstrap_fraction", config.bootstrap_fraction)?;
    result.set_item("bootstrap_max", config.bootstrap_max)?;
    result.set_item("replacement", py.None())?;
    result.set_item("max_node_samples", config.max_node_samples)?;
    result.set_item("max_cuts", config.max_cuts)?;
    result.set_item("split_prior_rows", config.split_prior_rows)?;
    result.set_item("class_weight_power", config.class_weight_power)?;
    result.set_item("max_labels", config.max_labels)?;
    result.set_item("multilabel_split", config.multilabel_split.as_str())?;
    result.set_item("cutoff_divisor", config.cutoff_divisor)?;
    result.set_item("random_splitter", config.random_splitter)?;
    match config.max_features {
        MaxFeatures::Sqrt => result.set_item("max_features", "sqrt")?,
        MaxFeatures::CappedSqrt(fraction) => {
            result.set_item("max_features", "capped_sqrt")?;
            result.set_item("capped_sqrt_fraction", fraction)?;
        }
        MaxFeatures::Fraction(value) => result.set_item("max_features", (value as f64 * 1e6).round() / 1e6)?,
    }
    result.set_item("seed", py.None())?;
    result.set_item("oob", config.oob)?;
    result.set_item("allow_new_missing", false)?;
    let stats = EncoderOptions::default();
    result.set_item("target_statistics", stats.target_statistics)?;
    result.set_item("min_rows_per_level", stats.min_rows_per_level)?;
    result.set_item("min_stat_agreement", stats.min_stat_agreement)?;
    result.set_item("stat_components", stats.stat_components)?;
    result.set_item("frequency", stats.frequency)?;
    result.set_item("natural_sort", stats.natural_sort)?;
    Ok(result.unbind())
}

/// Encoded feature, intercept, slope and mean target.
type PyTrend = (usize, f64, f64, f32);
type PyExplanation<'py> = (Bound<'py, PyArray1<f32>>, f32, Bound<'py, PyArray2<f32>>);
/// Name, whether numeric, cardinality, whether all integers, whether training had missing values, median, encodings and input positions.
type PyColumn<'py> = (String, bool, usize, bool, bool, Bound<'py, PyAny>, Vec<(&'static str, u8)>, Vec<usize>);
type PyLoadedModel = (u8, PyEncoder, Option<PyForest>, Option<PyClassifierForest>, Vec<(String, PySaved)>, Vec<PySaved>);

#[pyfunction(name = "_load_model")]
fn py_load_model(py: Python<'_>, path: String) -> PyResult<PyLoadedModel> {
    let params = |p: Vec<(String, SavedValue)>| p.into_iter().map(|(k, v)| (k, PySaved(v))).collect();
    Ok(match py.detach(|| SavedModel::load(path)).map_err(value_error)? {
        SavedModel::Regression { encoder, forest, parameters } => {
            (0, PyEncoder { inner: encoder }, Some(PyForest { inner: forest }), None, params(parameters), Vec::new())
        }
        SavedModel::Classification { encoder, forest, parameters, classes } => {
            (1, PyEncoder { inner: encoder }, None, Some(PyClassifierForest { inner: forest }), params(parameters), classes.into_iter().map(PySaved).collect())
        }
    })
}

fn value_error(error: ForestError) -> PyErr { PyValueError::new_err(error.to_string()) }

#[derive(FromPyObject)]
enum PyMaxFeatures { Name(String), Fraction(f32) }

#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct PyEncoderOptions {
    target_statistics: bool, min_rows_per_level: usize, min_stat_agreement: f32, stat_components: usize, frequency: bool, natural_sort: bool
}

impl From<PyEncoderOptions> for EncoderOptions {
    fn from(o: PyEncoderOptions) -> Self {
        Self { target_statistics: o.target_statistics, min_rows_per_level: o.min_rows_per_level, min_stat_agreement: o.min_stat_agreement,
            stat_components: o.stat_components, frequency: o.frequency, natural_sort: o.natural_sort }
    }
}

#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct PyBatchConfig {
    n_trees: usize, min_node_size: usize, bootstrap_fraction: Option<f32>, bootstrap_max: Option<usize>, sample_rows: Option<usize>, replacement: bool,
    max_node_samples: usize, max_cuts: Option<usize>, split_prior_rows: f32, class_weight_power: f32, cutoff_divisor: f32, seed: Option<u64>, oob: bool,
    random_splitter: bool, max_features: PyMaxFeatures, max_labels: Option<usize>, multilabel_split: String
}

impl PyBatchConfig {
    fn into_config(self, default_max_features: MaxFeatures) -> Result<Config, ForestError> {
        let max_features = match self.max_features {
            PyMaxFeatures::Name(name) if name == "capped_sqrt" => default_max_features, PyMaxFeatures::Name(name) if name == "sqrt" => MaxFeatures::Sqrt,
            PyMaxFeatures::Name(_) => return Err(ForestError::new("max_features must be 'capped_sqrt', 'sqrt', or a fraction in (0, 1]")),
            PyMaxFeatures::Fraction(value) => MaxFeatures::Fraction(value)
        };
        Ok(Config { n_trees: self.n_trees, min_node_size: self.min_node_size, bootstrap_fraction: self.bootstrap_fraction, bootstrap_max: self.bootstrap_max,
            sample_rows: self.sample_rows, replacement: self.replacement, max_node_samples: self.max_node_samples, max_cuts: self.max_cuts,
            split_prior_rows: self.split_prior_rows, class_weight_power: self.class_weight_power, cutoff_divisor: self.cutoff_divisor, seed: self.seed,
            oob: self.oob, random_splitter: self.random_splitter, max_features, max_labels: self.max_labels,
            multilabel_split: MultiLabelSplit::parse(&self.multilabel_split)? })
    }
}

fn parse_configs(configs: Vec<PyBatchConfig>, classification: bool) -> PyResult<Vec<Config>> {
    let default_max_features = if classification { Config::classification().max_features } else { Config::default().max_features };
    configs.into_iter().map(|config| config.into_config(default_max_features).map_err(value_error)).collect()
}

#[pyclass(name = "Encoder", frozen)]
struct PyEncoder { inner: Encoder }

#[pymethods]
impl PyEncoder {
    #[staticmethod]
    #[pyo3(signature = (batch, markers, allow_new_missing, date_columns, seed, y=None, y_class=None, y_multilabel=None, *, stats=None, order_column=None, agreement_sample_rows=0, detrend=false))]
    #[allow(clippy::too_many_arguments)]
    fn fit<'py>(
        py: Python<'py>, batch: PyArrowType<RecordBatch>, markers: Vec<PySaved>, allow_new_missing: bool, date_columns: Option<Vec<(usize, String)>>,
        seed: Option<u64>, y: Option<PyReadonlyArray1<'_, f32>>, y_class: Option<(PyReadonlyArray1<'_, u32>, usize)>,
        y_multilabel: Option<(PyReadonlyArray2<'_, u8>, Option<PyReadonlyArray1<'_, f32>>)>, stats: Option<PyEncoderOptions>, order_column: Option<usize>,
        agreement_sample_rows: usize, detrend: bool) -> PyResult<(Self, Bound<'py, PyArray2<u32>>, Option<(PyTrend, Bound<'py, PyArray1<f32>>)>)> {
        let markers = unwrap_saved(markers);
        let stats = stats.map_or(EncoderOptions { target_statistics: false, ..EncoderOptions::default() }, EncoderOptions::from);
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
        let (inner, ranked, trend) = py.detach(|| {
            Encoder::fit_arrow(
                &batch.0, &markers, allow_new_missing, date_columns, seed, &stats, StatContext { target, order_column, agreement_sample_rows, detrend })
        }).map_err(value_error)?;
        let trend = trend.map(|(trend, values)| ((trend.feature, trend.intercept, trend.slope, trend.mean), values.into_pyarray(py)));
        Ok((Self { inner }, ranked.into_pyarray(py), trend))
    }

    fn transform<'py>(&self, py: Python<'py>, batch: PyArrowType<RecordBatch>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let transformed = py.detach(|| self.inner.transform_arrow(&batch.0)).map_err(value_error)?;
        Ok(transformed.into_pyarray(py))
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

    fn date_values<'py>(&self, py: Python<'py>, batch: PyArrowType<RecordBatch>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let values = py.detach(|| self.inner.date_values_arrow(&batch.0)).map_err(value_error)?;
        Ok(values.into_pyarray(py))
    }

    fn bundle_values(&self, py: Python<'_>, batch: PyArrowType<RecordBatch>) -> PyResult<Vec<Vec<Option<String>>>> {
        py.detach(|| self.inner.bundle_values_arrow(&batch.0)).map_err(value_error)
    }

    #[getter]
    fn input_names(&self) -> Vec<String> { self.inner.input_names().to_vec() }

    #[getter]
    fn markers(&self) -> Vec<PySaved> { self.inner.markers().iter().cloned().map(PySaved).collect() }

    #[getter]
    fn date_columns(&self) -> Vec<(usize, String)> { self.inner.date_columns() }

    #[getter]
    fn direct_columns<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<u32>> { self.inner.direct_columns().into_pyarray(py) }
}

#[pyclass(name = "Forest", frozen)]
struct PyForest { inner: Forest }

#[pymethods]
impl PyForest {
    #[staticmethod]
    #[pyo3(signature = (x, y, encoder, configs, *, oob_rows=None, tracking=None, trend=None))]
    #[allow(clippy::too_many_arguments)]
    fn fit(
        py: Python<'_>, x: PyReadonlyArray2<'_, u32>, y: PyReadonlyArray1<'_, f32>, encoder: &PyEncoder, configs: Vec<PyBatchConfig>, oob_rows: Option<usize>,
        tracking: Option<PyReadonlyArray1<'_, usize>>, trend: Option<(PyTrend, PyReadonlyArray1<'_, f32>)>) -> PyResult<Vec<Self>> {
        let configs = parse_configs(configs, false)?;
        let (x, y, tracking) = (x.as_array(), y.as_array(), tracking.as_ref().map(PyReadonlyArray1::as_slice).transpose()?);
        let trend = trend.as_ref().map(|((feature, intercept, slope, mean), values)| {
            Ok::<_, PyErr>((Trend { feature: *feature, intercept: *intercept, slope: *slope, mean: *mean }, values.as_slice()?))
        }).transpose()?;
        let forests = py.detach(|| Forest::fit_batch(x, &encoder.inner, y, &configs, oob_rows, tracking, trend)).map_err(value_error)?;
        Ok(forests.into_iter().map(|inner| Self { inner }).collect())
    }

    fn combined(&self, other: PyRef<'_, PyForest>) -> PyResult<Self> { Ok(Self { inner: self.inner.combined(&other.inner).map_err(value_error)? }) }

    fn predict<'py>(&self, py: Python<'py>, x: PyReadonlyArray2<'_, f32>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let x = x.as_array();
        let predictions = py.detach(|| self.inner.predict(x)).map_err(value_error)?;
        Ok(predictions.into_pyarray(py))
    }

    fn predict_encoded<'py>(&self, py: Python<'py>, encoder: &PyEncoder, batch: PyArrowType<RecordBatch>) -> PyResult<Bound<'py, PyArray1<f32>>> {
        let predictions = py.detach(|| predict_encoded(&encoder.inner, &batch.0, 1, |block| self.inner.predict(block))).map_err(value_error)?;
        Ok(predictions.into_pyarray(py))
    }

    fn predict_trees<'py>(&self, py: Python<'py>, x: PyReadonlyArray2<'_, f32>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let x = x.as_array();
        let predictions = py.detach(|| self.inner.predict_trees(x)).map_err(value_error)?;
        let predictions = Array2::from_shape_vec((x.nrows(), self.inner.n_trees()), predictions).expect("prediction matrix has the wrong size");
        Ok(predictions.into_pyarray(py))
    }

    fn explain<'py>(&self, py: Python<'py>, x: PyReadonlyArray2<'_, f32>) -> PyResult<PyExplanation<'py>> {
        let x = x.as_array();
        let (predictions, bias, contributions) = py.detach(|| self.inner.explain(x)).map_err(value_error)?;
        let contributions = Array2::from_shape_vec((x.nrows(), self.inner.n_features()), contributions).expect("contribution matrix has the wrong size");
        Ok((predictions.into_pyarray(py), bias, contributions.into_pyarray(py)))
    }

    fn save(&self, py: Python<'_>, path: String, encoder: &PyEncoder, parameters: Vec<(String, PySaved)>) -> PyResult<()> {
        let parameters = unwrap_params(parameters);
        py.detach(|| ModelRef::Regression { encoder: &encoder.inner, forest: &self.inner, parameters: &parameters }.save(path)).map_err(value_error)
    }

    #[pyo3(signature = (encoder, input, output, batch_size=65_536))]
    fn predict_file(&self, py: Python<'_>, encoder: &PyEncoder, input: String, output: String, batch_size: usize) -> PyResult<()> {
        let model = ModelRef::Regression { encoder: &encoder.inner, forest: &self.inner, parameters: &[] };
        py.detach(|| fastforest::predict_file(model, input, output, batch_size, false)).map_err(value_error)
    }

    fn compile(&self, py: Python<'_>, output: String, encoder: &PyEncoder, parameters: Vec<(String, PySaved)>) -> PyResult<()> {
        let parameters = unwrap_params(parameters);
        let model = ModelRef::Regression { encoder: &encoder.inner, forest: &self.inner, parameters: &parameters };
        py.detach(|| fastforest::compile_model(model, output)).map_err(value_error)
    }

    #[getter]
    fn n_trees(&self) -> usize { self.inner.n_trees() }

    #[getter]
    fn tree_structures(&self) -> Vec<(usize, usize, usize)> { self.inner.tree_structures() }

    #[getter]
    fn split_counts_by_depth(&self) -> Vec<Vec<(usize, usize)>> { self.inner.split_counts_by_depth() }

    #[getter]
    fn feature_importances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> { self.inner.feature_importances().to_vec().into_pyarray(py) }

    #[getter]
    fn oob_prediction<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f32>>> {
        self.inner.oob_prediction().map(|values| values.to_vec().into_pyarray(py))
    }

    #[getter]
    fn oob_counts<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<u32>>> { self.inner.oob_counts().map(|values| values.to_vec().into_pyarray(py)) }

    #[getter]
    fn oob_indices<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<usize>>> {
        self.inner.oob_indices().map(|values| values.to_vec().into_pyarray(py))
    }
}

#[pyclass(name = "ClassifierForest", frozen)]
struct PyClassifierForest { inner: ClassifierForest }

#[pymethods]
impl PyClassifierForest {
    #[staticmethod]
    #[pyo3(signature = (x, y, n_classes, encoder, configs, *, oob_rows=None, tracking=None))]
    #[allow(clippy::too_many_arguments)]
    fn fit(
        py: Python<'_>, x: PyReadonlyArray2<'_, u32>, y: PyReadonlyArray1<'_, u32>, n_classes: usize, encoder: &PyEncoder, configs: Vec<PyBatchConfig>,
        oob_rows: Option<usize>, tracking: Option<PyReadonlyArray1<'_, usize>>) -> PyResult<Vec<Self>> {
        let configs = parse_configs(configs, true)?;
        let (x, y, tracking) = (x.as_array(), y.as_array(), tracking.as_ref().map(PyReadonlyArray1::as_slice).transpose()?);
        let forests = py.detach(|| ClassifierForest::fit_batch(x, &encoder.inner, y, n_classes, &configs, oob_rows, tracking)).map_err(value_error)?;
        Ok(forests.into_iter().map(|inner| Self { inner }).collect())
    }

    #[staticmethod]
    #[pyo3(signature = (x, y, encoder, configs, *, label_weights=None, oob_rows=None, tracking=None))]
    #[allow(clippy::too_many_arguments)]
    fn fit_multilabel(
        py: Python<'_>, x: PyReadonlyArray2<'_, u32>, y: PyReadonlyArray2<'_, u8>, encoder: &PyEncoder, configs: Vec<PyBatchConfig>,
        label_weights: Option<PyReadonlyArray1<'_, f32>>, oob_rows: Option<usize>, tracking: Option<PyReadonlyArray1<'_, usize>>) -> PyResult<Vec<Self>> {
        let configs = parse_configs(configs, true)?;
        let (x, y) = (x.as_array(), y.as_array());
        let weights = label_weights.as_ref().map(PyReadonlyArray1::as_slice).transpose()?;
        let tracking = tracking.as_ref().map(PyReadonlyArray1::as_slice).transpose()?;
        let forests = py.detach(|| ClassifierForest::fit_multilabel_batch(x, &encoder.inner, y, weights, &configs, oob_rows, tracking)).map_err(value_error)?;
        Ok(forests.into_iter().map(|inner| Self { inner }).collect())
    }

    fn combined(&self, other: PyRef<'_, PyClassifierForest>) -> PyResult<Self> { Ok(Self { inner: self.inner.combined(&other.inner).map_err(value_error)? }) }

    fn predict<'py>(&self, py: Python<'py>, x: PyReadonlyArray2<'_, f32>) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let x = x.as_array();
        let predictions = py.detach(|| self.inner.predict(x)).map_err(value_error)?;
        Ok(predictions.into_pyarray(py))
    }

    fn predict_encoded<'py>(&self, py: Python<'py>, encoder: &PyEncoder, batch: PyArrowType<RecordBatch>) -> PyResult<Bound<'py, PyArray1<u32>>> {
        let predictions = py.detach(|| predict_encoded(&encoder.inner, &batch.0, 1, |block| self.inner.predict(block))).map_err(value_error)?;
        Ok(predictions.into_pyarray(py))
    }

    #[getter]
    fn is_multilabel(&self) -> bool { self.inner.is_multilabel() }

    fn predict_proba<'py>(&self, py: Python<'py>, x: PyReadonlyArray2<'_, f32>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let x = x.as_array();
        let probabilities = py.detach(|| self.inner.predict_proba(x)).map_err(value_error)?;
        let probabilities = Array2::from_shape_vec((x.nrows(), self.inner.n_classes()), probabilities).expect("probability matrix has the wrong size");
        Ok(probabilities.into_pyarray(py))
    }

    fn predict_proba_encoded<'py>(&self, py: Python<'py>, encoder: &PyEncoder, batch: PyArrowType<RecordBatch>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let classes = self.inner.n_classes();
        let probabilities = py.detach(|| predict_encoded(&encoder.inner, &batch.0, classes, |block| self.inner.predict_proba(block))).map_err(value_error)?;
        let probabilities = Array2::from_shape_vec((probabilities.len() / classes, classes), probabilities).expect("probability matrix has the wrong size");
        Ok(probabilities.into_pyarray(py))
    }

    fn save(&self, py: Python<'_>, path: String, encoder: &PyEncoder, parameters: Vec<(String, PySaved)>, classes: Vec<PySaved>) -> PyResult<()> {
        let (parameters, classes) = (unwrap_params(parameters), unwrap_saved(classes));
        py.detach(|| ModelRef::Classification { encoder: &encoder.inner, forest: &self.inner, parameters: &parameters, classes: &classes }.save(path))
            .map_err(value_error)
    }

    #[pyo3(signature = (encoder, classes, input, output, batch_size=65_536, proba=false))]
    #[allow(clippy::too_many_arguments)]
    fn predict_file(
        &self, py: Python<'_>, encoder: &PyEncoder, classes: Vec<PySaved>, input: String, output: String, batch_size: usize, proba: bool) -> PyResult<()> {
        let classes = unwrap_saved(classes);
        let model = ModelRef::Classification { encoder: &encoder.inner, forest: &self.inner, parameters: &[], classes: &classes };
        py.detach(|| fastforest::predict_file(model, input, output, batch_size, proba)).map_err(value_error)
    }

    fn compile(&self, py: Python<'_>, output: String, encoder: &PyEncoder, parameters: Vec<(String, PySaved)>, classes: Vec<PySaved>) -> PyResult<()> {
        let (parameters, classes) = (unwrap_params(parameters), unwrap_saved(classes));
        let model = ModelRef::Classification { encoder: &encoder.inner, forest: &self.inner, parameters: &parameters, classes: &classes };
        py.detach(|| fastforest::compile_model(model, output)).map_err(value_error)
    }

    #[getter]
    fn feature_importances<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> { self.inner.feature_importances().to_vec().into_pyarray(py) }

    #[getter]
    fn n_trees(&self) -> usize { self.inner.n_trees() }

    #[getter]
    fn tree_structures(&self) -> Vec<(usize, usize, usize)> { self.inner.tree_structures() }

    #[getter]
    fn prediction_trees_per_batch(&self) -> usize { self.inner.prediction_trees_per_batch() }

    #[getter]
    fn oob_decision_function<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray2<f32>>> {
        self.inner.oob_decision().map(|values| {
            Array2::from_shape_vec((values.len() / self.inner.n_classes(), self.inner.n_classes()), values.to_vec())
                .expect("OOB probability matrix has the wrong size").into_pyarray(py)
        })
    }

    #[getter]
    fn oob_counts<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<u32>>> { self.inner.oob_counts().map(|values| values.to_vec().into_pyarray(py)) }

    #[getter]
    fn oob_indices<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<usize>>> {
        self.inner.oob_indices().map(|values| values.to_vec().into_pyarray(py))
    }
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyForest>()?;
    m.add_class::<PyClassifierForest>()?;
    m.add_class::<PyEncoder>()?;
    m.add_function(wrap_pyfunction!(py_fit_plan, m)?)?;
    m.add_function(wrap_pyfunction!(py_sample_indices, m)?)?;
    m.add_function(wrap_pyfunction!(py_defaults, m)?)?;
    m.add_function(wrap_pyfunction!(py_load_model, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
