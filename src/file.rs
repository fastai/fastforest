use std::collections::{BTreeSet, HashMap};
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use arrow_array::builder::StringBuilder;
use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, UInt8Type, UInt64Type};
use arrow_array::{Array, ArrayRef, Float32Array, RecordBatch, StringArray, UInt8Array, UInt32Array};
use arrow_cast::display::{ArrayFormatter, FormatOptions};
use arrow_ipc::reader::FileReader;
use arrow_ipc::writer::FileWriter;
use arrow_schema::{DataType, Field, Schema};
use arrow_select::{concat::concat_batches, take::take_record_batch};
use ndarray::{Array1, Array2, ArrayView1};
use rand::SeedableRng;
use rand::rngs::StdRng;

use crate::csv_view::{Kind, sample_slot};
use crate::forest::uniform_sample_indices;
use crate::preprocessing::is_text;
use crate::{
    ClassifierForest, Config, Encoder, EncoderOptions, FitPlan, Forest, ForestError, ModelMetadata, SavedModel, SavedValue, StatContext, StatTarget, plan_fit,
    resolve_replacement,
};

/// Rows read at a time while fitting.
const FIT_BATCH: usize = 65_536;
/// Targets sampled to estimate the number of classes.
const TARGET_SAMPLE: usize = 1_000;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Task { #[default] Regression, Classification, MultiLabel }

/// `n_trees` and `replacement` are used in place of those in `config`. None chooses them from the number of rows.
#[derive(Clone, Debug, Default)]
pub struct FileFitOptions {
    pub task: Task, pub targets: Vec<String>, pub config: Config, pub n_trees: Option<usize>, pub replacement: Option<bool>, pub allow_new_missing: bool,
    pub missing_values: Vec<(String, SavedValue)>, pub date_columns: Vec<(String, String)>, pub label_weights: Vec<(String, f32)>,
    pub stat_options: EncoderOptions, pub order: Option<String>, pub detrend: bool
}

impl FileFitOptions {
    pub fn for_task(task: Task) -> Self {
        let config = if matches!(task, Task::Classification | Task::MultiLabel) { Config::classification() } else { Config::default() };
        Self { task, config, ..Self::default() }
    }

    fn replacement(&self, rows: usize) -> bool { resolve_replacement(rows, self.replacement, matches!(self.task, Task::Classification | Task::MultiLabel)) }

    /// `classes` is the number of single-target classes, or 0 for regression and multi-label.
    fn plan(&self, rows: usize, classes: usize) -> Result<FitPlan, ForestError> {
        let outputs = classes.saturating_sub(1).max(1);
        plan_fit(rows, self.n_trees, self.config.bootstrap_fraction, self.config.bootstrap_max, self.replacement(rows), self.config.oob, outputs)
    }
}

pub(crate) fn file_error(context: &str, error: impl std::fmt::Display) -> ForestError { ForestError::new(format!("{context}: {error}")) }

pub(crate) fn csv_reader(path: &Path) -> Result<csv::Reader<File>, ForestError> {
    csv::Reader::from_path(path).map_err(|error| file_error("could not open CSV", error))
}

/// A CSV or Arrow IPC file, passed on as Arrow batches.
struct Table<'a> { path: &'a Path, is_arrow: bool }

impl<'a> Table<'a> {
    fn from_extension(path: &'a Path) -> Self {
        let is_arrow = path.extension().is_some_and(|extension| ["arrow", "feather"].iter().any(|arrow| extension.eq_ignore_ascii_case(arrow)));
        Self { path, is_arrow }
    }

    fn arrow_reader(&self) -> Result<FileReader<File>, ForestError> {
        let file = File::open(self.path).map_err(|error| file_error("could not open Arrow file", error))?;
        FileReader::try_new(file, None).map_err(|error| file_error("could not read Arrow file", error))
    }

    fn names(&self) -> Result<Vec<String>, ForestError> {
        let names: Vec<_> = if self.is_arrow { self.arrow_reader()?.schema().fields().iter().map(|field| field.name().clone()).collect() } else {
            csv_reader(self.path)?.headers().map_err(|error| file_error("could not read CSV header", error))?.iter().map(str::to_owned).collect()
        };
        if names.is_empty() || names.iter().collect::<BTreeSet<_>>().len() != names.len() {
            return Err(ForestError::new("column names must be present and unique"));
        }
        Ok(names)
    }

    /// Pass the named columns to `consume`, at most `batch_size` rows at a time. CSV fields arrive as text, with empty target fields as null.
    fn batches(
        &self, names: &[String], targets: &[String], batch_size: usize, mut consume: impl FnMut(RecordBatch) -> Result<(), ForestError>
    ) -> Result<(), ForestError> {
        if batch_size == 0 { return Err(ForestError::new("batch_size must be greater than zero")); }
        if !self.is_arrow {
            let fields: Vec<_> = names.iter().map(|name| Field::new(name, DataType::Utf8, false))
                .chain(targets.iter().map(|name| Field::new(name, DataType::Utf8, true))).collect();
            return csv_batches(self.path, Arc::new(Schema::new(fields)), batch_size, consume);
        }
        let reader = self.arrow_reader()?;
        let schema = reader.schema();
        let columns = positions(names.iter().chain(targets).map(String::as_str), schema.fields().iter().map(|field| field.name().as_str()))?;
        for batch in reader {
            let batch = batch.and_then(|batch| batch.project(&columns)).map_err(|error| file_error("could not read Arrow batch", error))?;
            for start in (0..batch.num_rows()).step_by(batch_size) { consume(batch.slice(start, batch_size.min(batch.num_rows() - start)))?; }
        }
        Ok(())
    }
}

fn validate_options(names: &[String], options: &FileFitOptions) -> Result<Option<Vec<f32>>, ForestError> {
    if options.targets.is_empty() { return Err(ForestError::new("at least one target column is required")); }
    if options.task != Task::MultiLabel && options.targets.len() != 1 {
        return Err(ForestError::new("single-target regression and classification accept exactly one target column"));
    }
    if options.targets.iter().collect::<BTreeSet<_>>().len() != options.targets.len() { return Err(ForestError::new("target column names must be unique")); }
    for target in &options.targets { if !names.contains(target) { return Err(ForestError::new(format!("target column {target:?} was not found"))); } }
    if options.task == Task::MultiLabel && options.config.class_weight_power != Config::classification().class_weight_power {
        return Err(ForestError::new("class_weight_power applies only to single-target classification; use label_weights for multi-label"));
    }
    if options.label_weights.is_empty() { return Ok(None); }
    if options.task != Task::MultiLabel { return Err(ForestError::new("label_weights requires multi-label targets")); }
    let mut weights = vec![1.0_f32; options.targets.len()];
    let mut seen = BTreeSet::new();
    for (name, weight) in &options.label_weights {
        let index =
            options.targets.iter().position(|target| target == name).ok_or_else(|| ForestError::new(format!("unknown label_weights column {name:?}")))?;
        if !seen.insert(index) { return Err(ForestError::new(format!("duplicate label_weights column {name:?}"))); }
        if !weight.is_finite() || *weight < 0.0 { return Err(ForestError::new("label_weights must be finite and non-negative")); }
        weights[index] = *weight;
    }
    if !weights.iter().any(|&w| w > 0.0) { return Err(ForestError::new("label_weights must contain at least one positive weight")); }
    Ok(Some(weights))
}

/// The names of the columns to predict from, with the options that refer to them by position: missing values and dates in the metadata, then the order column.
fn predictor_layout(names: &[String], options: &FileFitOptions) -> Result<(Vec<String>, ModelMetadata, Option<usize>), ForestError> {
    let names: Vec<_> = names.iter().filter(|name| !options.targets.contains(name)).cloned().collect();
    if names.is_empty() { return Err(ForestError::new("at least one feature column is required")); }
    let position =
        |kind: &str, name: &String| names.iter().position(|column| column == name).ok_or_else(|| ForestError::new(format!("unknown {kind} column {name:?}")));
    let mut markers = vec![SavedValue { kind: 5, value: String::new() }; names.len()];
    for (name, marker) in &options.missing_values {
        marker.validate()?;
        markers[position("missing-value", name)?] = marker.clone();
    }
    let date_columns = options.date_columns.iter().map(|(name, format)| Ok((position("date", name)?, format.clone()))).collect::<Result<_, ForestError>>()?;
    let order = options.order.as_ref().map(|name| position("order", name)).transpose()?;
    Ok((names, ModelMetadata { markers, date_columns, parameters: Vec::new() }, order))
}

fn single_targets(array: &ArrayRef) -> Result<Vec<SavedValue>, ForestError> {
    let targets: Option<Vec<_>> = (0..array.len()).map(saved_values(array)?).collect();
    targets.ok_or_else(|| ForestError::new("targets cannot be missing"))
}

fn parse_binary(value: &str, name: &str) -> Result<u8, ForestError> {
    match value {
        "0" => Ok(0),
        "1" => Ok(1),
        _ if value.eq_ignore_ascii_case("false") => Ok(0),
        _ if value.eq_ignore_ascii_case("true") => Ok(1),
        _ => match value.parse::<f64>() {
            Ok(v) if v.is_nan() => Err(ForestError::new(format!("multi-label target {name:?} cannot be missing"))), Ok(0.0) => Ok(0), Ok(1.0) => Ok(1),
            _ => Err(ForestError::new(format!("multi-label target {name:?} must be binary (0/1 or boolean), got {value:?}")))
        },
    }
}

fn binary_targets(columns: &[ArrayRef], names: &[String]) -> Result<Array2<u8>, ForestError> {
    let (rows, n_labels) = (columns[0].len(), columns.len());
    let mut values = vec![0u8; rows * n_labels];
    for (col, (array, name)) in columns.iter().zip(names).enumerate() {
        let value = saved_values(array)?;
        for row in 0..rows {
            let item = value(row).ok_or_else(|| ForestError::new(format!("multi-label target {name:?} cannot be missing")))?;
            values[row * n_labels + col] = parse_binary(&item.value, name)?;
        }
    }
    Ok(Array2::from_shape_vec((rows, n_labels), values).unwrap())
}

fn fit_sampled(
    predictors: &RecordBatch, target_columns: &[ArrayRef], total_rows: usize, options: &FileFitOptions, metadata: ModelMetadata, order_column: Option<usize>,
    label_weights: Option<&[f32]>) -> Result<SavedModel, ForestError> {
    let encode = |target, classes| {
        let plan = options.plan(total_rows, classes)?;
        let sample_rows = plan.rows_per_tree.min(predictors.num_rows());
        let context = StatContext { target: Some(target), order_column, agreement_sample_rows: sample_rows, detrend: options.detrend };
        let (encoder, x, trend) = Encoder::fit_arrow(
            predictors, &metadata.markers, options.allow_new_missing, metadata.date_columns.clone(), options.config.seed, &options.stat_options, context)?;
        let config = Config { n_trees: plan.n_trees, sample_rows: Some(sample_rows), replacement: options.replacement(total_rows), ..options.config.clone() };
        Ok::<_, ForestError>((encoder, x, trend, config))
    };
    match options.task {
        Task::Regression => {
            let targets = single_targets(&target_columns[0])?;
            let mut y = targets.iter().map(|target| {
                target.value.parse::<f32>().ok().filter(|value| value.is_finite())
                    .ok_or_else(|| ForestError::new(format!("invalid regression target {:?}", target.value)))
            }).collect::<Result<Array1<_>, _>>()?;
            let (encoder, x, trend, config) = encode(StatTarget::Regression(y.as_slice().unwrap()), 0)?;
            if let Some((_, values)) = &trend { y -= &ArrayView1::from(values); }
            let mut forest = Forest::fit(x.view(), &encoder, y.view(), &config, None)?;
            forest.trend = trend.map(|(trend, _)| trend);
            Ok(SavedModel::regression(encoder, forest, metadata))
        }
        Task::Classification => {
            let targets = single_targets(&target_columns[0])?;
            let classes: Vec<_> = targets.iter().cloned().collect::<BTreeSet<_>>().into_iter().collect();
            if classes.len() < 2 { return Err(ForestError::new("classification requires at least two classes")); }
            let y: Array1<_> = targets.iter().map(|target| classes.binary_search(target).unwrap() as u32).collect();
            let (encoder, x, _, config) = encode(StatTarget::Classes { codes: y.as_slice().unwrap(), k: classes.len() }, classes.len())?;
            let forest = ClassifierForest::fit(x.view(), &encoder, y.view(), classes.len(), &config, None)?;
            Ok(SavedModel::classification(encoder, forest, metadata, classes))
        }
        Task::MultiLabel => {
            let y = binary_targets(target_columns, &options.targets)?;
            let stat = StatTarget::MultiLabel { labels: y.as_slice().unwrap(), m: options.targets.len(), weights: label_weights };
            let (encoder, x, _, config) = encode(stat, 0)?;
            let forest = ClassifierForest::fit_multilabel(x.view(), &encoder, y.view(), label_weights, &config, None)?;
            let classes = options.targets.iter().map(|name| SavedValue { kind: 5, value: name.clone() }).collect();
            Ok(SavedModel::classification(encoder, forest, metadata, classes))
        }
    }
}

fn fit_table(table: Table<'_>, options: &FileFitOptions) -> Result<SavedModel, ForestError> {
    let names = table.names()?;
    let label_weights = validate_options(&names, options)?;
    let (names, metadata, order_column) = predictor_layout(&names, options)?;
    let mut rng = StdRng::seed_from_u64(options.config.seed.unwrap_or_else(rand::random) ^ 0x517c_c1b7_2722_0a95);
    let mut sample = vec![None; TARGET_SAMPLE];
    let mut rows = 0;
    table.batches(&[], &options.targets[..1], FIT_BATCH, |batch| {
        if options.task == Task::Classification {
            let value = saved_values(batch.column(0))?;
            for row in 0..batch.num_rows() {
                if let Some(slot) = sample_slot(rows, TARGET_SAMPLE, &mut rng) { sample[slot] = value(row); }
                rows += 1;
            }
        } else { rows += batch.num_rows(); }
        Ok(())
    })?;
    let classes = if options.task == Task::Classification { sample.iter().flatten().collect::<BTreeSet<_>>().len() } else { 0 };
    let mut selected = uniform_sample_indices(rows, options.plan(rows, classes)?.pool_rows, options.config.seed, 2);
    selected.sort_unstable();
    let (mut batches, mut start, mut taken) = (Vec::new(), 0, 0);
    table.batches(&names, &options.targets, FIT_BATCH, |batch| {
        let end = start + batch.num_rows();
        let wanted = &selected[taken..][..selected[taken..].partition_point(|&row| row < end)];
        let wanted = UInt32Array::from_iter_values(wanted.iter().map(|row| (row - start) as u32));
        (start, taken) = (end, taken + wanted.len());
        batches.push(take_record_batch(&batch, &wanted).map_err(|error| file_error("could not select sampled rows", error))?);
        Ok(())
    })?;
    let mut batch = concat_batches(&batches[0].schema(), &batches).map_err(|error| file_error("could not join sampled rows", error))?;
    let target_columns: Vec<_> = (0..options.targets.len()).map(|_| batch.remove_column(names.len())).collect();
    fit_sampled(&batch, &target_columns, rows, options, metadata, order_column, label_weights.as_deref())
}

pub fn fit_file(path: impl AsRef<Path>, options: &FileFitOptions) -> Result<SavedModel, ForestError> {
    fit_table(Table::from_extension(path.as_ref()), options)
}

fn positions<'a, 'b>(names: impl Iterator<Item = &'a str>, available: impl Iterator<Item = &'b str>) -> Result<Vec<usize>, ForestError> {
    let lookup: HashMap<_, _> = available.enumerate().map(|(index, name)| (name, index)).collect();
    names.map(|name| lookup.get(name).copied().ok_or_else(|| ForestError::new(format!("prediction column {name:?} is missing")))).collect()
}

/// Pass the columns of `schema` to `consume`. An empty field is null in a nullable column.
fn csv_batches(
    path: &Path, schema: Arc<Schema>, batch_size: usize, mut consume: impl FnMut(RecordBatch) -> Result<(), ForestError>) -> Result<(), ForestError> {
    use arrow_array::builder::{Float64Builder, Int64Builder};
    enum Output { Text(StringBuilder, bool), Integer(Int64Builder), Float(Float64Builder) }
    let mut reader = csv_reader(path)?;
    let headers = reader.headers().map_err(|error| file_error("could not read CSV header", error))?;
    let sources = positions(schema.fields().iter().map(|f| f.name().as_str()), headers.iter())?;
    let mut columns: Vec<_> = schema.fields().iter().map(|f| match f.data_type() {
        DataType::Utf8 => Output::Text(StringBuilder::new(), f.is_nullable()), DataType::Int64 => Output::Integer(Int64Builder::new()),
        DataType::Float64 => Output::Float(Float64Builder::new()), _ => unreachable!()
    }).collect();
    let mut record = csv::StringRecord::new();
    loop {
        let mut count = 0;
        while count < batch_size && reader.read_record(&mut record).map_err(|e| file_error("could not read CSV", e))? {
            for (&index, column) in sources.iter().zip(&mut columns) {
                let value = &record[index];
                match column {
                    Output::Text(b, nullable) => b.append_option((!value.is_empty() || !*nullable).then_some(value)),
                    Output::Integer(b) => {
                        b.append_option((!value.is_empty()).then(|| value.parse()).transpose().map_err(|e| file_error("invalid integer", e))?)
                    }
                    Output::Float(b) => b.append_option((!value.is_empty()).then(|| value.parse()).transpose().map_err(|e| file_error("invalid float", e))?),
                }
            }
            count += 1;
        }
        if count == 0 { return Ok(()); }
        let arrays = columns.iter_mut().map(|column| -> ArrayRef {
            match column { Output::Text(b, _) => Arc::new(b.finish()), Output::Integer(b) => Arc::new(b.finish()), Output::Float(b) => Arc::new(b.finish()) }
        }).collect();
        consume(RecordBatch::try_new(schema.clone(), arrays).map_err(|e| file_error("could not build Arrow batch", e))?)?;
    }
}

fn class_text(value: &SavedValue) -> String {
    match value.kind { 0 => String::new(), 1 => "nan".to_owned(), 2 => if value.value == "1" { "true" } else { "false" }.to_owned(), _ => value.value.clone() }
}

/// Reads target values by row, with None for null.
fn saved_values(array: &ArrayRef) -> Result<impl Fn(usize) -> Option<SavedValue>, ForestError> {
    let data_type = array.data_type();
    let kind = match data_type {
        DataType::Boolean => 2, DataType::Float32 | DataType::Float64 => 4, DataType::Dictionary(_, _) => 5, _ if data_type.is_integer() => 3,
        _ if is_text(data_type) => 5, _ => return Err(ForestError::new(format!("unsupported Arrow target type {data_type}")))
    };
    let text = ArrayFormatter::try_new(array, &FormatOptions::default()).map_err(|error| file_error("could not read Arrow target", error))?;
    Ok(move |row: usize| {
        if array.is_null(row) { return None; }
        let (kind, value) = match data_type {
            DataType::Boolean => (kind, u8::from(array.as_boolean().value(row)).to_string()),
            DataType::Float32 => (kind, array.as_primitive::<Float32Type>().value(row).to_string()),
            DataType::Float64 => (kind, array.as_primitive::<Float64Type>().value(row).to_string()),
            DataType::UInt64 if array.as_primitive::<UInt64Type>().value(row) > i64::MAX as u64 => {
                (4, (array.as_primitive::<UInt64Type>().value(row) as f64).to_string())
            }
            _ => (kind, text.value(row).to_string()),
        };
        Some(SavedValue { kind, value })
    })
}

enum Writer { Csv(csv::Writer<File>), Arrow(FileWriter<File>) }

impl Writer {
    fn new(table: &Table<'_>, schema: &Schema) -> Result<Self, ForestError> {
        let file = File::create(table.path).map_err(|error| file_error("could not create output", error))?;
        if table.is_arrow {
            return Ok(Self::Arrow(FileWriter::try_new(file, schema).map_err(|error| file_error("could not create Arrow writer", error))?));
        }
        let mut writer = csv::Writer::from_writer(file);
        writer.write_record(schema.fields().iter().map(|field| field.name())).map_err(|error| file_error("could not write CSV", error))?;
        Ok(Self::Csv(writer))
    }

    /// CSV takes one text column or any number of Float32 or UInt8 columns.
    fn write(&mut self, batch: &RecordBatch) -> Result<(), ForestError> {
        let writer = match self {
            Self::Csv(writer) => writer, Self::Arrow(writer) => return writer.write(batch).map_err(|error| file_error("could not write Arrow output", error))
        };
        let result = if let Some(text) = batch.column(0).as_string_opt::<i32>() {
            text.iter().try_for_each(|value| writer.write_record(value))
        } else if batch.column(0).as_primitive_opt::<UInt8Type>().is_some() {
            let columns: Vec<_> = batch.columns().iter().map(|column| column.as_primitive::<UInt8Type>().values()).collect();
            (0..batch.num_rows()).try_for_each(|row| writer.serialize(columns.iter().map(|column| column[row]).collect::<Vec<_>>()))
        } else {
            let columns: Vec<_> = batch.columns().iter().map(|column| column.as_primitive::<Float32Type>().values()).collect();
            (0..batch.num_rows()).try_for_each(|row| writer.serialize(columns.iter().map(|column| column[row]).collect::<Vec<_>>()))
        };
        result.map_err(|error| file_error("could not write CSV", error))
    }

    fn finish(self) -> Result<(), ForestError> {
        match self {
            Self::Csv(mut writer) => writer.flush().map_err(|error| file_error("could not finish CSV output", error)),
            Self::Arrow(mut writer) => writer.finish().map_err(|error| file_error("could not finish Arrow output", error)),
        }
    }
}

fn predict_table(model: &SavedModel, input: Table<'_>, output: Table<'_>, batch_size: usize, proba: bool) -> Result<(), ForestError> {
    let floats = |values: Vec<f32>| Arc::new(Float32Array::from(values)) as ArrayRef;
    let bytes = |values: Vec<u8>| Arc::new(UInt8Array::from(values)) as ArrayRef;
    let fields = match model {
        SavedModel::Classification { classes, .. } if proba => {
            classes.iter().map(|class| Field::new(format!("proba_{}", class_text(class)), DataType::Float32, false)).collect()
        }
        SavedModel::Classification { forest, classes, .. } if forest.is_multilabel() => {
            classes.iter().map(|class| Field::new(class_text(class), DataType::UInt8, false)).collect()
        }
        SavedModel::Classification { .. } => vec![Field::new("prediction", DataType::Utf8, false)],
        SavedModel::Regression { .. } => vec![Field::new("prediction", DataType::Float32, false)],
    };
    let schema = Arc::new(Schema::new(fields));
    let mut writer = Writer::new(&output, &schema)?;
    input.batches(model.encoder().input_names(), &[], batch_size, |batch| {
        let x = model.encoder().transform_arrow(&batch, &model.metadata().markers)?;
        let columns = match model {
            SavedModel::Regression { forest, .. } => vec![floats(forest.predict(x.view())?)],
            SavedModel::Classification { forest, classes, .. } if proba => {
                let probabilities = forest.predict_proba(x.view())?;
                (0..classes.len()).map(|class| floats(probabilities.iter().skip(class).step_by(classes.len()).copied().collect())).collect()
            }
            SavedModel::Classification { forest, classes, .. } if forest.is_multilabel() => {
                let predicted = forest.predict_multilabel(x.view())?;
                (0..classes.len()).map(|label| bytes(predicted.iter().skip(label).step_by(classes.len()).copied().collect())).collect()
            }
            SavedModel::Classification { forest, classes, .. } => {
                vec![Arc::new(StringArray::from_iter_values(forest.predict(x.view())?.iter().map(|&class| class_text(&classes[class as usize])))) as ArrayRef]
            }
        };
        writer.write(&RecordBatch::try_new(schema.clone(), columns).map_err(|error| file_error("could not build predictions", error))?)
    })?;
    writer.finish()
}

pub fn predict_file(model: &SavedModel, input: impl AsRef<Path>, output: impl AsRef<Path>, batch_size: usize, proba: bool) -> Result<(), ForestError> {
    predict_table(model, Table::from_extension(input.as_ref()), Table::from_extension(output.as_ref()), batch_size, proba)
}

pub fn convert_csv_to_arrow(input: impl AsRef<Path>, output: impl AsRef<Path>, batch_size: usize) -> Result<(), ForestError> {
    if batch_size == 0 { return Err(ForestError::new("batch_size must be greater than zero")); }
    let input = input.as_ref();
    let names = Table { path: input, is_arrow: false }.names()?;
    let mut kinds = vec![Kind::Integer; names.len()];
    let mut reader = csv_reader(input)?;
    for (row, record) in reader.records().enumerate() {
        let record = record.map_err(|error| file_error("could not read CSV", error))?;
        for ((name, kind), value) in names.iter().zip(&mut kinds).zip(&record) {
            kind.include(value);
            if matches!(kind, Kind::Text) { return Err(ForestError::new(format!("column {name:?} has nonnumeric value {value:?} at row {row}"))); }
        }
    }
    let fields =
        names.iter().zip(kinds).map(|(name, kind)| Field::new(name, if matches!(kind, Kind::Integer) { DataType::Int64 } else { DataType::Float64 }, true));
    let schema = Arc::new(Schema::new(fields.collect::<Vec<_>>()));
    let mut writer = Writer::new(&Table { path: output.as_ref(), is_arrow: true }, &schema)?;
    csv_batches(input, schema, batch_size, |batch| writer.write(&batch))?;
    writer.finish()
}
