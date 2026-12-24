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
use ndarray::{Array1, ArrayView1};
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
pub enum Task { #[default] Regression, Classification }

/// `n_trees` and `replacement` are used in place of those in `config`. None chooses them from the number of rows.
#[derive(Clone, Debug, Default)]
pub struct FileFitOptions {
    pub task: Task, pub target: String, pub config: Config, pub n_trees: Option<usize>, pub replacement: Option<bool>, pub allow_new_missing: bool,
    pub missing_values: Vec<(String, SavedValue)>, pub date_columns: Vec<(String, String)>, pub stat_options: EncoderOptions, pub order: Option<String>,
    pub detrend: bool
}

impl FileFitOptions {
    pub fn for_task(task: Task) -> Self {
        let config = if task == Task::Classification { Config::classification() } else { Config::default() };
        Self { task, config, ..Self::default() }
    }

    fn replacement(&self, rows: usize) -> bool { resolve_replacement(rows, self.replacement, self.task == Task::Classification) }

    /// `classes` is the number of classes, or 0 for regression.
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

    /// Pass the named columns to `consume`, at most `batch_size` rows at a time. CSV fields arrive as text, with an empty `target` field as null.
    fn batches(
        &self, names: &[String], target: Option<&String>, batch_size: usize, mut consume: impl FnMut(RecordBatch) -> Result<(), ForestError>
    ) -> Result<(), ForestError> {
        if batch_size == 0 { return Err(ForestError::new("batch_size must be greater than zero")); }
        if !self.is_arrow {
            let fields: Vec<_> =
                names.iter().map(|name| Field::new(name, DataType::Utf8, false)).chain(target.map(|name| Field::new(name, DataType::Utf8, true))).collect();
            return csv_batches(self.path, Arc::new(Schema::new(fields)), batch_size, consume);
        }
        let reader = self.arrow_reader()?;
        let schema = reader.schema();
        let columns = positions(names.iter().chain(target).map(String::as_str), schema.fields().iter().map(|field| field.name().as_str()))?;
        for batch in reader {
            let batch = batch.and_then(|batch| batch.project(&columns)).map_err(|error| file_error("could not read Arrow batch", error))?;
            for start in (0..batch.num_rows()).step_by(batch_size) { consume(batch.slice(start, batch_size.min(batch.num_rows() - start)))?; }
        }
        Ok(())
    }
}

/// The names of the columns to predict from, with the options that refer to them by position: missing values and dates in the metadata, then the order column.
fn predictor_layout(names: &[String], options: &FileFitOptions) -> Result<(Vec<String>, ModelMetadata, Option<usize>), ForestError> {
    let names: Vec<_> = names.iter().filter(|name| **name != options.target).cloned().collect();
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

fn fit_sampled(
    predictors: &RecordBatch, targets: &[SavedValue], total_rows: usize, options: &FileFitOptions, metadata: ModelMetadata, order_column: Option<usize>
) -> Result<SavedModel, ForestError> {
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
            let classes: Vec<_> = targets.iter().cloned().collect::<BTreeSet<_>>().into_iter().collect();
            if classes.len() < 2 { return Err(ForestError::new("classification requires at least two classes")); }
            let y: Array1<_> = targets.iter().map(|target| classes.binary_search(target).unwrap() as u32).collect();
            let (encoder, x, _, config) = encode(StatTarget::Classes { codes: y.as_slice().unwrap(), k: classes.len() }, classes.len())?;
            let forest = ClassifierForest::fit(x.view(), &encoder, y.view(), classes.len(), &config, None)?;
            Ok(SavedModel::classification(encoder, forest, metadata, classes))
        }
    }
}

fn fit_table(table: Table<'_>, options: &FileFitOptions) -> Result<SavedModel, ForestError> {
    let names = table.names()?;
    let target = Some(&options.target);
    if !names.contains(&options.target) { return Err(ForestError::new(format!("target column {:?} was not found", options.target))); }
    let mut rng = StdRng::seed_from_u64(options.config.seed.unwrap_or_else(rand::random) ^ 0x517c_c1b7_2722_0a95);
    let mut sample = vec![None; TARGET_SAMPLE];
    let mut rows = 0;
    table.batches(&[], target, FIT_BATCH, |batch| {
        let value = saved_values(batch.column(0))?;
        for row in 0..batch.num_rows() {
            if let Some(slot) = sample_slot(rows, TARGET_SAMPLE, &mut rng) { sample[slot] = value(row); }
            rows += 1;
        }
        Ok(())
    })?;
    let classes = if options.task == Task::Classification { sample.iter().flatten().collect::<BTreeSet<_>>().len() } else { 0 };
    let mut selected = uniform_sample_indices(rows, options.plan(rows, classes)?.pool_rows, options.config.seed, 2);
    selected.sort_unstable();
    let (names, metadata, order_column) = predictor_layout(&names, options)?;
    let (mut batches, mut start, mut taken) = (Vec::new(), 0, 0);
    table.batches(&names, target, FIT_BATCH, |batch| {
        let end = start + batch.num_rows();
        let wanted = &selected[taken..][..selected[taken..].partition_point(|&row| row < end)];
        let wanted = UInt32Array::from_iter_values(wanted.iter().map(|row| (row - start) as u32));
        (start, taken) = (end, taken + wanted.len());
        batches.push(take_record_batch(&batch, &wanted).map_err(|error| file_error("could not select sampled rows", error))?);
        Ok(())
    })?;
    let mut batch = concat_batches(&batches[0].schema(), &batches).map_err(|error| file_error("could not join sampled rows", error))?;
    let target = batch.remove_column(names.len());
    let targets: Option<Vec<_>> = (0..target.len()).map(saved_values(&target)?).collect();
    let targets = targets.ok_or_else(|| ForestError::new("targets cannot be missing"))?;
    fit_sampled(&batch, &targets, rows, options, metadata, order_column)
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
    input.batches(model.encoder().input_names(), None, batch_size, |batch| {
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
