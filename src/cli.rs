use std::ffi::OsString;
use std::path::PathBuf;
use std::str::FromStr;

use clap::{Args, Parser, Subcommand};

use crate::{
    CsvSample, CsvViewOptions, FileFitOptions, ForestError, MaxFeatures, MultiLabelSplit, SavedModel, SavedValue, Task, compile_model, convert_csv_to_arrow,
    fit_file, predict_file, view_csv,
};

#[derive(Clone, Copy, Debug)]
struct OptUsize(Option<usize>);

impl FromStr for OptUsize {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        if value.eq_ignore_ascii_case("none") { return Ok(Self(None)); }
        value.parse::<usize>().ok().filter(|&v| v > 0).map(|v| Self(Some(v))).ok_or_else(|| "must be a positive integer or 'none'".to_owned())
    }
}

#[derive(Clone, Debug)]
struct KeyVal<T = String>(String, T);

impl<T: FromStr> FromStr for KeyVal<T> {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let (name, raw) = value.split_once('=').ok_or_else(|| "must use COLUMN=VALUE".to_owned())?;
        if name.is_empty() { return Err("column name cannot be empty".to_owned()); }
        let val = raw.parse().map_err(|_| format!("invalid value {raw:?} for {name:?}"))?;
        Ok(Self(name.to_owned(), val))
    }
}

#[derive(Debug, Parser)]
#[command(name = "fastforest", version, about = "Fast approximate-forest models from the command line")]
struct Cli { #[command(subcommand)] command: Command }

#[derive(Debug, Subcommand)]
enum Command {
    /// Fit a FastForest model from a tabular file
    Fit(Box<FitCommand>),
    /// Stream predictions from a saved FastForest model
    Predict(PredictCommand),
    /// Convert a numeric CSV file to Arrow IPC
    Convert(ConvertCommand),
    /// Build a standalone predictor containing a saved FastForest model
    Compile(CompileCommand),
}

#[derive(Debug, Args)]
struct FitCommand {
    input: PathBuf, #[arg(long, required = true, value_delimiter = ',')] target: Vec<String>, #[arg(long)] task: Task, #[arg(short, long)] output: PathBuf,
    #[arg(long)] n_trees: Option<usize>, #[arg(long)] min_node_size: Option<usize>, #[arg(long)] bootstrap_fraction: Option<f32>,
    #[arg(long)] bootstrap_max: Option<OptUsize>, #[arg(long, num_args = 0..=1, default_missing_value = "true")] replacement: Option<bool>,
    #[arg(long)] max_node_samples: Option<usize>, #[arg(long)] max_cuts: Option<OptUsize>, #[arg(long)] split_prior_rows: Option<f32>,
    #[arg(long)] class_weight_power: Option<f32>, #[arg(long)] max_labels: Option<OptUsize>, #[arg(long)] multilabel_split: Option<MultiLabelSplit>,
    #[arg(long = "label-weights", value_delimiter = ',')] label_weights: Vec<KeyVal<f32>>, #[arg(long)] cutoff_divisor: Option<f32>,
    #[arg(long)] seed: Option<u64>, #[arg(long)] random_splitter: bool, #[arg(long)] max_features: Option<String>, #[arg(long)] allow_new_missing: bool,
    #[arg(long = "missing-value")] missing_values: Vec<KeyVal>,
    #[arg(long = "date-column", value_name = "COLUMN=FORMAT|none", help = "Date column format, or 'none' to disable auto-detection")] date_columns: Vec<String>,
    #[arg(long)] order: Option<String>
}

#[derive(Debug, Args)]
struct PredictCommand {
    model: PathBuf, input: PathBuf, #[arg(short, long)] output: PathBuf, #[arg(long, default_value_t = 65_536)] batch_size: usize, #[arg(long)] proba: bool
}

#[derive(Debug, Args)]
struct ConvertCommand { input: PathBuf, #[arg(short, long)] output: PathBuf, #[arg(long, default_value_t = 65_536)] batch_size: usize }

#[derive(Debug, Parser)]
#[command(version, about = "Display a CSV compactly with constants separated")]
struct ViewCommand {
    input: PathBuf, #[arg(long, value_delimiter = ',')] cols: Vec<String>, #[arg(long, conflicts_with = "sample")] rows: Option<usize>,
    #[arg(long, default_value_t = 0, conflicts_with = "sample")] start: usize, #[arg(long, conflicts_with = "sample")] end: Option<usize>,
    #[arg(long, conflicts_with = "rows")] sample: Option<CsvSample>, #[arg(long, default_value_t = 42)] seed: u64
}

#[derive(Debug, Args)]
struct CompileCommand { model: PathBuf, #[arg(short, long)] output: PathBuf }

#[derive(Debug, Parser)]
#[command(version, about = "Stream predictions from an embedded FastForest model")]
struct EmbeddedPredictCommand {
    input: PathBuf, #[arg(short, long)] output: PathBuf, #[arg(long, default_value_t = 65_536)] batch_size: usize, #[arg(long)] proba: bool
}

fn parse_date_columns(values: &[String]) -> Result<Option<Vec<(String, String)>>, ForestError> {
    if values.is_empty() { return Ok(None); }
    if values.iter().any(|v| v.eq_ignore_ascii_case("none")) {
        if !values.iter().all(|v| v.eq_ignore_ascii_case("none")) {
            return Err(ForestError::new("date-column 'none' cannot be combined with explicit columns"));
        }
        return Ok(Some(Vec::new()));
    }
    values.iter().map(|v| v.parse::<KeyVal>().map(|KeyVal(k, v)| (k, v)).map_err(ForestError::new)).collect::<Result<Vec<_>, _>>().map(Some)
}

fn parse_command<C, I, T>(args: I) -> Result<Option<C>, ForestError> where C: Parser, I: IntoIterator<Item = T>, T: Into<OsString> + Clone {
    match C::try_parse_from(args) {
        Ok(command) => Ok(Some(command)),
        Err(error) if matches!(error.kind(), clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion) => { print!("{error}"); Ok(None) }
        Err(error) => Err(ForestError::new(error.to_string())),
    }
}

impl FitCommand {
    fn run(self) -> Result<(), ForestError> {
        if self.task != Task::Regression && self.split_prior_rows.is_some() { return Err(ForestError::new("split_prior_rows applies only to regression")); }
        if self.task != Task::Classification && self.class_weight_power.is_some() {
            return Err(ForestError::new("class_weight_power applies only to single-target classification; use label_weights for multi-label"));
        }
        if self.task != Task::MultiLabel && (self.max_labels.is_some() || self.multilabel_split.is_some()) {
            return Err(ForestError::new("max_labels and multilabel_split apply only to multi-label classification"));
        }
        let mut options = FileFitOptions::for_task(self.task);
        options.targets = self.target;
        options.n_trees = self.n_trees;
        options.replacement = self.replacement;
        options.allow_new_missing = self.allow_new_missing;
        options.missing_values = self.missing_values.into_iter().map(|KeyVal(k, v)| (k, SavedValue::Text(v))).collect();
        options.date_columns = parse_date_columns(&self.date_columns)?;
        options.label_weights = self.label_weights.into_iter().map(|KeyVal(k, v)| (k, v)).collect();
        options.order = self.order;
        let config = &mut options.config;
        if let Some(value) = self.min_node_size { config.min_node_size = value }
        config.bootstrap_fraction = self.bootstrap_fraction;
        if let Some(OptUsize(value)) = self.bootstrap_max { config.bootstrap_max = value }
        if let Some(value) = self.max_node_samples { config.max_node_samples = value }
        if let Some(OptUsize(value)) = self.max_cuts { config.max_cuts = value }
        if let Some(value) = self.split_prior_rows { config.split_prior_rows = value }
        if let Some(value) = self.class_weight_power { config.class_weight_power = value }
        if let Some(OptUsize(value)) = self.max_labels { config.max_labels = value }
        if let Some(value) = self.multilabel_split { config.multilabel_split = value }
        if let Some(value) = self.cutoff_divisor { config.cutoff_divisor = value }
        config.seed = self.seed;
        config.random_splitter = self.random_splitter;
        if let Some(value) = self.max_features.as_deref() { config.max_features = MaxFeatures::parse(value, config.max_features)? }
        fit_file(self.input, &options)?.save(self.output)
    }
}

pub fn run<I, T>(args: I) -> Result<(), ForestError> where I: IntoIterator<Item = T>, T: Into<OsString> + Clone {
    let Some(cli) = parse_command::<Cli, _, _>(args)? else { return Ok(()); };
    match cli.command {
        Command::Fit(command) => command.run(),
        Command::Predict(command) => predict_file(&SavedModel::load(command.model)?, command.input, command.output, command.batch_size, command.proba),
        Command::Convert(command) => convert_csv_to_arrow(command.input, command.output, command.batch_size),
        Command::Compile(command) => compile_model(&SavedModel::load(command.model)?, command.output),
    }
}

pub fn run_view<I, T>(args: I) -> Result<(), ForestError> where I: IntoIterator<Item = T>, T: Into<OsString> + Clone {
    let Some(command) = parse_command::<ViewCommand, _, _>(args)? else { return Ok(()); };
    print!(
        "{}", view_csv(
            command.input,
            &CsvViewOptions { columns: command.cols, rows: command.rows, start: command.start, end: command.end, sample: command.sample, seed: command.seed }
        )?
    );
    Ok(())
}

pub fn run_embedded_predict<I, T>(model: &[u8], args: I) -> Result<(), ForestError> where I: IntoIterator<Item = T>, T: Into<OsString> + Clone {
    let Some(command) = parse_command::<EmbeddedPredictCommand, _, _>(args)? else { return Ok(()); };
    predict_file(&SavedModel::from_bytes(model)?, command.input, command.output, command.batch_size, command.proba)
}
