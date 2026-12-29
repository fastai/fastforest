//! Fast approximate-forest regression and classification.

mod class_split;
mod classification;
pub mod cli;
mod compiled;
mod csv_view;
mod ensemble;
mod file;
mod forest;
mod mean_split;
mod model;
mod prediction;
mod preprocessing;
mod projection;
mod split;
mod tree;

pub use classification::ClassifierForest;
pub use compiled::compile_model;
pub use csv_view::{CsvSample, CsvViewOptions, view_csv};
pub use ensemble::Oob;
pub use file::{FileFitOptions, Task, convert_csv_to_arrow, fit_file, predict_file};
pub use forest::{Config, FitPlan, Forest, ForestError, MaxFeatures, MultiLabelSplit, plan_fit, uniform_sample_indices};
pub use model::{ModelRef, SavedModel, SavedValue};
pub use preprocessing::{Column, Encoder, EncoderOptions, Encoding, FitOptions, StatTarget};
pub use projection::EncodedData;
