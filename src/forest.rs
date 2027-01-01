use arrow_array::RecordBatch;
use ndarray::{Array2, ArrayView1, ArrayView2};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;
use std::{fmt, slice::from_ref};

use crate::ensemble::{FittedTrees, Oob, OutputLayout, TrainingTree, fit_trees};
use crate::mean_split::MeanTally;
use crate::prediction::{PredictionTree, append_matrix, arrow_blocks};
use crate::projection::EncodedData;
use crate::split::SplitFinder;
use crate::tree::{TreeNode, grow_tree, native_leaf, native_nodes, structure, training_leaf, walk_native};
use crate::{Encoder, Task};

const CAPPED_SQRT_CROSSOVER: usize = 180;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum MaxFeatures { Sqrt, Fraction(f32), CappedSqrt(f32) }

impl MaxFeatures {
    pub fn resolve(self, total: usize) -> usize {
        if total == 0 { return 0; }
        let selected = match self {
            Self::Sqrt => (total as f64).sqrt() as usize,
            Self::Fraction(fraction) => (total as f32 * fraction) as usize,
            Self::CappedSqrt(fraction) => {
                let effective = if total <= CAPPED_SQRT_CROSSOVER { total as f32 } else { (CAPPED_SQRT_CROSSOVER as f64 * total as f64).sqrt() as f32 };
                (effective * fraction) as usize
            }
        };
        selected.clamp(1, total)
    }

    fn validate(self) -> Result<(), ForestError> {
        match self {
            Self::Fraction(fraction) | Self::CappedSqrt(fraction) if !(fraction.is_finite() && 0.0 < fraction && fraction <= 1.0) => {
                Err(ForestError::new("max_features fraction must be finite and in (0, 1]"))
            }
            _ => Ok(()),
        }
    }

    pub fn parse(value: &str, default: Self) -> Result<Self, ForestError> {
        match value {
            "capped_sqrt" => Ok(default), "sqrt" => Ok(Self::Sqrt), _ => value.parse::<f32>().ok().map(Self::Fraction).filter(|mf| mf.validate().is_ok())
                .ok_or_else(|| ForestError::new("max_features must be 'capped_sqrt', 'sqrt', or a fraction in (0, 1]"))
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MultiLabelSplit { #[default] EntropyUnweighted, GaussianNodeStd }

impl MultiLabelSplit {
    pub fn as_str(self) -> &'static str { match self { Self::EntropyUnweighted => "entropy_unweighted", Self::GaussianNodeStd => "gaussian_node_std" } }

    pub fn parse(name: &str) -> Result<Self, ForestError> {
        match name {
            "entropy_unweighted" => Ok(Self::EntropyUnweighted), "gaussian_node_std" => Ok(Self::GaussianNodeStd),
            _ => Err(ForestError::new(format!("unknown multilabel_split {name:?}")))
        }
    }
}

impl std::str::FromStr for MultiLabelSplit {
    type Err = ForestError;
    fn from_str(s: &str) -> Result<Self, Self::Err> { Self::parse(s) }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub n_trees: usize, pub min_node_size: usize, pub bootstrap_fraction: Option<f32>, pub bootstrap_max: Option<usize>, pub sample_rows: Option<usize>,
    pub replacement: bool, pub max_node_samples: usize, pub max_cuts: Option<usize>, pub split_prior_rows: f32, pub class_weight_power: f32,
    pub cutoff_divisor: f32, pub seed: Option<u64>, pub oob: bool, pub random_splitter: bool, pub max_features: MaxFeatures, pub max_labels: Option<usize>,
    pub multilabel_split: MultiLabelSplit
}

impl Default for Config {
    fn default() -> Self {
        Self { n_trees: 50, min_node_size: 8, bootstrap_fraction: None, bootstrap_max: Some(160_000), sample_rows: None, replacement: false,
            max_node_samples: 320, max_cuts: Some(31), split_prior_rows: 3.0, class_weight_power: 0.75, cutoff_divisor: 10.0, seed: None, oob: false,
            random_splitter: false, max_features: MaxFeatures::CappedSqrt(0.9), max_labels: Some(8), multilabel_split: MultiLabelSplit::default() }
    }
}

impl Config {
    pub fn classification() -> Self { Self { max_features: MaxFeatures::CappedSqrt(0.6), ..Self::default() } }

    pub(crate) fn resolved_bootstrap_fraction(&self) -> f32 { self.bootstrap_fraction.unwrap_or(if self.oob { 0.8 } else { 1.0 }) }

    pub(crate) fn validate(&self, task: Task) -> Result<(), ForestError> {
        if self.n_trees == 0 { return Err(ForestError::new("n_trees must be greater than zero")); }
        if self.min_node_size < 2 { return Err(ForestError::new("min_node_size must be at least 2")); }
        let bootstrap_fraction = self.resolved_bootstrap_fraction();
        if !bootstrap_fraction.is_finite() || bootstrap_fraction <= 0.0 {
            return Err(ForestError::new("bootstrap_fraction must be finite and greater than zero"));
        }
        if !self.replacement && bootstrap_fraction > 1.0 { return Err(ForestError::new("bootstrap_fraction cannot exceed 1 without replacement")); }
        if self.bootstrap_max == Some(0) { return Err(ForestError::new("bootstrap_max must be greater than zero")); }
        if self.sample_rows == Some(0) { return Err(ForestError::new("sample_rows must be greater than zero")); }
        if self.max_node_samples < 2 { return Err(ForestError::new("max_node_samples must be at least 2")); }
        if self.max_cuts == Some(0) { return Err(ForestError::new("max_cuts must be greater than zero")); }
        if !self.split_prior_rows.is_finite() || self.split_prior_rows < 0.0 {
            return Err(ForestError::new("split_prior_rows must be finite and non-negative"));
        }
        if !self.class_weight_power.is_finite() || !(0.0..=1.0).contains(&self.class_weight_power) {
            return Err(ForestError::new("class_weight_power must be between zero and one"));
        }
        if !self.cutoff_divisor.is_finite() || self.cutoff_divisor <= 0.0 {
            return Err(ForestError::new("cutoff_divisor must be finite and greater than zero"));
        }
        if self.max_labels == Some(0) { return Err(ForestError::new("max_labels must be greater than zero")); }
        self.max_features.validate()?;
        let default = Self::default();
        if task != Task::Regression && self.split_prior_rows != default.split_prior_rows {
            return Err(ForestError::new("split_prior_rows applies only to regression"));
        }
        if task != Task::Classification && self.class_weight_power != default.class_weight_power {
            return Err(ForestError::new("class_weight_power applies only to single-target classification; use label_weights for multi-label"));
        }
        if task != Task::MultiLabel && (self.max_labels != default.max_labels || self.multilabel_split != default.multilabel_split) {
            return Err(ForestError::new("max_labels and multilabel_split apply only to multi-label classification"));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FitPlan { pub n_trees: usize, pub rows_per_tree: usize, pub pool_rows: usize, pub replacement: bool }

#[allow(clippy::too_many_arguments)]
pub fn plan_fit(
    n_rows: usize, n_trees: Option<usize>, bootstrap_fraction: Option<f32>, bootstrap_max: Option<usize>, replacement: Option<bool>, oob: bool,
    output_dimensions: usize, classification: bool) -> Result<FitPlan, ForestError> {
    let replacement = replacement.unwrap_or(n_rows < if classification { 40_000 } else { 10_000 });
    if n_rows == 0 { return Err(ForestError::new("X must contain at least one row")); }
    if n_trees == Some(0) { return Err(ForestError::new("n_trees must be greater than zero")); }
    if output_dimensions == 0 { return Err(ForestError::new("output_dimensions must be greater than zero")); }
    let fraction = bootstrap_fraction.unwrap_or(if oob { 0.8 } else { 1.0 });
    if !fraction.is_finite() || fraction <= 0.0 { return Err(ForestError::new("bootstrap_fraction must be finite and greater than zero")); }
    if !replacement && fraction > 1.0 { return Err(ForestError::new("bootstrap_fraction cannot exceed 1 without replacement")); }
    if bootstrap_max == Some(0) { return Err(ForestError::new("bootstrap_max must be greater than zero")); }
    let mut rows_per_tree = ((n_rows as f32 * fraction) as usize).max(1);
    if let Some(max) = bootstrap_max { rows_per_tree = rows_per_tree.min(max.saturating_mul(output_dimensions)); }
    let n_trees = n_trees.unwrap_or_else(|| 2_000_000_usize.div_ceil(rows_per_tree).clamp(32, 64));
    let pool_rows = n_rows.min(n_trees.saturating_mul(rows_per_tree).saturating_mul(63).div_ceil(100));
    Ok(FitPlan { n_trees, rows_per_tree, pool_rows, replacement })
}

pub fn uniform_sample_indices(n_rows: usize, sample_rows: usize, seed: Option<u64>, stream: u64) -> Vec<usize> {
    if sample_rows >= n_rows { return (0..n_rows).collect(); }
    let seed = seed.unwrap_or_else(rand::random) ^ stream.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut rng = StdRng::seed_from_u64(seed);
    rand::seq::index::sample(&mut rng, n_rows, sample_rows).into_vec()
}

pub(crate) fn oob_rows(n_rows: usize, config: &Config, rows: Option<usize>) -> Option<Vec<usize>> {
    config.oob.then(|| {
        let sample_rows = rows.or(config.bootstrap_max).unwrap_or(n_rows).min(n_rows);
        uniform_sample_indices(n_rows, sample_rows, config.seed, 3)
    })
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Tree<C = f32> { pub(crate) nodes: Vec<TreeNode<C, f32>> }

impl Tree {
    fn root_value(&self) -> f32 { self.nodes[0].value }

    fn structure(&self) -> (usize, usize, usize) { structure(&self.nodes) }
}

impl PredictionTree for Tree {
    fn prediction_bytes(&self) -> usize { std::mem::size_of_val(self.nodes.as_slice()) }
    fn add_prediction_by(&self, value: impl Fn(usize) -> f32, output: &mut [f32]) { output[0] += native_leaf(&self.nodes, value) }
}

impl TrainingTree for Tree<u32> {
    type Native = Tree;
    fn add_prediction(&self, x: &EncodedData, row: usize, output: &mut [f32]) { output[0] += training_leaf(&self.nodes, x, row) }
    fn into_native(self, x: &EncodedData) -> Tree { Tree { nodes: native_nodes(self.nodes, x) } }
}

#[derive(Clone, Debug)]
pub struct Forest { pub(crate) fitted: FittedTrees<Tree> }

impl Forest {
    /// Fit to encoded training data `x`. With OOB enabled, `tracking` names the rows to evaluate.
    pub fn fit(x: &EncodedData, y: ArrayView1<'_, f32>, config: &Config, tracking: Option<&[usize]>) -> Result<Self, ForestError> {
        Ok(Self::fit_batch(x, y, from_ref(config), None, tracking)?.remove(0))
    }

    /// Fit one forest per configuration. With OOB enabled, each evaluates the rows in `tracking`, or else samples at most `oob_rows` of them.
    pub fn fit_batch(
        x: &EncodedData, y: ArrayView1<'_, f32>, configs: &[Config], oob_rows: Option<usize>, tracking: Option<&[usize]>) -> Result<Vec<Self>, ForestError> {
        if y.iter().any(|v| !v.is_finite()) { return Err(ForestError::new("targets must all be finite")); }
        let fits = fit_trees(
            x, y.len(), OutputLayout { task: Task::Regression, leaf_outputs: 1, sample_scale: 1 }, configs, oob_rows, tracking, |_| (),
            |x, rows, config, _, rng| {
                let mut finder = SplitFinder::new(x, config, MeanTally::new(y, config.split_prior_rows));
                let (nodes, gains) = grow_tree(x, rows, |rows, value| {
                    let branch = finder.find(rows, rng);
                    *value = if branch.is_some() { finder.tally.mean() } else { rows.iter().map(|&row| y[row as usize]).sum::<f32>() / rows.len() as f32 };
                    branch
                });
                (Tree { nodes }, gains)
            })?;
        Ok(fits.into_iter().map(|fitted| Self { fitted }).collect())
    }

    pub fn combined(&self, other: &Self) -> Result<Self, ForestError> { Ok(Self { fitted: self.fitted.combined(&other.fitted)? }) }

    pub fn predict(&self, x: ArrayView2<'_, f32>) -> Result<Vec<f32>, ForestError> {
        validate_prediction_data(x, self.n_features())?;
        if self.n_features() == 0 {
            let prediction = self.fitted.trees.iter().map(|t| t.root_value()).sum::<f32>() / self.n_trees() as f32;
            return Ok(vec![prediction; x.nrows()]);
        }
        Ok(self.fitted.predict_outputs(1, x))
    }

    pub fn predict_trees(&self, x: ArrayView2<'_, f32>) -> Result<Array2<f32>, ForestError> {
        validate_prediction_data(x, self.n_features())?;
        let predictions = if self.n_features() == 0 { (0..x.nrows()).flat_map(|_| self.fitted.trees.iter().map(|t| t.root_value())).collect() } else {
            let x = x.as_standard_layout();
            let mut predictions = vec![0.0; x.nrows() * self.n_trees()];
            predictions.par_chunks_mut(self.n_trees()).zip(x.as_slice().unwrap().par_chunks_exact(self.n_features())).for_each(|(predictions, row)| {
                for (prediction, tree) in predictions.iter_mut().zip(&self.fitted.trees) { *prediction = native_leaf(&tree.nodes, |col| row[col]); }
            });
            predictions
        };
        Ok(Array2::from_shape_vec((x.nrows(), self.n_trees()), predictions).unwrap())
    }

    pub fn explain(&self, x: ArrayView2<'_, f32>) -> Result<(Vec<f32>, f32, Array2<f32>), ForestError> {
        validate_prediction_data(x, self.n_features())?;
        let n_trees = self.n_trees() as f32;
        let bias = self.fitted.trees.iter().map(|t| t.root_value()).sum::<f32>() / n_trees;
        if self.n_features() == 0 { return Ok((vec![bias; x.nrows()], bias, Array2::zeros((x.nrows(), 0)))); }
        let mut predictions = vec![0.0; x.nrows()];
        let mut contributions = vec![0.0; x.nrows() * self.n_features()];
        predictions.par_iter_mut().zip(contributions.par_chunks_mut(self.n_features())).enumerate().for_each(|(row_idx, (prediction, contributions))| {
            for tree in &self.fitted.trees {
                *prediction += walk_native(&tree.nodes, |col| x[[row_idx, col]], |node, child| contributions[node.feature()] += child.value - node.value);
            }
            *prediction /= n_trees;
            contributions.iter_mut().for_each(|value| *value /= n_trees);
        });
        Ok((predictions, bias, Array2::from_shape_vec((x.nrows(), self.n_features()), contributions).unwrap()))
    }

    pub fn predict_arrow(&self, encoder: &Encoder, batch: &RecordBatch) -> Result<Vec<f32>, ForestError> {
        arrow_blocks(encoder, batch, self.n_features(), 1, |x| self.predict(x), |mut a, b| { a.extend(b); a })
    }

    pub fn predict_trees_arrow(&self, encoder: &Encoder, batch: &RecordBatch) -> Result<Array2<f32>, ForestError> {
        arrow_blocks(encoder, batch, self.n_features(), self.n_trees(), |x| self.predict_trees(x), append_matrix)
    }

    pub fn explain_arrow(&self, encoder: &Encoder, batch: &RecordBatch) -> Result<(Vec<f32>, f32, Array2<f32>), ForestError> {
        arrow_blocks(encoder, batch, self.n_features(), self.n_features() + 1, |x| self.explain(x), |(mut p, b, c), (p2, _, c2)| {
            p.extend(p2);
            (p, b, append_matrix(c, c2))
        })
    }

    pub fn n_trees(&self) -> usize { self.fitted.trees.len() }

    pub fn n_features(&self) -> usize { self.fitted.n_features() }

    pub fn tree_structures(&self) -> Vec<(usize, usize, usize)> { self.fitted.trees.iter().map(|t| t.structure()).collect() }

    pub fn split_counts_by_depth(&self) -> Vec<Vec<(usize, usize)>> {
        let max_depth = self.fitted.trees.iter().map(|tree| tree.structure().2).max().unwrap_or(0);
        let mut counts = vec![vec![(0, 0); max_depth + 1]; self.n_features()];
        for tree in &self.fitted.trees {
            let mut stack = vec![(0, 0)];
            while let Some((index, depth)) = stack.pop() {
                let node = &tree.nodes[index];
                if node.is_leaf() { continue; }
                let count = &mut counts[node.feature()][depth];
                count.0 += 1;
                count.1 += usize::from(node.equality());
                stack.push((node.child as usize, depth + 1));
                stack.push((node.child as usize + 1, depth + 1));
            }
        }
        counts
    }

    pub fn feature_importances(&self) -> &[f32] { &self.fitted.importances }

    pub fn oob(&self) -> Option<&Oob> { self.fitted.oob.as_ref() }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForestError { message: String }

impl ForestError { pub fn new(message: impl Into<String>) -> Self { Self { message: message.into() } } }

impl fmt::Display for ForestError { fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "{}", self.message) } }

impl std::error::Error for ForestError {}

/// Checks everything about a batch of fits except its targets. `tracking` replaces the OOB sample that each configuration would draw.
pub(crate) fn validate_fits(configs: &[Config], task: Task, oob_sample: Option<usize>, tracking: Option<&[usize]>, n_rows: usize) -> Result<(), ForestError> {
    if configs.is_empty() { return Err(ForestError::new("batch must contain at least one configuration")); }
    configs.iter().try_for_each(|config| config.validate(task))?;
    if oob_sample == Some(0) { return Err(ForestError::new("OOB evaluation rows must be greater than zero")); }
    if let Some(rows) = tracking {
        if configs.iter().any(|config| !config.oob) { return Err(ForestError::new("tracking rows require oob=true")); }
        if rows.is_empty() || rows.iter().any(|&row| row >= n_rows) { return Err(ForestError::new("tracking rows are empty or out of range")); }
    }
    Ok(())
}

pub(crate) fn validate_prediction_data(x: ArrayView2<'_, f32>, n_features: usize) -> Result<(), ForestError> {
    if x.ncols() != n_features { return Err(ForestError::new(format!("expected {n_features} features, got {}", x.ncols()))); }
    if x.iter().any(|v| v.is_infinite()) { return Err(ForestError::new("features cannot contain infinities")); }
    Ok(())
}

pub(crate) fn tree_sample_size(n_rows: usize, config: &Config) -> usize {
    let mut sample_size = config.sample_rows.unwrap_or_else(|| {
        let mut size = ((n_rows as f32 * config.resolved_bootstrap_fraction()) as usize).max(1);
        if let Some(max) = config.bootstrap_max { size = size.min(max); }
        size
    });
    if !config.replacement { sample_size = sample_size.min(n_rows); }
    sample_size
}

pub(crate) fn sample_rows(n_rows: usize, config: &Config, rng: &mut StdRng) -> Vec<u32> {
    let sample_size = tree_sample_size(n_rows, config);
    if config.replacement { (0..sample_size).map(|_| u32::try_from(rng.random_range(0..n_rows)).unwrap()).collect() } else {
        rand::seq::index::sample(rng, n_rows, sample_size).into_vec().into_iter().map(|row| u32::try_from(row).unwrap()).collect()
    }
}
