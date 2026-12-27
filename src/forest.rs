use ndarray::{ArrayView1, ArrayView2};
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;
use std::{fmt, slice::from_ref};

use crate::ensemble::{FittedTrees, Oob, OutputLayout, TrainingTree, combined_importance, fit_trees};
use crate::mean_split::MeanTally;
use crate::prediction::{PredictionTree, predict_outputs};
use crate::preprocessing::{Encoder, Trend};
use crate::projection::TrainingData;
use crate::split::SplitFinder;
use crate::tree::{TreeNode, grow_tree, native_leaf, native_nodes, structure, training_leaf};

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
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MultiLabelSplit { EntropyUniform, #[default] EntropyUnweighted, GaussianNodeStd }

impl MultiLabelSplit {
    pub fn as_str(self) -> &'static str {
        match self { Self::EntropyUniform => "entropy_uniform", Self::EntropyUnweighted => "entropy_unweighted", Self::GaussianNodeStd => "gaussian_node_std" }
    }

    pub fn parse(name: &str) -> Result<Self, ForestError> {
        match name {
            "entropy_uniform" => Ok(Self::EntropyUniform), "entropy_unweighted" => Ok(Self::EntropyUnweighted),
            "gaussian_node_std" => Ok(Self::GaussianNodeStd), _ => Err(ForestError::new(format!("unknown multilabel_split {name:?}")))
        }
    }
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

    pub(crate) fn validate(&self) -> Result<(), ForestError> {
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

    fn predict_by(&self, value: impl Fn(usize) -> f32) -> f32 { self.predict_dyn(&value) }

    fn predict_dyn(&self, value: &dyn Fn(usize) -> f32) -> f32 { native_leaf(&self.nodes, value) }

    fn structure(&self) -> (usize, usize, usize) { structure(&self.nodes) }

    fn explain_by(&self, value: impl Fn(usize) -> f32, contributions: &mut [f32]) -> f32 { self.explain_dyn(&value, contributions) }

    fn explain_dyn(&self, value: &dyn Fn(usize) -> f32, contributions: &mut [f32]) -> f32 {
        let mut node_idx = 0;
        loop {
            let node = &self.nodes[node_idx];
            if node.is_leaf() { return node.value; }
            let value = value(node.feature());
            let go_right = usize::from(if value.is_nan() { node.missing_right() }
            else if node.equality() { value != node.cut_val }
            else { value > node.cut_val });
            let child = &self.nodes[node.child as usize + go_right];
            contributions[node.feature()] += child.value - node.value;
            node_idx = node.child as usize + go_right;
        }
    }
}

impl PredictionTree for Tree {
    fn prediction_bytes(&self) -> usize { std::mem::size_of_val(self.nodes.as_slice()) }
    fn add_prediction_by(&self, value: impl Fn(usize) -> f32, output: &mut [f32]) { output[0] += self.predict_by(value) }
}

impl TrainingTree for Tree<u32> {
    type Native = Tree;
    fn add_prediction(&self, x: TrainingData<'_>, row: usize, output: &mut [f32]) { output[0] += training_leaf(&self.nodes, x, row) }
    fn into_native(self, x: TrainingData<'_>) -> Tree { Tree { nodes: native_nodes(self.nodes, x) } }
}

#[derive(Clone, Debug)]
pub struct Forest { trees: Vec<Tree>, n_features: usize, feature_importances: Vec<f32>, pub trend: Option<Trend>, oob: Option<Oob> }

impl Forest {
    pub(crate) fn trees(&self) -> &[Tree] { &self.trees }

    pub(crate) fn from_loaded(trees: Vec<Tree>, n_features: usize, feature_importances: Vec<f32>, trend: Option<Trend>) -> Self {
        Self { trees, n_features, feature_importances, trend, oob: None }
    }
    pub(crate) fn validate_loaded(&self, encoded_features: usize) -> Result<(), ForestError> {
        if self.trees.is_empty() { return Err(ForestError::new("saved forest contains no trees")); }
        if self.n_features != encoded_features || self.feature_importances.len() != encoded_features {
            return Err(ForestError::new("saved forest feature dimensions are inconsistent"));
        }
        if let Some(trend) = self.trend
            && (trend.feature >= encoded_features || !trend.intercept.is_finite() || !trend.slope.is_finite() || !trend.mean.is_finite()) {
                return Err(ForestError::new("saved forest contains an invalid trend"));
            }
        for tree in &self.trees {
            if tree.nodes.is_empty() { return Err(ForestError::new("saved forest contains an empty tree")); }
            for node in &tree.nodes {
                if !node.cut_val.is_finite() || !node.value.is_finite() { return Err(ForestError::new("saved forest contains a non-finite value")); }
                if !node.is_leaf() && (node.feature() >= encoded_features || node.child as usize + 1 >= tree.nodes.len()) {
                    return Err(ForestError::new("saved forest contains an invalid node index"));
                }
            }
        }
        Ok(())
    }

    /// Fit to `x`, the ranks `encoder` produced from its training rows. With OOB enabled, `tracking` names the rows to evaluate.
    pub fn fit(
        x: ArrayView2<'_, u32>, encoder: &Encoder, y: ArrayView1<'_, f32>, config: &Config, tracking: Option<&[usize]>, trend: Option<(Trend, &[f32])>
    ) -> Result<Self, ForestError> { Ok(Self::fit_batch(x, encoder, y, from_ref(config), None, tracking, trend)?.remove(0)) }

    /// Fit one forest per configuration. With OOB enabled, each evaluates the rows in `tracking`, or else samples at most `oob_rows` of them.
    pub fn fit_batch(
        x: ArrayView2<'_, u32>, encoder: &Encoder, y: ArrayView1<'_, f32>, configs: &[Config], oob_rows: Option<usize>, tracking: Option<&[usize]>,
        trend: Option<(Trend, &[f32])>) -> Result<Vec<Self>, ForestError> {
        if y.iter().any(|v| !v.is_finite()) { return Err(ForestError::new("targets must all be finite")); }
        let residual = match trend {
            Some((t, values)) => {
                if values.len() != y.len() { return Err(ForestError::new("trend length must match the training rows")); }
                if t.feature >= encoder.n_features() || !t.intercept.is_finite() || !t.slope.is_finite() || !t.mean.is_finite()
                    || values.iter().any(|v| !v.is_finite()) { return Err(ForestError::new("trend contains an invalid value")); }
                Some(ndarray::Array1::from_iter(y.iter().zip(values).map(|(target, base)| target - base)))
            }
            None => None,
        };
        let fit_y = residual.as_ref().map_or(y, |r| r.view());
        let fits =
            fit_trees(x, encoder, fit_y.len(), OutputLayout { leaf_outputs: 1, sample_scale: 1 }, configs, oob_rows, tracking, |x, rows, config, rng| {
                let mut finder = SplitFinder::new(x, config, MeanTally::new(fit_y, config.split_prior_rows));
                let (nodes, gains) = grow_tree(x, rows, |rows, value| {
                    let branch = finder.find(rows, rng);
                    *value = if branch.is_some() { finder.tally.mean() } else { rows.iter().map(|&row| fit_y[row as usize]).sum::<f32>() / rows.len() as f32 };
                    branch
                });
                (Tree { nodes }, gains)
            })?;
        let trend_meta = trend.map(|(t, _)| t);
        Ok(fits.into_iter().map(|FittedTrees { trees, importances, mut oob }| {
            if let (Some(oob), Some((_, values))) = (&mut oob, trend) { for (pred, &row) in oob.values.iter_mut().zip(&oob.indices) { *pred += values[row]; } }
            Self { trees, n_features: importances.len(), feature_importances: importances, trend: trend_meta, oob }
        }).collect())
    }

    pub fn combined(&self, other: &Self) -> Result<Self, ForestError> {
        if self.n_features != other.n_features || self.trend != other.trend || self.oob_indices() != other.oob_indices() {
            return Err(ForestError::new("forests have incompatible feature or OOB dimensions"));
        }
        let left_trees = self.trees.len();
        let right_trees = other.trees.len();
        let mut trees = self.trees.clone();
        trees.extend(other.trees.iter().cloned());
        let feature_importances = combined_importance(&self.feature_importances, &other.feature_importances, left_trees, right_trees);
        let oob = self.oob.as_ref().zip(other.oob.as_ref()).map(|(left, right)| left.combined(right));
        Ok(Self { trees, trend: self.trend, n_features: self.n_features, feature_importances, oob })
    }

    pub fn predict(&self, x: ArrayView2<'_, f32>) -> Result<Vec<f32>, ForestError> {
        validate_prediction_data(x, self.n_features)?;
        if self.n_features == 0 {
            let prediction = self.trees.iter().map(Tree::root_value).sum::<f32>() / self.trees.len() as f32;
            return Ok(vec![prediction; x.nrows()]);
        }
        let mut outputs = predict_outputs(&self.trees, self.n_features, 1, x);
        if let Some(trend) = self.trend { for (output, row) in outputs.iter_mut().zip(x.rows()) { *output += trend.at(row[trend.feature] as f64); } }
        Ok(outputs)
    }

    pub fn predict_trees(&self, x: ArrayView2<'_, f32>) -> Result<Vec<f32>, ForestError> {
        validate_prediction_data(x, self.n_features)?;
        if self.n_features == 0 { return Ok((0..x.nrows()).flat_map(|_| self.trees.iter().map(Tree::root_value)).collect()); }
        let x = x.as_standard_layout();
        let mut predictions = vec![0.0; x.nrows() * self.trees.len()];
        predictions.par_chunks_mut(self.trees.len()).zip(x.as_slice().unwrap().par_chunks_exact(self.n_features)).for_each(|(predictions, row)| {
            let trend = self.trend.map(|trend| trend.at(row[trend.feature] as f64));
            for (prediction, tree) in predictions.iter_mut().zip(&self.trees) {
                *prediction = tree.predict_by(|col| row[col]);
                if let Some(offset) = trend { *prediction += offset; }
            }
        });
        Ok(predictions)
    }

    pub fn explain(&self, x: ArrayView2<'_, f32>) -> Result<(Vec<f32>, f32, Vec<f32>), ForestError> {
        validate_prediction_data(x, self.n_features)?;
        let n_trees = self.trees.len() as f32;
        let mut bias = self.trees.iter().map(Tree::root_value).sum::<f32>() / n_trees;
        if let Some(trend) = self.trend { bias += trend.mean; }
        if self.n_features == 0 { return Ok((vec![bias; x.nrows()], bias, Vec::new())); }
        let mut predictions = vec![0.0; x.nrows()];
        let mut contributions = vec![0.0; x.nrows() * self.n_features];
        predictions.par_iter_mut().zip(contributions.par_chunks_mut(self.n_features)).enumerate().for_each(|(row_idx, (prediction, contributions))| {
            for tree in &self.trees { *prediction += tree.explain_by(|col| x[[row_idx, col]], contributions); }
            *prediction /= n_trees;
            contributions.iter_mut().for_each(|value| *value /= n_trees);
            if let Some(trend) = self.trend {
                let offset = trend.at(x[[row_idx, trend.feature]] as f64);
                *prediction += offset;
                contributions[trend.feature] += offset - trend.mean;
            }
        });
        Ok((predictions, bias, contributions))
    }

    pub fn n_trees(&self) -> usize { self.trees.len() }

    pub fn n_features(&self) -> usize { self.n_features }

    pub fn tree_structures(&self) -> Vec<(usize, usize, usize)> { self.trees.iter().map(Tree::structure).collect() }

    pub fn split_counts_by_depth(&self) -> Vec<Vec<(usize, usize)>> {
        let max_depth = self.trees.iter().map(|tree| tree.structure().2).max().unwrap_or(0);
        let mut counts = vec![vec![(0, 0); max_depth + 1]; self.n_features];
        for tree in &self.trees {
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

    pub fn feature_importances(&self) -> &[f32] { &self.feature_importances }

    pub fn oob_prediction(&self) -> Option<&[f32]> { self.oob.as_ref().map(|oob| &*oob.values) }

    pub fn oob_counts(&self) -> Option<&[u32]> { self.oob.as_ref().map(|oob| &*oob.counts) }

    pub fn oob_indices(&self) -> Option<&[usize]> { self.oob.as_ref().map(|oob| &*oob.indices) }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ForestError { message: String }

impl ForestError { pub fn new(message: impl Into<String>) -> Self { Self { message: message.into() } } }

impl fmt::Display for ForestError { fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { write!(f, "{}", self.message) } }

impl std::error::Error for ForestError {}

/// Checks everything about a batch of fits except its targets. `tracking` replaces the OOB sample that each configuration would draw.
pub(crate) fn validate_fits(configs: &[Config], oob_sample: Option<usize>, tracking: Option<&[usize]>, n_rows: usize) -> Result<(), ForestError> {
    if configs.is_empty() { return Err(ForestError::new("batch must contain at least one configuration")); }
    configs.iter().try_for_each(Config::validate)?;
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

pub(crate) fn sample_rows(n_rows: usize, config: &Config, rng: &mut StdRng) -> Vec<u32> {
    let mut sample_size = config.sample_rows.unwrap_or_else(|| {
        let mut size = ((n_rows as f32 * config.resolved_bootstrap_fraction()) as usize).max(1);
        if let Some(max) = config.bootstrap_max { size = size.min(max); }
        size
    });
    if !config.replacement { sample_size = sample_size.min(n_rows); }
    if config.replacement { (0..sample_size).map(|_| u32::try_from(rng.random_range(0..n_rows)).unwrap()).collect() } else {
        rand::seq::index::sample(rng, n_rows, sample_size).into_vec().into_iter().map(|row| u32::try_from(row).unwrap()).collect()
    }
}
