use arrow_array::RecordBatch;
use ndarray::{Array2, ArrayView1, ArrayView2};
use rand::rngs::StdRng;
use rayon::prelude::*;
use std::slice::from_ref;

use crate::class_split::{ClassTally, LabelSetup, MultiLabelTally, ProjectionTally, n_log_n_table};
use crate::ensemble::{FittedTrees, Oob, OutputLayout, TrainingTree, fit_trees};
use crate::forest::validate_prediction_data;
use crate::prediction::{PredictionTree, append_matrix, arrow_blocks, row_block_size};
use crate::projection::EncodedData;
use crate::split::{SplitFinder, Tally};
use crate::tree::{TreeNode, grow_tree, native_leaf, native_nodes, structure, training_leaf};
use crate::{Config, Encoder, ForestError, MultiLabelSplit, Task};

pub(crate) fn validate_label_weights(weights: &[f32], n_labels: usize) -> Result<(), ForestError> {
    if weights.len() != n_labels { return Err(ForestError::new(format!("expected {n_labels} label weights, got {}", weights.len()))); }
    if weights.iter().any(|&w| !w.is_finite() || w < 0.0) { return Err(ForestError::new("label_weights must be finite and non-negative")); }
    if !weights.iter().any(|&w| w > 0.0) { return Err(ForestError::new("label_weights must contain at least one positive weight")); }
    Ok(())
}

/// Each leaf's value is its position in `probabilities`, which holds `n_classes` numbers per leaf.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ClassTree<C = f32> { pub(crate) nodes: Vec<TreeNode<C, u32>>, pub(crate) probabilities: Vec<f32>, pub(crate) n_classes: usize }

impl<C> ClassTree<C> {
    fn add_leaf(&self, leaf: u32, output: &mut [f32]) {
        let start = leaf as usize * self.n_classes;
        for (total, value) in output.iter_mut().zip(&self.probabilities[start..start + self.n_classes]) { *total += value; }
    }
}

impl PredictionTree for ClassTree {
    fn prediction_bytes(&self) -> usize { std::mem::size_of_val(self.nodes.as_slice()) + std::mem::size_of_val(self.probabilities.as_slice()) }
    fn add_prediction_by(&self, value: impl Fn(usize) -> f32, output: &mut [f32]) { self.add_leaf(native_leaf(&self.nodes, value), output) }
}

impl TrainingTree for ClassTree<u32> {
    type Native = ClassTree;
    fn add_prediction(&self, x: &EncodedData, row: usize, output: &mut [f32]) { self.add_leaf(training_leaf(&self.nodes, x, row), output) }
    fn into_native(self, x: &EncodedData) -> ClassTree {
        ClassTree { nodes: native_nodes(self.nodes, x), probabilities: self.probabilities, n_classes: self.n_classes }
    }
}

fn grow_class_tree<T: Tally>(
    x: &EncodedData, rows: &mut [u32], n_classes: usize, mut finder: SplitFinder<'_, T>, rng: &mut StdRng, accumulate: impl Fn(&[u32], &mut [f32])
) -> (ClassTree<u32>, Vec<f32>) {
    let mut probabilities = Vec::new();
    let (nodes, gains) = grow_tree(x, rows, |rows, leaf| {
        let branch = finder.find(rows, rng);
        if branch.is_none() {
            let start = probabilities.len();
            *leaf = u32::try_from(start / n_classes).expect("tree has too many leaves");
            probabilities.resize(start + n_classes, 0.0);
            accumulate(rows, &mut probabilities[start..]);
            let scale = 1.0 / rows.len() as f32;
            for value in &mut probabilities[start..] { *value *= scale; }
        }
        branch
    });
    (ClassTree { nodes, probabilities, n_classes }, gains)
}

#[derive(Clone, Debug)]
pub struct ClassifierForest { pub(crate) fitted: FittedTrees<ClassTree>, pub(crate) n_classes: usize, pub(crate) multilabel: bool }

impl ClassifierForest {
    fn class_index(probabilities: &[f32]) -> u32 {
        probabilities.iter().enumerate().reduce(|best, item| if item.1 > best.1 { item } else { best }).unwrap().0 as u32
    }

    /// Fit to encoded training data `x` and class ids `y` in `0..n_classes`. With OOB enabled, `tracking` names the rows to evaluate.
    pub fn fit(x: &EncodedData, y: ArrayView1<'_, u32>, n_classes: usize, config: &Config, tracking: Option<&[usize]>) -> Result<Self, ForestError> {
        Ok(Self::fit_batch(x, y, n_classes, from_ref(config), None, tracking)?.remove(0))
    }

    /// Fit one forest per configuration. With OOB enabled, each evaluates the rows in `tracking`, or else samples at most `oob_rows` of them.
    pub fn fit_batch(
        x: &EncodedData, y: ArrayView1<'_, u32>, n_classes: usize, configs: &[Config], oob_rows: Option<usize>, tracking: Option<&[usize]>
    ) -> Result<Vec<Self>, ForestError> {
        if n_classes < 2 { return Err(ForestError::new("classification requires at least two classes")); }
        if y.iter().any(|&class| class as usize >= n_classes) { return Err(ForestError::new("targets contain a class outside 0..n_classes")); }
        let fits = fit_trees(
            x, y.len(), OutputLayout { task: Task::Classification, leaf_outputs: n_classes, sample_scale: n_classes - 1 }, configs, oob_rows, tracking,
            |config| n_log_n_table(x.n_rows(), config), |x, rows, config, n_log_n, rng| {
                let finder = SplitFinder::new(x, config, ClassTally::new(y, rows, n_classes, config, n_log_n));
                grow_class_tree(x, rows, n_classes, finder, rng, |rows, leaf| {
                    for &row in rows { leaf[y[row as usize] as usize] += 1.0; }
                })
            })?;
        Ok(fits.into_iter().map(|fitted| Self { fitted, n_classes, multilabel: false }).collect())
    }

    /// Fit to encoded training data `x` and binary label matrix `y` of shape `(n_rows, n_labels)` with values 0 or 1.
    pub fn fit_multilabel(
        x: &EncodedData, y: ArrayView2<'_, u8>, label_weights: Option<&[f32]>, config: &Config, tracking: Option<&[usize]>) -> Result<Self, ForestError> {
        Ok(Self::fit_multilabel_batch(x, y, label_weights, from_ref(config), None, tracking)?.remove(0))
    }

    /// Fit one multi-label forest per configuration.
    pub fn fit_multilabel_batch(
        x: &EncodedData, y: ArrayView2<'_, u8>, label_weights: Option<&[f32]>, configs: &[Config], oob_rows: Option<usize>, tracking: Option<&[usize]>
    ) -> Result<Vec<Self>, ForestError> {
        let n_labels = y.ncols();
        if n_labels == 0 { return Err(ForestError::new("multi-label classification requires at least one label")); }
        if let Some(weights) = label_weights { validate_label_weights(weights, n_labels)?; }
        let y = y.as_standard_layout();
        let y_slice = y.as_slice().unwrap();
        if y_slice.iter().any(|&value| value > 1) { return Err(ForestError::new("multi-label targets must be 0 or 1")); }
        let n_rows = y.nrows();
        let has_varying = n_rows > 1 && y_slice[n_labels..].chunks_exact(n_labels).any(|row| row != &y_slice[..n_labels]);
        if !has_varying { return Err(ForestError::new("multi-label classification requires at least one non-constant label")); }
        let fits = fit_trees(
            x, n_rows, OutputLayout { task: Task::MultiLabel, leaf_outputs: n_labels, sample_scale: 1 }, configs, oob_rows, tracking,
            |config| LabelSetup::new(y_slice, n_labels, label_weights, n_rows, config), |x, rows, config, setup, rng| {
                let accumulate = |rows: &[u32], leaf: &mut [f32]| {
                    for &row in rows {
                        for (prob, &val) in leaf.iter_mut().zip(&y_slice[row as usize * n_labels..(row as usize + 1) * n_labels]) { *prob += val as f32; }
                    }
                };
                match config.multilabel_split {
                    MultiLabelSplit::EntropyUnweighted => {
                        grow_class_tree(x, rows, n_labels, SplitFinder::new(x, config, MultiLabelTally::new(setup)), rng, accumulate)
                    }
                    MultiLabelSplit::GaussianNodeStd => {
                        grow_class_tree(x, rows, n_labels, SplitFinder::new(x, config, ProjectionTally::new(setup)), rng, accumulate)
                    }
                }
            })?;
        Ok(fits.into_iter().map(|fitted| Self { fitted, n_classes: n_labels, multilabel: true }).collect())
    }

    pub fn combined(&self, other: &Self) -> Result<Self, ForestError> {
        if self.n_classes != other.n_classes || self.multilabel != other.multilabel {
            return Err(ForestError::new("forests have incompatible class dimensions"));
        }
        Ok(Self { fitted: self.fitted.combined(&other.fitted)?, n_classes: self.n_classes, multilabel: self.multilabel })
    }

    pub fn predict_proba(&self, x: ArrayView2<'_, f32>) -> Result<Array2<f32>, ForestError> {
        validate_prediction_data(x, self.n_features())?;
        Ok(Array2::from_shape_vec((x.nrows(), self.n_classes), self.fitted.predict_outputs(self.n_classes, x)).unwrap())
    }

    pub fn predict(&self, x: ArrayView2<'_, f32>) -> Result<Vec<u32>, ForestError> {
        if self.multilabel { return Err(ForestError::new("use predict_multilabel or predict_proba for a multi-label classifier")); }
        validate_prediction_data(x, self.n_features())?;
        let mut predictions = vec![0; x.nrows()];
        if x.nrows() == 0 { return Ok(predictions); }
        let x = x.as_standard_layout();
        let data = x.as_slice().unwrap();
        let block_rows = row_block_size(x.nrows());
        let trees_per_batch = self.prediction_trees_per_batch();
        predictions.par_chunks_mut(block_rows).enumerate().for_each_init(|| vec![0.0; block_rows * self.n_classes], |probabilities, (block, predictions)| {
            let output = &mut probabilities[..predictions.len() * self.n_classes];
            self.fitted.add_block(self.n_classes, &data[block * block_rows * self.n_features()..], output, trees_per_batch);
            for (prediction, probabilities) in predictions.iter_mut().zip(output.chunks_exact(self.n_classes)) {
                *prediction = Self::class_index(probabilities);
            }
        });
        Ok(predictions)
    }

    pub fn predict_multilabel(&self, x: ArrayView2<'_, f32>) -> Result<Array2<u8>, ForestError> {
        if !self.multilabel { return Err(ForestError::new("predict_multilabel requires a multi-label classifier")); }
        Ok(self.predict_proba(x)?.mapv(|p| u8::from(p >= 0.5)))
    }

    pub fn predict_arrow(&self, encoder: &Encoder, batch: &RecordBatch) -> Result<Vec<u32>, ForestError> {
        if self.multilabel { return Err(ForestError::new("use predict_multilabel or predict_proba for a multi-label classifier")); }
        arrow_blocks(encoder, batch, self.n_features(), 1, |x| self.predict(x), |mut a, b| { a.extend(b); a })
    }

    pub fn predict_proba_arrow(&self, encoder: &Encoder, batch: &RecordBatch) -> Result<Array2<f32>, ForestError> {
        arrow_blocks(encoder, batch, self.n_features(), self.n_classes, |x| self.predict_proba(x), append_matrix)
    }

    pub fn n_features(&self) -> usize { self.fitted.n_features() }
    pub fn n_trees(&self) -> usize { self.fitted.trees.len() }
    pub fn is_multilabel(&self) -> bool { self.multilabel }

    pub fn tree_structures(&self) -> Vec<(usize, usize, usize)> { self.fitted.trees.iter().map(|tree| structure(&tree.nodes)).collect() }
    pub fn n_classes(&self) -> usize { self.n_classes }
    pub fn prediction_trees_per_batch(&self) -> usize { self.fitted.trees_per_batch() }
    pub fn feature_importances(&self) -> &[f32] { &self.fitted.importances }
    pub fn oob(&self) -> Option<&Oob> { self.fitted.oob.as_ref() }
}
