use ndarray::{ArrayView1, ArrayView2};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::slice::from_ref;

use crate::class_split::ClassTally;
use crate::ensemble::{FittedTrees, Oob, TrainingTree, combined_importance, fit_trees};
use crate::forest::validate_prediction_data;
use crate::prediction::{PredictionTree, add_block, predict_outputs, row_block_size, trees_per_batch};
use crate::projection::TrainingData;
use crate::split::SplitFinder;
use crate::tree::{TreeNode, grow_tree, native_leaf, native_nodes, structure, training_leaf};
use crate::{Config, Encoder, ForestError};

/// Each leaf's value is its position in `probabilities`, which holds `n_classes` numbers per leaf.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
struct ClassTree<C = f32> { nodes: Vec<TreeNode<C, u32>>, probabilities: Vec<f32>, n_classes: usize }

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
    fn add_prediction(&self, x: TrainingData<'_>, row: usize, output: &mut [f32]) { self.add_leaf(training_leaf(&self.nodes, x, row), output) }
    fn into_native(self, x: TrainingData<'_>) -> ClassTree {
        ClassTree { nodes: native_nodes(self.nodes, x), probabilities: self.probabilities, n_classes: self.n_classes }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClassifierForest { trees: Vec<ClassTree>, n_features: usize, n_classes: usize, feature_importances: Vec<f32>, #[serde(skip)] oob: Option<Oob> }

impl ClassifierForest {
    pub(crate) fn validate_loaded(&self, encoded_features: usize) -> Result<(), ForestError> {
        if self.trees.is_empty() || self.n_classes < 2 { return Err(ForestError::new("saved classifier dimensions are invalid")); }
        if self.n_features != encoded_features || self.feature_importances.len() != encoded_features {
            return Err(ForestError::new("saved classifier feature dimensions are inconsistent"));
        }
        for tree in &self.trees {
            if tree.nodes.is_empty() || tree.n_classes != self.n_classes || tree.probabilities.len() % self.n_classes != 0 {
                return Err(ForestError::new("saved classifier tree dimensions are invalid"));
            }
            let leaves = tree.probabilities.len() / self.n_classes;
            if tree.probabilities.iter().any(|value| !value.is_finite()) { return Err(ForestError::new("saved classifier contains a non-finite value")); }
            for node in &tree.nodes {
                if !node.cut_val.is_finite() || node.is_leaf() && node.value as usize >= leaves
                    || !node.is_leaf() && (node.feature() >= encoded_features || node.child as usize + 1 >= tree.nodes.len()) {
                        return Err(ForestError::new("saved classifier contains an invalid node index"));
                    }
            }
        }
        Ok(())
    }

    fn class_index(probabilities: &[f32]) -> u32 {
        probabilities.iter().enumerate().reduce(|best, item| if item.1 > best.1 { item } else { best }).unwrap().0 as u32
    }

    /// Fit to `x`, the ranks `encoder` produced from its training rows, and class ids `y` in `0..n_classes`. With OOB enabled, `tracking` names the rows to evaluate.
    pub fn fit(
        x: ArrayView2<'_, u32>, encoder: &Encoder, y: ArrayView1<'_, u32>, n_classes: usize, config: &Config, tracking: Option<&[usize]>
    ) -> Result<Self, ForestError> { Ok(Self::fit_batch(x, encoder, y, n_classes, from_ref(config), None, tracking)?.remove(0)) }

    /// Fit one forest per configuration. With OOB enabled, each evaluates the rows in `tracking`, or else samples at most `oob_rows` of them.
    pub fn fit_batch(
        x: ArrayView2<'_, u32>, encoder: &Encoder, y: ArrayView1<'_, u32>, n_classes: usize, configs: &[Config], oob_rows: Option<usize>,
        tracking: Option<&[usize]>) -> Result<Vec<Self>, ForestError> {
        if n_classes < 2 { return Err(ForestError::new("classification requires at least two classes")); }
        if y.iter().any(|&class| class as usize >= n_classes) { return Err(ForestError::new("targets contain a class outside 0..n_classes")); }
        let fits = fit_trees(x, encoder, y.len(), n_classes, configs, oob_rows, tracking, |x, rows, config, rng| {
            let mut finder = SplitFinder::new(x, config, ClassTally::new(y, rows, n_classes, config));
            let mut probabilities = Vec::new();
            let (nodes, gains) = grow_tree(x, rows, |rows, leaf| {
                let branch = finder.find(rows, rng);
                if branch.is_none() {
                    let start = probabilities.len();
                    *leaf = u32::try_from(start / n_classes).expect("tree has too many leaves");
                    probabilities.resize(start + n_classes, 0.0);
                    for &row in rows { probabilities[start + y[row as usize] as usize] += 1.0; }
                    for value in &mut probabilities[start..] { *value /= rows.len() as f32; }
                }
                branch
            });
            (ClassTree { nodes, probabilities, n_classes }, gains)
        })?;
        Ok(fits.into_iter()
            .map(|FittedTrees { trees, importances, oob }| Self { trees, n_features: importances.len(), n_classes, feature_importances: importances, oob })
            .collect())
    }

    pub fn combined(&self, other: &Self) -> Result<Self, ForestError> {
        if self.n_features != other.n_features || self.n_classes != other.n_classes || self.oob_indices() != other.oob_indices() {
            return Err(ForestError::new("forests have incompatible class, feature, or OOB dimensions"));
        }
        let left_trees = self.trees.len();
        let right_trees = other.trees.len();
        let mut trees = self.trees.clone();
        trees.extend(other.trees.iter().cloned());
        let feature_importances = combined_importance(&self.feature_importances, &other.feature_importances, left_trees, right_trees);
        let oob = self.oob.as_ref().zip(other.oob.as_ref()).map(|(left, right)| left.combined(right));
        Ok(Self { trees, n_features: self.n_features, n_classes: self.n_classes, feature_importances, oob })
    }

    pub fn predict_proba(&self, x: ArrayView2<'_, f32>) -> Result<Vec<f32>, ForestError> {
        validate_prediction_data(x, self.n_features)?;
        Ok(predict_outputs(&self.trees, self.n_features, self.n_classes, x))
    }

    pub fn predict(&self, x: ArrayView2<'_, f32>) -> Result<Vec<u32>, ForestError> {
        validate_prediction_data(x, self.n_features)?;
        let mut predictions = vec![0; x.nrows()];
        if x.nrows() == 0 { return Ok(predictions); }
        let x = x.as_standard_layout();
        let data = x.as_slice().unwrap();
        let block_rows = row_block_size(x.nrows());
        let trees_per_batch = self.prediction_trees_per_batch();
        predictions.par_chunks_mut(block_rows).enumerate().for_each_init(|| vec![0.0; block_rows * self.n_classes], |probabilities, (block, predictions)| {
            let output = &mut probabilities[..predictions.len() * self.n_classes];
            add_block(&self.trees, self.n_features, self.n_classes, &data[block * block_rows * self.n_features..], output, trees_per_batch);
            for (prediction, probabilities) in predictions.iter_mut().zip(output.chunks_exact(self.n_classes)) {
                *prediction = Self::class_index(probabilities);
            }
        });
        Ok(predictions)
    }

    pub fn n_features(&self) -> usize { self.n_features }
    pub fn n_trees(&self) -> usize { self.trees.len() }

    pub fn tree_structures(&self) -> Vec<(usize, usize, usize)> { self.trees.iter().map(|tree| structure(&tree.nodes)).collect() }
    pub fn n_classes(&self) -> usize { self.n_classes }
    pub fn prediction_trees_per_batch(&self) -> usize { trees_per_batch(&self.trees) }
    pub fn feature_importances(&self) -> &[f32] { &self.feature_importances }
    pub fn oob_decision(&self) -> Option<&[f32]> { self.oob.as_ref().map(|oob| &*oob.values) }
    pub fn oob_counts(&self) -> Option<&[u32]> { self.oob.as_ref().map(|oob| &*oob.counts) }
    pub fn oob_indices(&self) -> Option<&[usize]> { self.oob.as_ref().map(|oob| &*oob.indices) }
}
