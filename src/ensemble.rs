use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;
use std::sync::Arc;

use crate::forest::{oob_rows, sample_rows, validate_fits};
use crate::prediction::row_block_size;
use crate::projection::EncodedData;
use crate::{Config, ForestError, Task};

/// A tree that reads training ranks, until its cutoffs become native values.
pub(crate) trait TrainingTree: Send + Sync + Sized {
    type Native: Send + Sync;
    fn add_prediction(&self, x: &EncodedData, row: usize, output: &mut [f32]);
    fn into_native(self, x: &EncodedData) -> Self::Native;
}

/// Mean predictions for the rows at `indices` by the trees that didn't train on them, and how many trees that was.
#[derive(Clone, Debug)]
pub struct Oob { pub values: Vec<f32>, pub counts: Vec<u32>, pub indices: Vec<usize> }

impl Oob {
    /// Pool two forests' predictions for the same rows.
    fn combined(&self, other: &Self) -> Self {
        let counts: Vec<_> = self.counts.iter().zip(&other.counts).map(|(a, b)| a + b).collect();
        let outputs = self.values.len() / counts.len();
        let share = |oob: &Self, index: usize| { let count = oob.counts[index / outputs]; if count == 0 { 0.0 } else { oob.values[index] * count as f32 } };
        let values = (0..self.values.len()).map(|index| {
            let count = counts[index / outputs];
            if count == 0 { f32::NAN } else { (share(self, index) + share(other, index)) / count as f32 }
        }).collect();
        Self { values, counts, indices: self.indices.clone() }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct OutputLayout { pub task: Task, pub leaf_outputs: usize, pub sample_scale: usize }

#[derive(Clone, Debug)]
pub(crate) struct FittedTrees<T> { pub trees: Vec<Arc<T>>, pub importances: Vec<f32>, pub oob: Option<Oob> }

impl<T> FittedTrees<T> {
    pub fn new(trees: impl IntoIterator<Item = T>, importances: Vec<f32>, oob: Option<Oob>) -> Self {
        Self { trees: trees.into_iter().map(Arc::new).collect(), importances, oob }
    }

    pub fn n_features(&self) -> usize { self.importances.len() }

    pub fn combined(&self, other: &Self) -> Result<Self, ForestError> {
        if self.n_features() != other.n_features() || self.oob.as_ref().map(|o| &o.indices) != other.oob.as_ref().map(|o| &o.indices) {
            return Err(ForestError::new("forests have incompatible feature or OOB dimensions"));
        }
        let (n, m) = (self.trees.len(), other.trees.len());
        let importances = self.importances.iter().zip(&other.importances).map(|(a, b)| (a * n as f32 + b * m as f32) / (n + m) as f32).collect();
        let trees = self.trees.iter().chain(&other.trees).cloned().collect();
        let oob = self.oob.as_ref().zip(other.oob.as_ref()).map(|(left, right)| left.combined(right));
        Ok(Self { trees, importances, oob })
    }
}

/// Fit one ensemble per configuration to encoded training data `x`. `grow` returns a tree and the gain of each feature.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fit_trees<T: TrainingTree, S: Sync>(
    x: &EncodedData, n_targets: usize, layout: OutputLayout, configs: &[Config], oob_sample: Option<usize>, tracking: Option<&[usize]>,
    setup: impl Fn(&Config) -> S + Sync, grow: impl Fn(&EncodedData, &mut [u32], &Config, &S, &mut StdRng) -> (T, Vec<f32>) + Sync
) -> Result<Vec<FittedTrees<T::Native>>, ForestError> {
    validate_fits(configs, layout.task, oob_sample, tracking, x.n_rows())?;
    if x.n_rows() != n_targets { return Err(ForestError::new(format!("X has {} rows but y has {n_targets} values", x.n_rows()))); }
    Ok(configs.par_iter().map(|config| {
        let max_rows = config.bootstrap_max.map(|max| max.saturating_mul(layout.sample_scale.max(1)));
        let config = &Config { bootstrap_max: max_rows, ..config.clone() };
        let state = setup(config);
        let mut rng = StdRng::seed_from_u64(config.seed.unwrap_or_else(rand::random));
        let seeds: Vec<u64> = (0..config.n_trees).map(|_| rng.random()).collect();
        let grown: Vec<_> = seeds.into_par_iter().map(|seed| {
            let mut rng = StdRng::seed_from_u64(seed);
            let mut rows = sample_rows(x.n_rows(), config, &mut rng);
            let mut in_bag = vec![false; if config.oob { x.n_rows() } else { 0 }];
            if config.oob { for &row in &rows { in_bag[row as usize] = true; } }
            (grow(x, &mut rows, config, &state, &mut rng), in_bag)
        }).collect();
        let oob = tracking.map(<[usize]>::to_vec).or_else(|| oob_rows(x.n_rows(), config, oob_sample)).map(|indices| {
            let outputs = layout.leaf_outputs;
            let block = row_block_size(indices.len());
            let (mut values, mut counts) = (vec![0.0; indices.len() * outputs], vec![0; indices.len()]);
            indices.par_chunks(block).zip(values.par_chunks_mut(block * outputs)).zip(counts.par_chunks_mut(block)).for_each(|((rows, values), counts)| {
                for ((tree, _), in_bag) in &grown {
                    for ((&row, output), count) in rows.iter().zip(values.chunks_exact_mut(outputs)).zip(counts.iter_mut()) {
                        if in_bag[row] { continue; }
                        tree.add_prediction(x, row, output);
                        *count += 1;
                    }
                }
                for (output, &count) in values.chunks_exact_mut(outputs).zip(&*counts) {
                    for value in output { *value = if count == 0 { f32::NAN } else { *value / count as f32 }; }
                }
            });
            Oob { values, counts, indices }
        });
        let mut importances = vec![0.0; x.features.len()];
        for ((_, gains), _) in &grown { for (total, gain) in importances.iter_mut().zip(gains) { *total += gain; } }
        let total = importances.iter().sum::<f32>();
        if total > 0.0 { for value in &mut importances { *value /= total; } }
        FittedTrees::new(grown.into_iter().map(|((tree, _), _)| tree.into_native(x)), importances, oob)
    }).collect())
}
