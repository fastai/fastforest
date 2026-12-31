use arrow_array::RecordBatch;
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;

use crate::ensemble::FittedTrees;
use crate::{Encoder, ForestError};

const PREDICTION_CACHE_BYTES: usize = 1 << 19;
const PREDICTION_BLOCK_BYTES: usize = 64 << 20;
pub(crate) fn row_block_size(n_rows: usize) -> usize { n_rows.div_ceil(rayon::current_num_threads().saturating_mul(4).max(1)).clamp(1, 4_096) }

pub(crate) fn arrow_blocks<R>(
    encoder: &Encoder, batch: &RecordBatch, n_features: usize, outputs: usize, mut run: impl FnMut(ArrayView2<'_, f32>) -> Result<R, ForestError>,
    mut merge: impl FnMut(R, R) -> R) -> Result<R, ForestError> {
    encoder.validate_batch(batch)?;
    if encoder.n_features() != n_features { return Err(ForestError::new(format!("expected {n_features} features, got {}", encoder.n_features()))); }
    let (rows, block_rows) = (batch.num_rows(), (PREDICTION_BLOCK_BYTES / (4 * (n_features + outputs).max(1))).max(1_024).min(batch.num_rows()));
    let mut acc = run(encoder.transform_arrow(&batch.slice(0, block_rows))?.view())?;
    for start in (block_rows..rows).step_by(block_rows) {
        acc = merge(acc, run(encoder.transform_arrow(&batch.slice(start, block_rows.min(rows - start)))?.view())?);
    }
    Ok(acc)
}

pub(crate) fn append_matrix<T: Copy>(a: Array2<T>, b: Array2<T>) -> Array2<T> {
    let (rows, cols) = (a.nrows() + b.nrows(), a.ncols());
    let (mut data, _) = a.into_raw_vec_and_offset();
    data.extend_from_slice(b.as_slice().unwrap());
    Array2::from_shape_vec((rows, cols), data).unwrap()
}

pub(crate) trait PredictionTree: Sync {
    fn prediction_bytes(&self) -> usize;
    fn add_prediction_by(&self, value: impl Fn(usize) -> f32, output: &mut [f32]);
}

impl<T: PredictionTree + Send> FittedTrees<T> {
    pub fn trees_per_batch(&self) -> usize {
        let bytes: usize = self.trees.iter().map(|t| t.prediction_bytes()).sum();
        let mean_bytes = bytes.div_ceil(self.trees.len()).max(1);
        (PREDICTION_CACHE_BYTES / mean_bytes).clamp(1, self.trees.len())
    }

    /// Sum the trees' outputs for each row of `data`, a few trees at a time so that they stay in cache.
    #[inline]
    pub(crate) fn add_block(&self, outputs: usize, data: &[f32], result: &mut [f32], trees_per_batch: usize) {
        result.fill(0.0);
        for trees in self.trees.chunks(trees_per_batch) {
            for (row, output) in result.chunks_exact_mut(outputs).enumerate() {
                let values = &data[row * self.n_features()..];
                for tree in trees { tree.add_prediction_by(|col| values[col], output); }
            }
        }
    }

    pub(crate) fn predict_outputs(&self, outputs: usize, x: ArrayView2<'_, f32>) -> Vec<f32> {
        let mut result = vec![0.0; x.nrows() * outputs];
        if x.nrows() == 0 { return result; }
        let x = x.as_standard_layout();
        let data = x.as_slice().unwrap();
        let block_rows = row_block_size(x.nrows());
        let trees_per_batch = self.trees_per_batch();
        result.par_chunks_mut(block_rows * outputs).enumerate().for_each(|(block, output)| {
            self.add_block(outputs, &data[block * block_rows * self.n_features()..], output, trees_per_batch);
            for value in output { *value /= self.trees.len() as f32; }
        });
        result
    }
}
