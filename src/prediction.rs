use ndarray::ArrayView2;
use rayon::prelude::*;

const PREDICTION_CACHE_BYTES: usize = 1 << 19;

pub(crate) trait PredictionTree: Sync {
    fn prediction_bytes(&self) -> usize;
    fn add_prediction_by(&self, value: impl Fn(usize) -> f32, output: &mut [f32]);
}

pub(crate) fn trees_per_batch<T: PredictionTree>(trees: &[T]) -> usize {
    let bytes: usize = trees.iter().map(PredictionTree::prediction_bytes).sum();
    let mean_bytes = bytes.div_ceil(trees.len()).max(1);
    (PREDICTION_CACHE_BYTES / mean_bytes).clamp(1, trees.len())
}

pub(crate) fn row_block_size(n_rows: usize) -> usize { n_rows.div_ceil(rayon::current_num_threads().saturating_mul(4).max(1)).clamp(1, 4_096) }

/// Sum the trees' outputs for each row of `data`, a few trees at a time so that they stay in cache.
#[inline]
pub(crate) fn add_block<T: PredictionTree>(trees: &[T], n_features: usize, outputs: usize, data: &[f32], result: &mut [f32], trees_per_batch: usize) {
    result.fill(0.0);
    for trees in trees.chunks(trees_per_batch) {
        for (row, output) in result.chunks_exact_mut(outputs).enumerate() {
            let values = &data[row * n_features..];
            for tree in trees { tree.add_prediction_by(|col| values[col], output); }
        }
    }
}

pub(crate) fn predict_outputs<T: PredictionTree>(trees: &[T], n_features: usize, outputs: usize, x: ArrayView2<'_, f32>) -> Vec<f32> {
    let mut result = vec![0.0; x.nrows() * outputs];
    if x.nrows() == 0 { return result; }
    let x = x.as_standard_layout();
    let data = x.as_slice().unwrap();
    let block_rows = row_block_size(x.nrows());
    let trees_per_batch = trees_per_batch(trees);
    result.par_chunks_mut(block_rows * outputs).enumerate().for_each(|(block, output)| {
        add_block(trees, n_features, outputs, &data[block * block_rows * n_features..], output, trees_per_batch);
        for value in output { *value /= trees.len() as f32; }
    });
    result
}
