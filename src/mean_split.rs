use ndarray::ArrayView1;
use rand::rngs::StdRng;

use crate::split::Tally;

#[derive(Clone, Copy, Default)]
pub(crate) struct Sums { target: f32, square: f32, count: usize }

impl Sums {
    fn add(&mut self, target: f32, square: f32, count: usize) {
        self.target += target;
        self.square += square;
        self.count += count;
    }
}

/// Scores cuts by the standard deviation left in each child.
pub(crate) struct MeanTally<'a> { y: ArrayView1<'a, f32>, prior_rows: f32, total: Sums, mean: f32, bins: Vec<Sums> }

impl<'a> MeanTally<'a> {
    pub(crate) fn new(y: ArrayView1<'a, f32>, prior_rows: f32) -> Self { Self { y, prior_rows, total: Sums::default(), mean: 0.0, bins: Vec::new() } }

    /// The mean target of the rows that the last cut was judged on.
    pub(crate) fn mean(&self) -> f32 { self.mean }

    /// Shrinks the side's mean towards its parent's, so that a small child needs a clear difference.
    #[inline(always)]
    fn loss(&self, target: f32, square: f32, count: usize) -> f32 {
        let n = count as f32;
        let mean = target / n;
        let spread = square - if self.prior_rows == 0.0 { target * target / n } else { target * mean };
        let variance = if count == 1 { 0.0 } else { (spread / (n - 1.0)).max(0.0) };
        let shrink = self.prior_rows / (n + self.prior_rows);
        let residual = mean - self.mean;
        -(variance + shrink * shrink * residual * residual).sqrt() * n / self.total.count as f32
    }
}

impl Tally for MeanTally<'_> {
    type Side = Sums;

    fn bin_width(&self) -> usize { 1 }

    fn pure(&self, rows: &[u32]) -> bool {
        let first = self.y[rows[0] as usize];
        rows[1..].iter().all(|&row| (self.y[row as usize] - first).abs() <= 1.0e-8 + 1.0e-5 * first.abs())
    }

    fn begin(&mut self, rows: &[u32], _rng: &mut StdRng) -> f32 {
        let mut total = Sums::default();
        for (pos, &row) in rows.iter().enumerate() { self.add_row(&mut total, row as usize, pos); }
        self.total = total;
        self.mean = total.target / total.count as f32;
        self.loss(total.target, total.square, total.count)
    }

    fn clear_bins(&mut self, bins: usize) {
        self.bins.clear();
        self.bins.resize(bins, Sums::default());
    }

    fn bin_row(&mut self, bin: usize, row: usize, _pos: usize) {
        let target = self.y[row];
        self.bins[bin].add(target, target * target, 1);
    }

    fn bin_count(&self, bin: usize) -> usize { self.bins[bin].count }

    fn empty(&self) -> Sums { Sums::default() }

    fn clear(&self, side: &mut Sums) { *side = Sums::default(); }

    fn add_row(&self, side: &mut Sums, row: usize, _pos: usize) {
        let target = self.y[row];
        side.add(target, target * target, 1);
    }

    fn add_bin(&self, side: &mut Sums, bin: usize) {
        let Sums { target, square, count } = self.bins[bin];
        side.add(target, square, count);
    }

    fn count(&self, side: &Sums) -> usize { side.count }

    #[inline(always)]
    fn score(&self, left: &Sums) -> f32 {
        self.loss(left.target, left.square, left.count)
            + self.loss(self.total.target - left.target, self.total.square - left.square, self.total.count - left.count)
    }
}
