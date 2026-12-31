use ndarray::ArrayView1;
use rand::rngs::StdRng;

use crate::split::Tally;

#[derive(Clone, Copy, Default)]
pub(crate) struct Sums { pub(crate) target: f32, pub(crate) square: f32, pub(crate) count: usize }

impl Sums {
    fn add(&mut self, target: f32, square: f32, count: usize) {
        self.target += target;
        self.square += square;
        self.count += count;
    }

    fn sub(self, other: Self) -> Self { Self { target: self.target - other.target, square: self.square - other.square, count: self.count - other.count } }
}

/// Shrinks a side's mean towards its parent's, so that a small child needs a clear difference.
#[inline(always)]
pub(crate) fn std_loss(side: Sums, total_count: usize, parent_mean: f32, prior_rows: f32) -> f32 {
    let n = side.count as f32;
    let mean = side.target / n;
    let spread = side.square - if prior_rows == 0.0 { side.target * side.target / n } else { side.target * mean };
    let variance = if side.count == 1 { 0.0 } else { (spread / (n - 1.0)).max(0.0) };
    let shrink = prior_rows / (n + prior_rows);
    let residual = mean - parent_mean;
    -(variance + shrink * shrink * residual * residual).sqrt() * n / total_count as f32
}

/// Scores cuts by the standard deviation left in each child.
pub(crate) struct MeanTally<'a> { y: ArrayView1<'a, f32>, prior_rows: f32, total: Sums, mean: f32, bins: Vec<Sums> }

impl<'a> MeanTally<'a> {
    pub(crate) fn new(y: ArrayView1<'a, f32>, prior_rows: f32) -> Self { Self { y, prior_rows, total: Sums::default(), mean: 0.0, bins: Vec::new() } }

    /// The mean target of the rows that the last cut was judged on.
    pub(crate) fn mean(&self) -> f32 { self.mean }

    #[inline(always)]
    fn loss(&self, side: Sums) -> f32 { std_loss(side, self.total.count, self.mean, self.prior_rows) }
}

impl Tally for MeanTally<'_> {
    type Side = Sums;

    fn bin_width(&self) -> usize { 1 }

    fn begin(&mut self, rows: &[u32], _full_node: bool, _rng: &mut StdRng) -> f32 {
        let (first, mut total, mut pure) = (self.y[rows[0] as usize], Sums::default(), true);
        let tol = 1.0e-8 + 1.0e-5 * first.abs();
        for &row in rows {
            let target = self.y[row as usize];
            pure &= (target - first).abs() <= tol;
            total.add(target, target * target, 1);
        }
        if pure { return 0.0; }
        self.total = total;
        self.mean = total.target / total.count as f32;
        self.loss(total)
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
    fn score(&self, left: &Sums) -> f32 { self.loss(*left) + self.loss(self.total.sub(*left)) }
}
