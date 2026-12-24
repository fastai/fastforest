use ndarray::ArrayView1;

use crate::Config;
use crate::split::{RankedRow, Tally};

/// The rows on one side of a cut, with the sum over classes of `mass * ln(mass)` on both sides of it.
#[derive(Default)]
pub(crate) struct ClassSide { classes: Vec<u32>, count: usize, mass: f64, score: f64 }

/// Scores cuts by weighted entropy.
pub(crate) struct ClassTally<'a> {
    y: ArrayView1<'a, u32>, totals: Vec<u32>, total_mass: f64, total_score: f64, bins: Vec<u32>, weights: Vec<f64>, stride: usize,
    /// `mass * ln(mass)` for each class and row count, `stride` counts per class.
    score_table: Vec<f64>,
}

fn mass_score(mass: f64) -> f64 { if mass == 0.0 { 0.0 } else { mass * mass.ln() } }

impl<'a> ClassTally<'a> {
    /// Weight classes by their frequency in `rows`, the rows sampled for a tree.
    pub(crate) fn new(y: ArrayView1<'a, u32>, rows: &[u32], n_classes: usize, config: &Config) -> Self {
        let mut classes = vec![0_u32; n_classes];
        for &row in rows { classes[y[row as usize] as usize] += 1; }
        let rates: Vec<_> = classes.iter().map(|&count| count as f64 / rows.len() as f64).collect();
        let mut weights: Vec<_> = rates.iter().map(|&rate| if rate == 0.0 { 0.0 } else { rate.powf(-(config.class_weight_power as f64)) }).collect();
        let normalizer = rates.iter().zip(&weights).map(|(rate, weight)| rate * weight).sum::<f64>();
        for weight in &mut weights { *weight /= normalizer; }
        let stride = config.max_node_samples + 1;
        let score_table = weights.iter().flat_map(|weight| (0..stride).map(move |count| mass_score(count as f64 * weight))).collect();
        Self { y, totals: Vec::new(), total_mass: 0.0, total_score: 0.0, bins: Vec::new(), weights, stride, score_table }
    }

    fn entropy(&self, left_mass: f64, score: f64) -> f32 {
        ((score - mass_score(left_mass) - mass_score(self.total_mass - left_mass)) / self.total_mass) as f32
    }

    fn counts(&self, bin: usize) -> &[u32] { &self.bins[bin * self.weights.len()..(bin + 1) * self.weights.len()] }

    fn add(&self, side: &mut ClassSide, class: usize, added: u32) {
        let (left, total) = (side.classes[class], self.totals[class]);
        let at = |count: u32| self.score_table[class * self.stride + count as usize];
        side.score += at(left + added) - at(left) + at(total - left - added) - at(total - left);
        side.classes[class] += added;
        side.count += added as usize;
        side.mass += added as f64 * self.weights[class];
    }
}

impl Tally for ClassTally<'_> {
    type Side = ClassSide;

    fn bin_width(&self) -> usize { self.weights.len() }

    fn pure(&self, rows: &[u32]) -> bool { rows[1..].iter().all(|&row| self.y[row as usize] == self.y[rows[0] as usize]) }

    fn begin(&mut self, rows: &[u32]) -> f32 {
        self.totals.clear();
        self.totals.resize(self.weights.len(), 0);
        for &row in rows { self.totals[self.y[row as usize] as usize] += 1; }
        self.total_score = self.totals.iter().enumerate().map(|(class, &count)| self.score_table[class * self.stride + count as usize]).sum();
        self.total_mass = self.totals.iter().zip(&self.weights).map(|(&count, weight)| count as f64 * weight).sum();
        self.entropy(0.0, self.total_score)
    }

    fn clear_bins(&mut self, bins: usize) {
        self.bins.clear();
        self.bins.resize(bins * self.weights.len(), 0);
    }

    fn bin_row(&mut self, bin: usize, row: usize) { self.bins[bin * self.weights.len() + self.y[row] as usize] += 1; }

    fn bin_count(&self, bin: usize) -> usize { self.counts(bin).iter().map(|&count| count as usize).sum() }

    fn empty(&self) -> ClassSide { ClassSide { classes: vec![0; self.weights.len()], ..ClassSide::default() } }

    fn clear(&self, side: &mut ClassSide) {
        side.classes.fill(0);
        (side.count, side.mass, side.score) = (0, 0.0, self.total_score);
    }

    fn add_row(&self, side: &mut ClassSide, row: usize) { self.add(side, self.y[row] as usize, 1); }

    /// Adding by class, not by row, gives the same last bit as `add_bin`.
    fn fill(&self, side: &mut ClassSide, rows: &[RankedRow]) {
        if let [row] = rows { return self.add_row(side, row.row); }
        for row in rows { side.classes[self.y[row.row] as usize] += 1; }
        for class in 0..self.weights.len() { let count = std::mem::take(&mut side.classes[class]); if count > 0 { self.add(side, class, count); } }
    }

    fn add_bin(&self, side: &mut ClassSide, bin: usize) {
        for (class, &count) in self.counts(bin).iter().enumerate() { if count > 0 { self.add(side, class, count); } }
    }

    fn count(&self, side: &ClassSide) -> usize { side.count }

    fn score(&self, left: &ClassSide) -> f32 { self.entropy(left.mass, left.score) }
}
