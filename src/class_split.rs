use ndarray::ArrayView1;
use rand::RngExt;
use rand::rngs::StdRng;

use crate::split::{RankedRow, Tally};
use crate::{Config, MultiLabelSplit};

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

    fn begin(&mut self, rows: &[u32], _rng: &mut StdRng) -> f32 {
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

    fn bin_row(&mut self, bin: usize, row: usize, _pos: usize) { self.bins[bin * self.weights.len() + self.y[row] as usize] += 1; }

    fn bin_count(&self, bin: usize) -> usize { self.counts(bin).iter().map(|&count| count as usize).sum() }

    fn empty(&self) -> ClassSide { ClassSide { classes: vec![0; self.weights.len()], ..ClassSide::default() } }

    fn clear(&self, side: &mut ClassSide) {
        side.classes.fill(0);
        (side.count, side.mass, side.score) = (0, 0.0, self.total_score);
    }

    fn add_row(&self, side: &mut ClassSide, row: usize, _pos: usize) { self.add(side, self.y[row] as usize, 1); }

    /// Adding by class, not by row, gives the same last bit as `add_bin`.
    fn fill(&self, side: &mut ClassSide, rows: &[RankedRow]) {
        if let [row] = rows { return self.add_row(side, row.row as usize, row.pos as usize); }
        for row in rows { side.classes[self.y[row.row as usize] as usize] += 1; }
        for class in 0..self.weights.len() { let count = std::mem::take(&mut side.classes[class]); if count > 0 { self.add(side, class, count); } }
    }

    fn add_bin(&self, side: &mut ClassSide, bin: usize) {
        for (class, &count) in self.counts(bin).iter().enumerate() { if count > 0 { self.add(side, class, count); } }
    }

    fn count(&self, side: &ClassSide) -> usize { side.count }

    fn score(&self, left: &ClassSide) -> f32 { self.entropy(left.mass, left.score) }
}

fn tree_label_weights(y: &[u8], m: usize, rows: &[u32], label_weights: Option<&[f32]>) -> (Vec<f64>, Vec<usize>) {
    let mut positives = vec![0usize; m];
    for &row in rows {
        let row_y = &y[row as usize * m..(row as usize + 1) * m];
        for (count, &value) in positives.iter_mut().zip(row_y) { *count += value as usize; }
    }
    let weights: Vec<f64> = positives.into_iter().enumerate().map(|(label, count)| {
        let base = label_weights.map_or(1.0, |weights| weights[label] as f64);
        if base == 0.0 || count == 0 || count == rows.len() { 0.0 } else { base }
    }).collect();
    let active_tree: Vec<_> = weights.iter().enumerate().filter_map(|(label, &w)| (w > 0.0).then_some(label)).collect();
    (weights, active_tree)
}

fn multilabel_pure(y: &[u8], m: usize, active_tree: &[usize], rows: &[u32]) -> bool {
    let first = &y[rows[0] as usize * m..(rows[0] as usize + 1) * m];
    if active_tree.len() == m { return rows[1..].iter().all(|&row| &y[row as usize * m..(row as usize + 1) * m] == first); }
    rows[1..].iter().all(|&row| {
        let current = &y[row as usize * m..];
        active_tree.iter().all(|&label| current[label] == first[label])
    })
}

fn collect_active(y: &[u8], m: usize, active_tree: &[usize], rows: &[u32], totals: &mut [u32], active: &mut Vec<usize>) {
    let n = rows.len() as u32;
    active.clear();
    if active_tree.len() == m {
        totals.fill(0);
        for &row in rows {
            let row_y = &y[row as usize * m..(row as usize + 1) * m];
            for (total, &value) in totals.iter_mut().zip(row_y) { *total += value as u32; }
        }
        for (label, &count) in totals.iter().enumerate() { if count > 0 && count < n { active.push(label); } }
    } else {
        for &label in active_tree { totals[label] = 0; }
        for &row in rows { let row_y = &y[row as usize * m..]; for &label in active_tree { totals[label] += row_y[label] as u32; } }
        for &label in active_tree { let count = totals[label]; if count > 0 && count < n { active.push(label); } }
    }
}

#[derive(Clone, Copy)]
enum LabelSampling { Uniform, Importance, Unweighted, Double }

#[derive(Default)]
pub(crate) struct MultiLabelSide { packed: u128, positives: Vec<u32>, count: usize }

/// Scores multi-label cuts by binary entropy over active labels (subsampled to `cap` per node), using one `n * ln(n)` lookup table.
/// Nodes with at most 8 active labels and under 65,536 rows pack 8×16-bit counts into one `u128` for single-addition bin and side updates.
pub(crate) struct MultiLabelTally<'a> {
    y: &'a [u8], m: usize, cap: usize, sampling: LabelSampling, weights: Vec<f64>, active_tree: Vec<usize>, n_log_n: Vec<f64>, n_rows: usize, packed: bool,
    totals_all: Vec<u32>, active: Vec<usize>, active_totals: Vec<u32>, active_weights: Vec<f64>, inv_norm: f64, packed_rows: Vec<u128>, gathered: Vec<u8>,
    bin_counts: Vec<u32>, packed_bins: Vec<u128>, bins: Vec<u32>, keyed: Vec<(f64, usize, f64)>, probs: Vec<f64>, fixed: Vec<bool>, chosen: Vec<(usize, f64)>
}

impl<'a> MultiLabelTally<'a> {
    pub(crate) fn for_split(y: &'a [u8], m: usize, rows: &[u32], label_weights: Option<&[f32]>, config: &Config) -> Option<Self> {
        let sampling = match config.multilabel_split {
            MultiLabelSplit::EntropyUniform => LabelSampling::Uniform, MultiLabelSplit::EntropyImportance => LabelSampling::Importance,
            MultiLabelSplit::EntropyUnweighted => LabelSampling::Unweighted, MultiLabelSplit::EntropyDouble => LabelSampling::Double, _ => return None
        };
        let (weights, active_tree) = tree_label_weights(y, m, rows, label_weights);
        let n_log_n = (0..=config.max_node_samples).map(|count| mass_score(count as f64)).collect();
        let cap = config.max_labels.map_or(m, |limit| m.min(limit));
        Some(Self { y, m, cap, sampling, weights, active_tree, n_log_n, n_rows: 0, packed: false, totals_all: vec![0; m], active: Vec::with_capacity(m),
            active_totals: Vec::with_capacity(cap), active_weights: Vec::with_capacity(cap), inv_norm: 0.0,
            packed_rows: Vec::with_capacity(config.max_node_samples), gathered: Vec::new(), bin_counts: Vec::new(), packed_bins: Vec::new(), bins: Vec::new(),
            keyed: Vec::with_capacity(m), probs: Vec::with_capacity(m), fixed: Vec::with_capacity(m), chosen: Vec::with_capacity(cap) })
    }

    /// Sample `cap` labels without replacement and fill `active_weights` with their per-label scoring weights.
    fn subsample(&mut self, rng: &mut StdRng) {
        let k = self.cap;
        match self.sampling {
            LabelSampling::Uniform => {
                for i in 0..k {
                    let pick = rng.random_range(i..self.active.len());
                    self.active.swap(i, pick);
                }
                self.active.truncate(k);
                self.active.sort_unstable();
                self.active_weights.extend(self.active.iter().map(|&label| self.weights[label]));
            }
            LabelSampling::Importance => {
                let n_f = self.n_rows as f64;
                self.probs.clear();
                self.probs.extend(self.active.iter().map(|&label| {
                    let p = self.totals_all[label] as f64;
                    self.weights[label] * p * (n_f - p)
                }));
                self.fixed.clear();
                self.fixed.resize(self.active.len(), false);
                let mut remaining = k;
                loop {
                    let sum: f64 = self.probs.iter().zip(&self.fixed).filter_map(|(&imp, &is_fixed)| (!is_fixed).then_some(imp)).sum();
                    if sum <= 0.0 || remaining == 0 { break; }
                    let scale = remaining as f64 / sum;
                    let mut capped = false;
                    for (imp, is_fixed) in self.probs.iter().zip(&mut self.fixed) {
                        if !*is_fixed && *imp * scale >= 1.0 {
                            *is_fixed = true;
                            remaining -= 1;
                            capped = true;
                        }
                    }
                    if !capped {
                        for (imp, &is_fixed) in self.probs.iter_mut().zip(&self.fixed) {
                            *imp = if is_fixed { 1.0 } else { (*imp * scale).clamp(f64::MIN_POSITIVE, 1.0) };
                        }
                        break;
                    }
                }
                self.keyed.clear();
                self.chosen.clear();
                for ((&label, &pi), &is_fixed) in self.active.iter().zip(&self.probs).zip(&self.fixed) {
                    if is_fixed { self.chosen.push((label, self.weights[label])); } else {
                        let u: f64 = rng.random_range(f64::MIN_POSITIVE..1.0);
                        self.keyed.push((u.ln() / pi, label, self.weights[label] / pi));
                    }
                }
                if remaining > 0 {
                    self.keyed.select_nth_unstable_by(remaining - 1, |a, b| b.0.total_cmp(&a.0));
                    self.chosen.extend(self.keyed[..remaining].iter().map(|&(_, label, w)| (label, w)));
                }
                self.chosen.sort_unstable_by_key(|&(label, _)| label);
                self.active.clear();
                for &(label, w) in &self.chosen {
                    self.active.push(label);
                    self.active_weights.push(w);
                }
            }
            LabelSampling::Unweighted | LabelSampling::Double => {
                let n_f = self.n_rows as f64;
                self.keyed.clear();
                for &label in &self.active {
                    let p = self.totals_all[label] as f64;
                    let w = self.weights[label] * p * (n_f - p);
                    let u: f64 = rng.random_range(f64::MIN_POSITIVE..1.0);
                    self.keyed.push((u.ln() / w, label, 0.0));
                }
                self.keyed.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0));
                self.active.clear();
                self.active.extend(self.keyed[..k].iter().map(|&(_, label, _)| label));
                self.active.sort_unstable();
                let unweighted = matches!(self.sampling, LabelSampling::Unweighted);
                self.active_weights.extend(self.active.iter().map(|&label| if unweighted { 1.0 } else { self.weights[label] }));
            }
        }
    }
}

impl Tally for MultiLabelTally<'_> {
    type Side = MultiLabelSide;

    fn bin_width(&self) -> usize { self.active.len() + 1 }

    fn pure(&self, rows: &[u32]) -> bool { multilabel_pure(self.y, self.m, &self.active_tree, rows) }

    fn begin(&mut self, rows: &[u32], rng: &mut StdRng) -> f32 {
        self.n_rows = rows.len();
        collect_active(self.y, self.m, &self.active_tree, rows, &mut self.totals_all, &mut self.active);
        self.active_weights.clear();
        if self.active.len() > self.cap { self.subsample(rng); }
        else { self.active_weights.extend(self.active.iter().map(|&label| self.weights[label])); }
        self.active_totals.clear();
        self.active_totals.extend(self.active.iter().map(|&label| self.totals_all[label]));
        if self.active.is_empty() {
            self.packed = true;
            self.inv_norm = 0.0;
            return 0.0;
        }
        self.packed = self.active.len() <= 8 && self.n_rows < 65_536;
        if self.packed {
            self.packed_rows.clear();
            for &row in rows {
                let row_y = &self.y[row as usize * self.m..];
                let mut word = 0u128;
                for (slot, &label) in self.active.iter().enumerate() { word |= (row_y[label] as u128) << (slot * 16); }
                self.packed_rows.push(word);
            }
        } else {
            self.gathered.clear();
            self.gathered.reserve(rows.len() * self.active.len());
            for &row in rows { let row_y = &self.y[row as usize * self.m..]; for &label in &self.active { self.gathered.push(row_y[label]); } }
        }
        let weight_sum: f64 = self.active_weights.iter().sum();
        self.inv_norm = 1.0 / (weight_sum * self.n_rows as f64);
        let tbl = self.n_log_n.as_slice();
        let parent = tbl[self.n_rows];
        let sum: f64 =
            self.active_totals.iter().zip(&self.active_weights).map(|(&pos, &w)| w * (tbl[pos as usize] + tbl[self.n_rows - pos as usize] - parent)).sum();
        (sum * self.inv_norm) as f32
    }

    fn clear_bins(&mut self, bins: usize) {
        self.bin_counts.clear();
        self.bin_counts.resize(bins, 0);
        if self.packed {
            self.packed_bins.clear();
            self.packed_bins.resize(bins, 0);
        } else {
            self.bins.clear();
            self.bins.resize(bins * self.active.len(), 0);
        }
    }

    #[inline(always)]
    fn bin_row(&mut self, bin: usize, _row: usize, pos: usize) {
        self.bin_counts[bin] += 1;
        if self.packed { self.packed_bins[bin] += self.packed_rows[pos]; } else {
            let k = self.active.len();
            let dst = &mut self.bins[bin * k..(bin + 1) * k];
            let src = &self.gathered[pos * k..(pos + 1) * k];
            for (count, &value) in dst.iter_mut().zip(src) { *count += value as u32; }
        }
    }

    #[inline(always)]
    fn bin_count(&self, bin: usize) -> usize { self.bin_counts[bin] as usize }

    fn empty(&self) -> MultiLabelSide {
        let positives = if self.cap > 8 || self.n_log_n.len() > 65_536 { vec![0; self.cap] } else { Vec::new() };
        MultiLabelSide { packed: 0, positives, count: 0 }
    }

    #[inline(always)]
    fn clear(&self, side: &mut MultiLabelSide) { side.count = 0; if self.packed { side.packed = 0; } else { side.positives[..self.active.len()].fill(0); } }

    #[inline(always)]
    fn add_row(&self, side: &mut MultiLabelSide, _row: usize, pos: usize) {
        side.count += 1;
        if self.packed { side.packed += self.packed_rows[pos]; } else {
            let k = self.active.len();
            let src = &self.gathered[pos * k..(pos + 1) * k];
            for (count, &value) in side.positives[..k].iter_mut().zip(src) { *count += value as u32; }
        }
    }

    #[inline(always)]
    fn fill(&self, side: &mut MultiLabelSide, rows: &[RankedRow]) {
        if self.packed {
            let mut packed = side.packed;
            for row in rows { packed += self.packed_rows[row.pos as usize]; }
            side.packed = packed;
            side.count += rows.len();
        } else { for row in rows { self.add_row(side, row.row as usize, row.pos as usize); } }
    }

    #[inline(always)]
    fn add_bin(&self, side: &mut MultiLabelSide, bin: usize) {
        side.count += self.bin_counts[bin] as usize;
        if self.packed { side.packed += self.packed_bins[bin]; } else {
            let k = self.active.len();
            let src = &self.bins[bin * k..(bin + 1) * k];
            for (count, &added) in side.positives[..k].iter_mut().zip(src) { *count += added; }
        }
    }

    #[inline(always)]
    fn count(&self, side: &MultiLabelSide) -> usize { side.count }

    #[inline(always)]
    fn score(&self, left: &MultiLabelSide) -> f32 {
        let k = self.active.len();
        if k == 0 { return 0.0; }
        let right_count = self.n_rows - left.count;
        let tbl = self.n_log_n.as_slice();
        let base = tbl[left.count] + tbl[right_count];
        let term = |lp: usize, tot: u32, w: f64| {
            let (ln, rp) = (left.count - lp, tot as usize - lp);
            w * (tbl[lp] + tbl[ln] + tbl[rp] + tbl[right_count - rp] - base)
        };
        let sum: f64 = if self.packed {
            let mut bits = left.packed;
            self.active_totals.iter().zip(&self.active_weights).map(|(&tot, &w)| {
                let lp = (bits & 0xffff) as usize;
                bits >>= 16;
                term(lp, tot, w)
            }).sum()
        } else {
            left.positives[..k].iter().zip(&self.active_totals).zip(&self.active_weights).map(|((&lp, &tot), &w)| term(lp as usize, tot, w)).sum()
        };
        (sum * self.inv_norm) as f32
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ProjBasis { Rademacher, Gaussian }

#[derive(Clone, Copy, PartialEq, Eq)]
enum ProjScope { Node, Tree }

#[derive(Clone, Copy, PartialEq, Eq)]
enum ProjScore { Gini, Std }

/// Fill row-major `rows_a x dim` matrix `proj` with scaled Rademacher (`±1/sqrt(dim)`) or 2-pass MGS orthonormal Gaussian columns.
fn fill_projection(proj: &mut [f32], rows_a: usize, dim: usize, basis: ProjBasis, rng: &mut StdRng) {
    match basis {
        ProjBasis::Rademacher => {
            let scale = (1.0 / dim as f64).sqrt() as f32;
            let (mut bits, mut left) = (0u64, 0u32);
            for value in proj.iter_mut() {
                if left == 0 { (bits, left) = (rng.random(), 64); }
                *value = if bits & 1 == 0 { scale } else { -scale };
                bits >>= 1;
                left -= 1;
            }
        }
        ProjBasis::Gaussian => {
            let mut idx = 0;
            while idx < proj.len() {
                let u1: f64 = rng.random_range(f64::MIN_POSITIVE..1.0);
                let theta: f64 = rng.random_range(0.0..std::f64::consts::TAU);
                let r = (-2.0 * u1.ln()).sqrt();
                proj[idx] = (r * theta.cos()) as f32;
                if idx + 1 < proj.len() { proj[idx + 1] = (r * theta.sin()) as f32; }
                idx += 2;
            }
            for d in 0..dim {
                for _ in 0..2 {
                    for prev in 0..d {
                        let dot: f64 = (0..rows_a).map(|i| proj[i * dim + d] as f64 * proj[i * dim + prev] as f64).sum();
                        for i in 0..rows_a { proj[i * dim + d] -= (dot * proj[i * dim + prev] as f64) as f32; }
                    }
                }
                let norm = (0..rows_a).map(|i| (proj[i * dim + d] as f64).powi(2)).sum::<f64>().sqrt();
                if norm > 1e-12 { let inv = (1.0 / norm) as f32; for i in 0..rows_a { proj[i * dim + d] *= inv; } }
            }
            let scale = (rows_a as f64 / dim as f64).sqrt() as f32;
            for value in proj.iter_mut() { *value *= scale; }
        }
    }
}

fn fill_scaled_projection(proj: &mut Vec<f32>, labels: &[usize], label_scales: &[f32], dim: usize, basis: ProjBasis, rng: &mut StdRng) {
    proj.resize(labels.len() * dim, 0.0);
    fill_projection(proj, labels.len(), dim, basis, rng);
    for (slot, &label) in labels.iter().enumerate() { let s = label_scales[label]; for value in &mut proj[slot * dim..(slot + 1) * dim] { *value *= s; } }
}

#[derive(Default)]
pub(crate) struct ProjSide { count: usize, sums: Vec<f32>, squares: Vec<f32> }

/// Scores multi-label cuts via random output projections (Rademacher or orthonormal Gaussian, per-node or per-tree, Gini or 3-row-prior std).
pub(crate) struct ProjectionTally<'a> {
    y: &'a [u8], m: usize, cap: usize, dim: usize, basis: ProjBasis, scope: ProjScope, score: ProjScore, prior_rows: f32, active_tree: Vec<usize>,
    label_scales: Vec<f32>, proj: Vec<f32>, window: Vec<f32>, totals_all: Vec<u32>, active_node: Vec<usize>, n_rows: usize, total_sums: Vec<f32>,
    total_squares: Vec<f32>, parent_means: Vec<f32>, total_sq_sum: f64, bin_counts: Vec<u32>, bins: Vec<f32>
}

impl<'a> ProjectionTally<'a> {
    pub(crate) fn new(y: &'a [u8], m: usize, rows: &[u32], label_weights: Option<&[f32]>, config: &Config, rng: &mut StdRng) -> Self {
        let (basis, scope, score) = match config.multilabel_split {
            MultiLabelSplit::RademacherNodeGini => (ProjBasis::Rademacher, ProjScope::Node, ProjScore::Gini),
            MultiLabelSplit::RademacherNodeStd => (ProjBasis::Rademacher, ProjScope::Node, ProjScore::Std),
            MultiLabelSplit::RademacherTreeGini => (ProjBasis::Rademacher, ProjScope::Tree, ProjScore::Gini),
            MultiLabelSplit::RademacherTreeStd => (ProjBasis::Rademacher, ProjScope::Tree, ProjScore::Std),
            MultiLabelSplit::GaussianNodeGini => (ProjBasis::Gaussian, ProjScope::Node, ProjScore::Gini),
            MultiLabelSplit::GaussianNodeStd => (ProjBasis::Gaussian, ProjScope::Node, ProjScore::Std),
            MultiLabelSplit::GaussianTreeGini => (ProjBasis::Gaussian, ProjScope::Tree, ProjScore::Gini),
            MultiLabelSplit::GaussianTreeStd => (ProjBasis::Gaussian, ProjScope::Tree, ProjScore::Std), _ => unreachable!()
        };
        let (weights, active_tree) = tree_label_weights(y, m, rows, label_weights);
        let label_scales: Vec<f32> = weights.iter().map(|&w| w.sqrt() as f32).collect();
        let a = active_tree.len();
        let cap = config.max_labels.map_or(a, |limit| a.min(limit));
        let mut proj = Vec::new();
        if scope == ProjScope::Tree && a > cap && cap > 0 { fill_scaled_projection(&mut proj, &active_tree, &label_scales, cap, basis, rng); }
        Self { y, m, cap, dim: cap, basis, scope, score, prior_rows: config.split_prior_rows, active_tree, label_scales, proj,
            window: Vec::with_capacity(config.max_node_samples * cap), totals_all: vec![0; m], active_node: Vec::with_capacity(a), n_rows: 0,
            total_sums: Vec::with_capacity(cap), total_squares: Vec::with_capacity(cap), parent_means: Vec::with_capacity(cap), total_sq_sum: 0.0,
            bin_counts: Vec::new(), bins: Vec::new() }
    }

    fn bin_stride(&self) -> usize { if self.score == ProjScore::Std { 2 * self.dim } else { self.dim } }

    #[inline(always)]
    fn std_loss(&self, target: f32, square: f32, count: usize, parent_mean: f32) -> f32 {
        let n = count as f32;
        let mean = target / n;
        let spread = square - if self.prior_rows == 0.0 { target * target / n } else { target * mean };
        let variance = if count == 1 { 0.0 } else { (spread / (n - 1.0)).max(0.0) };
        let shrink = self.prior_rows / (n + self.prior_rows);
        let residual = mean - parent_mean;
        -(variance + shrink * shrink * residual * residual).sqrt() * n / self.n_rows as f32
    }

    fn project_rows(&mut self, rows: &[u32], labels: &[usize], exact: bool) {
        let dim = self.dim;
        self.window.clear();
        self.window.resize(rows.len() * dim, 0.0);
        for (pos, &row) in rows.iter().enumerate() {
            let out = &mut self.window[pos * dim..(pos + 1) * dim];
            let row_y = &self.y[row as usize * self.m..];
            if exact { for (slot, &label) in labels.iter().enumerate() { if row_y[label] != 0 { out[slot] = self.label_scales[label]; } } } else {
                for (slot, &label) in labels.iter().enumerate() {
                    if row_y[label] != 0 { let p = &self.proj[slot * dim..(slot + 1) * dim]; for d in 0..dim { out[d] += p[d]; } }
                }
            }
        }
    }
}

impl Tally for ProjectionTally<'_> {
    type Side = ProjSide;

    fn bin_width(&self) -> usize { self.bin_stride() + 1 }

    fn pure(&self, rows: &[u32]) -> bool { multilabel_pure(self.y, self.m, &self.active_tree, rows) }

    fn begin(&mut self, rows: &[u32], rng: &mut StdRng) -> f32 {
        self.n_rows = rows.len();
        if self.cap == 0 { self.dim = 0; return 0.0; }
        if self.scope == ProjScope::Tree {
            self.dim = self.cap;
            let exact = self.active_tree.len() <= self.cap;
            let labels = std::mem::take(&mut self.active_tree);
            self.project_rows(rows, &labels, exact);
            self.active_tree = labels;
        } else {
            collect_active(self.y, self.m, &self.active_tree, rows, &mut self.totals_all, &mut self.active_node);
            if self.active_node.is_empty() { self.dim = 0; return 0.0; }
            let exact = self.active_node.len() <= self.cap;
            self.dim = if exact { self.active_node.len() } else { self.cap };
            if !exact { fill_scaled_projection(&mut self.proj, &self.active_node, &self.label_scales, self.dim, self.basis, rng); }
            let labels = std::mem::take(&mut self.active_node);
            self.project_rows(rows, &labels, exact);
            self.active_node = labels;
        }
        let dim = self.dim;
        let first = &self.window[..dim];
        if self.window[dim..].chunks_exact(dim).all(|row| row == first) { self.dim = 0; return 0.0; }
        self.total_sums.clear();
        self.total_sums.resize(dim, 0.0);
        self.total_squares.clear();
        self.total_squares.resize(dim, 0.0);
        for row_z in self.window.chunks_exact(dim) {
            for d in 0..dim {
                let z = row_z[d];
                self.total_sums[d] += z;
                self.total_squares[d] += z * z;
            }
        }
        let n = self.n_rows as f32;
        self.parent_means.clear();
        self.parent_means.extend(self.total_sums.iter().map(|&s| s / n));
        match self.score {
            ProjScore::Gini => {
                self.total_sq_sum = self.total_squares.iter().map(|&v| v as f64).sum();
                let parent_sq: f64 = self.total_sums.iter().map(|&s| (s as f64) * (s as f64)).sum();
                ((parent_sq / self.n_rows as f64 - self.total_sq_sum) / self.n_rows as f64) as f32
            }
            ProjScore::Std => {
                let sum: f32 = (0..dim).map(|d| self.std_loss(self.total_sums[d], self.total_squares[d], self.n_rows, self.parent_means[d])).sum();
                sum / dim as f32
            }
        }
    }

    fn clear_bins(&mut self, bins: usize) {
        self.bin_counts.clear();
        self.bin_counts.resize(bins, 0);
        self.bins.clear();
        self.bins.resize(bins * self.bin_stride(), 0.0);
    }

    fn bin_row(&mut self, bin: usize, _row: usize, pos: usize) {
        let dim = self.dim;
        let stride = self.bin_stride();
        self.bin_counts[bin] += 1;
        let row_z = &self.window[pos * dim..(pos + 1) * dim];
        let dst = &mut self.bins[bin * stride..];
        if self.score == ProjScore::Std {
            for d in 0..dim {
                let z = row_z[d];
                dst[d] += z;
                dst[dim + d] += z * z;
            }
        } else { for d in 0..dim { dst[d] += row_z[d]; } }
    }

    fn bin_count(&self, bin: usize) -> usize { self.bin_counts[bin] as usize }

    fn empty(&self) -> ProjSide {
        let sq = if self.score == ProjScore::Std { vec![0.0; self.cap] } else { Vec::new() };
        ProjSide { count: 0, sums: vec![0.0; self.cap], squares: sq }
    }

    fn clear(&self, side: &mut ProjSide) {
        side.count = 0;
        side.sums[..self.dim].fill(0.0);
        if self.score == ProjScore::Std { side.squares[..self.dim].fill(0.0); }
    }

    fn add_row(&self, side: &mut ProjSide, _row: usize, pos: usize) {
        let dim = self.dim;
        side.count += 1;
        let row_z = &self.window[pos * dim..(pos + 1) * dim];
        if self.score == ProjScore::Std {
            for d in 0..dim {
                let z = row_z[d];
                side.sums[d] += z;
                side.squares[d] += z * z;
            }
        } else { for d in 0..dim { side.sums[d] += row_z[d]; } }
    }

    fn add_bin(&self, side: &mut ProjSide, bin: usize) {
        let dim = self.dim;
        let stride = self.bin_stride();
        side.count += self.bin_counts[bin] as usize;
        let src = &self.bins[bin * stride..];
        for d in 0..dim { side.sums[d] += src[d]; }
        if self.score == ProjScore::Std { for d in 0..dim { side.squares[d] += src[dim + d]; } }
    }

    fn count(&self, side: &ProjSide) -> usize { side.count }

    #[inline(always)]
    fn score(&self, left: &ProjSide) -> f32 {
        let dim = self.dim;
        if dim == 0 { return 0.0; }
        let left_n = left.count;
        let right_n = self.n_rows - left_n;
        match self.score {
            ProjScore::Gini => {
                let (ln, rn) = (left_n as f64, right_n as f64);
                let mut gain = 0.0f64;
                for d in 0..dim {
                    let ls = left.sums[d] as f64;
                    let rs = self.total_sums[d] as f64 - ls;
                    gain += ls * ls / ln + rs * rs / rn;
                }
                ((gain - self.total_sq_sum) / self.n_rows as f64) as f32
            }
            ProjScore::Std => {
                let mut sum = 0.0f32;
                for d in 0..dim {
                    let ls = left.sums[d];
                    let lq = left.squares[d];
                    let pm = self.parent_means[d];
                    sum += self.std_loss(ls, lq, left_n, pm) + self.std_loss(self.total_sums[d] - ls, self.total_squares[d] - lq, right_n, pm);
                }
                sum / dim as f32
            }
        }
    }
}
