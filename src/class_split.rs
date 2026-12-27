use ndarray::ArrayView1;
use rand::RngExt;
use rand::rngs::StdRng;

use crate::Config;
use crate::mean_split::{Sums, std_loss};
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

    fn begin(&mut self, rows: &[u32], _full_node: bool, _rng: &mut StdRng) -> f32 {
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

struct LabelTargets<'a> { y: &'a [u8], m: usize, active_tree: Vec<usize>, min_support: u32 }

impl<'a> LabelTargets<'a> {
    fn new(y: &'a [u8], m: usize, label_weights: Option<&[f32]>, config: &Config) -> (Self, Vec<f64>) {
        let weights: Vec<f64> = match label_weights { Some(weights) => weights.iter().map(|&w| w as f64).collect(), None => vec![1.0; m] };
        let active_tree: Vec<_> = weights.iter().enumerate().filter_map(|(label, &w)| (w > 0.0).then_some(label)).collect();
        let min_support = (config.min_node_size / 2).clamp(1, 3) as u32;
        (Self { y, m, active_tree, min_support }, weights)
    }

    fn row(&self, row: u32) -> &'a [u8] { &self.y[row as usize * self.m..(row as usize + 1) * self.m] }

    fn pure(&self, rows: &[u32]) -> bool {
        let first = self.row(rows[0]);
        if self.active_tree.len() == self.m { return rows[1..].iter().all(|&row| self.row(row) == first); }
        rows[1..].iter().all(|&row| {
            let current = self.row(row);
            self.active_tree.iter().all(|&label| current[label] == first[label])
        })
    }

    fn collect_active(&self, rows: &[u32], full_node: bool, totals: &mut [u32], active: &mut Vec<usize>) {
        let n = rows.len() as u32;
        let min_support = if full_node { self.min_support } else { 1 };
        active.clear();
        if self.active_tree.len() == self.m {
            totals.fill(0);
            for &row in rows { for (total, &value) in totals.iter_mut().zip(self.row(row)) { *total += value as u32; } }
            for (label, &count) in totals.iter().enumerate() { if count.min(n - count) >= min_support { active.push(label); } }
        } else {
            for &label in &self.active_tree { totals[label] = 0; }
            for &row in rows { let row_y = self.row(row); for &label in &self.active_tree { totals[label] += row_y[label] as u32; } }
            for &label in &self.active_tree { if totals[label].min(n - totals[label]) >= min_support { active.push(label); } }
        }
    }
}

#[derive(Default)]
pub(crate) struct MultiLabelSide { packed: u128, positives: Vec<u32>, count: usize }

/// Scores multi-label cuts by binary entropy over active labels (subsampled to `cap` per node), using one `n * ln(n)` lookup table.
/// Nodes with at most 8 active labels and under 65,536 rows pack 8×16-bit counts into one `u128` for single-addition bin and side updates.
pub(crate) struct MultiLabelTally<'a> {
    targets: LabelTargets<'a>, cap: usize, uniform: bool, weights: Vec<f64>, n_log_n: Vec<f64>, n_rows: usize, packed: bool, unit_weights: bool,
    weight_sum: f64, totals_all: Vec<u32>, active: Vec<usize>, active_totals: Vec<u32>, active_weights: Vec<f64>, inv_norm: f64, packed_rows: Vec<u128>,
    gathered: Vec<u8>, bin_counts: Vec<u32>, packed_bins: Vec<u128>, bins: Vec<u32>, keyed: Vec<(f64, usize)>
}

impl<'a> MultiLabelTally<'a> {
    pub(crate) fn new(y: &'a [u8], m: usize, label_weights: Option<&[f32]>, config: &Config, uniform: bool) -> Self {
        let (targets, weights) = LabelTargets::new(y, m, label_weights, config);
        let n_log_n = (0..=config.max_node_samples).map(|count| mass_score(count as f64)).collect();
        let cap = config.max_labels.map_or(m, |limit| m.min(limit));
        Self { targets, cap, uniform, weights, n_log_n, n_rows: 0, packed: false, unit_weights: false, weight_sum: 0.0, totals_all: vec![0; m],
            active: Vec::with_capacity(m), active_totals: Vec::with_capacity(cap), active_weights: Vec::with_capacity(cap), inv_norm: 0.0,
            packed_rows: Vec::with_capacity(config.max_node_samples), gathered: Vec::new(), bin_counts: Vec::new(), packed_bins: Vec::new(), bins: Vec::new(),
            keyed: if uniform { Vec::new() } else { Vec::with_capacity(m) } }
    }

    /// Sample `cap` labels without replacement and fill `active_weights` with their per-label scoring weights.
    fn subsample(&mut self, rng: &mut StdRng) {
        let k = self.cap;
        if self.uniform {
            for i in 0..k {
                let pick = rng.random_range(i..self.active.len());
                self.active.swap(i, pick);
            }
            self.active.truncate(k);
            self.active.sort_unstable();
            self.active_weights.extend(self.active.iter().map(|&label| self.weights[label]));
            return;
        }
        self.active.sort_by(|&a, &b| self.weights[b].total_cmp(&self.weights[a]));
        let (mut heavy, mut k_rem) = (0, k);
        let mut w_rem: f64 = self.active.iter().map(|&label| self.weights[label]).sum();
        while k_rem > 1 && self.weights[self.active[heavy]] * (k_rem as f64) > w_rem {
            heavy += 1;
            k_rem -= 1;
            w_rem = self.active[heavy..].iter().map(|&label| self.weights[label]).sum();
        }
        let n_f = self.n_rows as f64;
        self.keyed.clear();
        for &label in &self.active[heavy..] {
            let p = self.totals_all[label] as f64;
            let w = self.weights[label] * p * (n_f - p);
            let u: f64 = rng.random_range(f64::MIN_POSITIVE..1.0);
            self.keyed.push((u.ln() / w, label));
        }
        self.keyed.select_nth_unstable_by(k_rem - 1, |a, b| b.0.total_cmp(&a.0));
        self.active.truncate(heavy);
        self.active.extend(self.keyed[..k_rem].iter().map(|&(_, label)| label));
        self.active.sort_unstable();
        let scale = if heavy == 0 { 0.0 } else { k_rem as f64 / w_rem };
        self.active_weights.extend(self.active.iter().map(|&label| (self.weights[label] * scale).max(1.0)));
    }
}

impl Tally for MultiLabelTally<'_> {
    type Side = MultiLabelSide;

    fn bin_width(&self) -> usize { self.active.len() + 1 }

    fn pure(&self, rows: &[u32]) -> bool { self.targets.pure(rows) }

    fn begin(&mut self, rows: &[u32], full_node: bool, rng: &mut StdRng) -> f32 {
        self.n_rows = rows.len();
        self.targets.collect_active(rows, full_node, &mut self.totals_all, &mut self.active);
        if self.active.is_empty() { return 0.0; }
        self.active_weights.clear();
        if self.active.len() > self.cap { self.subsample(rng); }
        else { self.active_weights.extend(self.active.iter().map(|&label| self.weights[label])); }
        self.active_totals.clear();
        self.active_totals.extend(self.active.iter().map(|&label| self.totals_all[label]));
        self.packed = self.active.len() <= 8 && self.n_rows < 65_536;
        if self.packed {
            self.packed_rows.clear();
            for &row in rows {
                let row_y = self.targets.row(row);
                let mut word = 0u128;
                for (slot, &label) in self.active.iter().enumerate() { word |= (row_y[label] as u128) << (slot * 16); }
                self.packed_rows.push(word);
            }
        } else {
            self.gathered.clear();
            self.gathered.reserve(rows.len() * self.active.len());
            for &row in rows { let row_y = self.targets.row(row); for &label in &self.active { self.gathered.push(row_y[label]); } }
        }
        let weight_sum: f64 = self.active_weights.iter().sum();
        self.weight_sum = weight_sum;
        self.unit_weights = self.active_weights.iter().all(|&w| w == 1.0);
        self.inv_norm = 1.0 / (weight_sum * self.n_rows as f64);
        let tbl = self.n_log_n.as_slice();
        let mut sum = 0.0;
        for (&pos, &w) in self.active_totals.iter().zip(&self.active_weights) { sum += w * (tbl[pos as usize] + tbl[self.n_rows - pos as usize]); }
        ((sum - tbl[self.n_rows] * weight_sum) * self.inv_norm) as f32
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
        let (left_count, right_count) = (left.count, self.n_rows - left.count);
        let tbl = self.n_log_n.as_slice();
        let base = tbl[left_count] + tbl[right_count];
        let (totals, weights) = (&self.active_totals[..k], &self.active_weights[..k]);
        let term = |lp: usize, tot: u32| {
            let rp = tot as usize - lp;
            tbl[lp] + tbl[left_count - lp] + tbl[rp] + tbl[right_count - rp]
        };
        let mut sum = 0.0;
        if self.packed {
            let mut bits = left.packed;
            if self.unit_weights {
                for &tot in totals {
                    sum += term((bits & 0xffff) as usize, tot);
                    bits >>= 16;
                }
            } else {
                for i in 0..k {
                    sum += weights[i] * term((bits & 0xffff) as usize, totals[i]);
                    bits >>= 16;
                }
            }
        } else {
            let positives = &left.positives[..k];
            for i in 0..k {
                let t = term(positives[i] as usize, totals[i]);
                sum += if self.unit_weights { t } else { weights[i] * t };
            }
        }
        ((sum - base * self.weight_sum) * self.inv_norm) as f32
    }
}

/// Fill row-major `labels.len() x dim` matrix `proj` with 2-pass MGS orthonormal Gaussian columns scaled by `sqrt(rows_a / dim) * label_scales`.
///
/// Targets fixed tree-count, latency, or `.ffm`-size budgets and small-sample, wide-feature, correlated multi-label datasets (such as `birds`) with more active labels than `max_labels`. Equal-fit-time runs usually favor `entropy_unweighted`.
fn fill_gaussian_projection(proj: &mut Vec<f32>, labels: &[usize], label_scales: &[f32], dim: usize, rng: &mut StdRng) {
    let rows_a = labels.len();
    proj.resize(rows_a * dim, 0.0);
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
    for (slot, &label) in labels.iter().enumerate() {
        let s = scale * label_scales[label];
        for value in &mut proj[slot * dim..(slot + 1) * dim] { *value *= s; }
    }
}

#[derive(Default)]
pub(crate) struct ProjSide { count: usize, sums: Vec<f32>, squares: Vec<f32> }

/// Scores multi-label cuts via per-node orthonormal Gaussian output projections and 3-row-prior standard deviation loss.
pub(crate) struct ProjectionTally<'a> {
    targets: LabelTargets<'a>, cap: usize, dim: usize, prior_rows: f32, label_scales: Vec<f32>, proj: Vec<f32>, window: Vec<f32>, totals_all: Vec<u32>,
    active_node: Vec<usize>, n_rows: usize, total_sums: Vec<f32>, total_squares: Vec<f32>, parent_means: Vec<f32>, bin_counts: Vec<u32>, bins: Vec<f32>
}

impl<'a> ProjectionTally<'a> {
    pub(crate) fn new(y: &'a [u8], m: usize, label_weights: Option<&[f32]>, config: &Config) -> Self {
        let (targets, weights) = LabelTargets::new(y, m, label_weights, config);
        let label_scales: Vec<f32> = weights.iter().map(|&w| w.sqrt() as f32).collect();
        let a = targets.active_tree.len();
        let cap = config.max_labels.map_or(a, |limit| a.min(limit));
        Self { targets, cap, dim: cap, prior_rows: config.split_prior_rows, label_scales, proj: Vec::new(),
            window: Vec::with_capacity(config.max_node_samples * cap), totals_all: vec![0; m], active_node: Vec::with_capacity(a), n_rows: 0,
            total_sums: Vec::with_capacity(cap), total_squares: Vec::with_capacity(cap), parent_means: Vec::with_capacity(cap), bin_counts: Vec::new(),
            bins: Vec::new() }
    }

    fn project_rows(&mut self, rows: &[u32], exact: bool) {
        let dim = self.dim;
        self.window.clear();
        self.window.resize(rows.len() * dim, 0.0);
        for (pos, &row) in rows.iter().enumerate() {
            let out = &mut self.window[pos * dim..(pos + 1) * dim];
            let row_y = self.targets.row(row);
            for (slot, &label) in self.active_node.iter().enumerate() {
                if row_y[label] == 0 { continue; }
                if exact { out[slot] = self.label_scales[label]; continue; }
                for (dst, &p) in out.iter_mut().zip(&self.proj[slot * dim..(slot + 1) * dim]) { *dst += p; }
            }
        }
    }
}

impl Tally for ProjectionTally<'_> {
    type Side = ProjSide;

    fn bin_width(&self) -> usize { 2 * self.dim + 1 }

    fn pure(&self, rows: &[u32]) -> bool { self.targets.pure(rows) }

    fn begin(&mut self, rows: &[u32], full_node: bool, rng: &mut StdRng) -> f32 {
        self.n_rows = rows.len();
        self.targets.collect_active(rows, full_node, &mut self.totals_all, &mut self.active_node);
        if self.active_node.is_empty() { return 0.0; }
        let exact = self.active_node.len() <= self.cap;
        self.dim = if exact { self.active_node.len() } else { self.cap };
        if !exact { fill_gaussian_projection(&mut self.proj, &self.active_node, &self.label_scales, self.dim, rng); }
        self.project_rows(rows, exact);
        let dim = self.dim;
        let first = &self.window[..dim];
        if self.window[dim..].chunks_exact(dim).all(|row| row == first) { return 0.0; }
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
        let sum: f32 = (0..dim).map(|d| {
            std_loss(Sums { target: self.total_sums[d], square: self.total_squares[d], count: self.n_rows }, self.n_rows, self.parent_means[d], self.prior_rows)
        }).sum();
        sum / dim as f32
    }

    fn clear_bins(&mut self, bins: usize) {
        self.bin_counts.clear();
        self.bin_counts.resize(bins, 0);
        self.bins.clear();
        self.bins.resize(bins * 2 * self.dim, 0.0);
    }

    #[inline(always)]
    fn bin_row(&mut self, bin: usize, _row: usize, pos: usize) {
        let dim = self.dim;
        self.bin_counts[bin] += 1;
        let row_z = &self.window[pos * dim..(pos + 1) * dim];
        let (sums, squares) = self.bins[bin * 2 * dim..(bin + 1) * 2 * dim].split_at_mut(dim);
        for d in 0..dim {
            let z = row_z[d];
            sums[d] += z;
            squares[d] += z * z;
        }
    }

    #[inline(always)]
    fn bin_count(&self, bin: usize) -> usize { self.bin_counts[bin] as usize }

    fn empty(&self) -> ProjSide { ProjSide { count: 0, sums: vec![0.0; self.cap], squares: vec![0.0; self.cap] } }

    #[inline(always)]
    fn clear(&self, side: &mut ProjSide) {
        side.count = 0;
        side.sums[..self.dim].fill(0.0);
        side.squares[..self.dim].fill(0.0);
    }

    #[inline(always)]
    fn add_row(&self, side: &mut ProjSide, _row: usize, pos: usize) {
        let dim = self.dim;
        side.count += 1;
        let row_z = &self.window[pos * dim..(pos + 1) * dim];
        let (sums, squares) = (&mut side.sums[..dim], &mut side.squares[..dim]);
        for d in 0..dim {
            let z = row_z[d];
            sums[d] += z;
            squares[d] += z * z;
        }
    }

    #[inline(always)]
    fn add_bin(&self, side: &mut ProjSide, bin: usize) {
        let dim = self.dim;
        side.count += self.bin_counts[bin] as usize;
        let (src_sums, src_squares) = self.bins[bin * 2 * dim..(bin + 1) * 2 * dim].split_at(dim);
        let (sums, squares) = (&mut side.sums[..dim], &mut side.squares[..dim]);
        for d in 0..dim {
            sums[d] += src_sums[d];
            squares[d] += src_squares[d];
        }
    }

    #[inline(always)]
    fn count(&self, side: &ProjSide) -> usize { side.count }

    #[inline(always)]
    fn score(&self, left: &ProjSide) -> f32 {
        let dim = self.dim;
        let left_n = left.count;
        let right_n = self.n_rows - left_n;
        let mut sum = 0.0f32;
        for d in 0..dim {
            let (ls, lq, pm) = (left.sums[d], left.squares[d], self.parent_means[d]);
            sum += std_loss(Sums { target: ls, square: lq, count: left_n }, self.n_rows, pm, self.prior_rows)
                + std_loss(Sums { target: self.total_sums[d] - ls, square: self.total_squares[d] - lq, count: right_n }, self.n_rows, pm, self.prior_rows);
        }
        sum / dim as f32
    }
}
