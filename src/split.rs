use std::collections::HashSet;

use rand::RngExt;
use rand::rngs::StdRng;

use crate::Config;
use crate::projection::{Projection, TrainingData};
use crate::tree::Branch;

/// What a task adds up to score a cut: a `Side` for the rows sent left, and bins of rows that move together.
pub(crate) trait Tally {
    type Side: Default;

    /// The numbers held in each bin.
    fn bin_width(&self) -> usize;
    /// Whether `rows` leave nothing to separate.
    fn pure(&self, rows: &[u32]) -> bool;
    /// Take `rows` as the whole that later sides are part of, and return its score uncut.
    fn begin(&mut self, rows: &[u32], full_node: bool, rng: &mut StdRng) -> f32;
    fn clear_bins(&mut self, bins: usize);
    fn bin_row(&mut self, bin: usize, row: usize, pos: usize);
    fn bin_count(&self, bin: usize) -> usize;
    fn empty(&self) -> Self::Side;
    fn clear(&self, side: &mut Self::Side);
    fn add_row(&self, side: &mut Self::Side, row: usize, pos: usize);
    /// Add `rows` to an empty side.
    #[inline(always)]
    fn fill(&self, side: &mut Self::Side, rows: &[RankedRow]) { for row in rows { self.add_row(side, row.row as usize, row.pos as usize); } }
    fn add_bin(&self, side: &mut Self::Side, bin: usize);
    fn count(&self, side: &Self::Side) -> usize;
    /// The score with `left`, neither empty nor everything, on one side of the cut.
    fn score(&self, left: &Self::Side) -> f32;
}

/// The best cut so far of `n_rows` rows.
struct Best { n_rows: usize, full_node: bool, impurity: f32, score: f32, branch: Option<Branch> }

impl Best {
    /// `missing_right` is None when none of the rows is missing. A missing value then goes to the larger child.
    #[inline(always)]
    fn offer<T: Tally>(&mut self, tally: &T, left: &T::Side, (cut_col, cut_val): (usize, u32), equality: bool, missing_right: Option<bool>) {
        let count = tally.count(left);
        if count == 0 || count == self.n_rows { return; }
        let score = tally.score(left);
        if score > self.score {
            self.score = score;
            let missing_right = missing_right.unwrap_or(self.n_rows - count >= count);
            self.branch = Some(Branch { cut_col, cut_val, equality, missing_right, gain: score - self.impurity });
        }
    }
}

struct DenseFeature<'a> { cut_col: usize, source: &'a Projection, offset: usize }

struct SampledFeature<'a> { cut_col: usize, source: &'a Projection, offset: usize, start: usize, len: usize, has_missing: bool }

impl SampledFeature<'_> {
    #[inline(always)]
    fn bin(&self, values: &[u32], thresholds: &[u32]) -> usize {
        let rank = self.source.rank(values[self.source.column]);
        let idx = if rank == self.source.missing { self.len + 1 } else { thresholds[self.start..self.start + self.len].partition_point(|&t| t <= rank) };
        self.offset + idx
    }

    fn sweep<T: Tally>(&self, tally: &T, thresholds: &[u32], left: &mut T::Side, best: &mut Best) {
        let ts = &thresholds[self.start..self.start + self.len];
        let missing_bin = self.has_missing.then_some(self.offset + self.len + 1).filter(|&bin| tally.bin_count(bin) > 0);
        let scan = |left: &mut T::Side, best: &mut Best, missing_right| {
            for (index, &cut_val) in ts.iter().enumerate() {
                let bin = self.offset + index;
                if tally.bin_count(bin) > 0 {
                    tally.add_bin(left, bin);
                    best.offer(tally, left, (self.cut_col, cut_val), false, missing_right);
                }
            }
        };
        tally.clear(left);
        scan(left, best, missing_bin.map(|_| true));
        let Some(mbin) = missing_bin else { return };
        let last = self.offset + self.len;
        if tally.bin_count(last) > 0 { tally.add_bin(left, last); }
        best.offer(tally, left, (self.cut_col, self.source.missing), false, Some(true));
        tally.clear(left);
        tally.add_bin(left, mbin);
        scan(left, best, Some(false));
    }
}

#[derive(Clone, Copy)]
pub(crate) struct RankedRow { rank: u32, pub row: u32, pub pos: u32 }

/// The rows of a node that share a rank, either added up already or listed.
#[derive(Clone, Copy)]
enum Level<'a> { Counted(usize), Sorted(&'a [RankedRow]) }

impl Level<'_> {
    fn count<T: Tally>(self, tally: &T) -> usize { match self { Self::Counted(bin) => tally.bin_count(bin), Self::Sorted(rows) => rows.len() } }
}

#[derive(Default)]
struct Sides<S> { left: S, equal: S }

/// Chooses the branch at each node of a tree. The buffers are reused between nodes.
pub(crate) struct SplitFinder<'a, T: Tally> {
    x: TrainingData<'a>, config: &'a Config, pub tally: T, sides: Sides<T::Side>, cutoffs: Vec<(usize, u32)>, keys: HashSet<(usize, u32)>,
    dense: Vec<DenseFeature<'a>>, sampled: Vec<SampledFeature<'a>>, thresholds: Vec<u32>, sorted: Vec<RankedRow>
}

impl<'a, T: Tally> SplitFinder<'a, T> {
    pub(crate) fn new(x: TrainingData<'a>, config: &'a Config, tally: T) -> Self {
        let sides = Sides { left: tally.empty(), equal: tally.empty() };
        Self { x, config, tally, sides, cutoffs: Vec::new(), keys: HashSet::new(), dense: Vec::new(), sampled: Vec::new(), thresholds: Vec::new(),
            sorted: Vec::new() }
    }

    /// The best branch for a node's `rows`, judged on at most `max_node_samples` of them, or None for a leaf.
    pub(crate) fn find(&mut self, rows: &[u32], rng: &mut StdRng) -> Option<Branch> {
        let n_features = self.x.features.len();
        let n_rows = rows.len().min(self.config.max_node_samples);
        if n_features == 0 || rows.len() < self.config.min_node_size || self.tally.pure(&rows[..n_rows]) { return None; }
        let features = rand::seq::index::sample(rng, n_features, self.config.max_features.resolve(n_features)).into_vec();
        if self.config.random_splitter { self.draw_cutoffs(rows, n_rows, &features, rng); }
        let full_node = n_rows == rows.len();
        let start = if full_node { 0 } else { rng.random_range(0..=rows.len() - n_rows) };
        let rows = &rows[start..start + n_rows];
        let impurity = self.tally.begin(rows, full_node, rng);
        if impurity >= 0.0 { return None; }
        let mut best = Best { n_rows, full_node, impurity, score: impurity, branch: None };
        if self.config.random_splitter { self.try_cutoffs(rows, &mut best) }
        else { self.try_every_cut(rows, features, &mut best, rng) }
        best.branch
    }

    fn draw_cutoffs(&mut self, rows: &[u32], n_rows: usize, features: &[usize], rng: &mut StdRng) {
        self.cutoffs.clear();
        self.keys.clear();
        let attempts = (n_rows as f32 * (features.len() as f32).sqrt() / self.config.cutoff_divisor) as usize;
        for _ in 0..attempts.max(4).min(rows.len().saturating_mul(features.len())) {
            let cut_col = features[rng.random_range(0..features.len())];
            let cutoff = (cut_col, self.x.value(rows[rng.random_range(0..rows.len())] as usize, cut_col));
            if self.keys.insert(cutoff) { self.cutoffs.push(cutoff); }
        }
    }

    /// Each cutoff has a bin for the rows below it, then one for the missing rows.
    fn try_cutoffs(&mut self, rows: &[u32], best: &mut Best) {
        let Self { x, tally, sides: Sides { left, .. }, cutoffs, .. } = self;
        tally.clear_bins(2 * cutoffs.len());
        for (pos, &row) in rows.iter().enumerate() {
            let values = x.row(row as usize);
            for (index, &(cut_col, cut_val)) in cutoffs.iter().enumerate() {
                let source = &x.features[cut_col];
                let value = source.rank(values[source.column]);
                if value == source.missing { tally.bin_row(2 * index + 1, row as usize, pos); }
                else if value < cut_val { tally.bin_row(2 * index, row as usize, pos); }
            }
        }
        for (index, &cutoff) in cutoffs.iter().enumerate() {
            let missing = tally.bin_count(2 * index + 1) > 0;
            tally.clear(left);
            tally.add_bin(left, 2 * index);
            best.offer(tally, left, cutoff, false, missing.then_some(true));
            if missing {
                tally.add_bin(left, 2 * index + 1);
                best.offer(tally, left, cutoff, false, Some(false));
            }
        }
    }

    fn sample_thresholds(&mut self, rows: &[u32], cut_col: usize, max_cuts: usize, rng: &mut StdRng) -> (usize, usize) {
        let Self { x, thresholds, .. } = self;
        let source = &x.features[cut_col];
        let observed = x.cardinality(cut_col).min(source.missing as usize) as u32;
        let start = thresholds.len();
        let (missing, n) = (source.missing, rows.len() as u64);
        for _ in 0..max_cuts {
            let pick = ((rng.random::<u32>() as u64 * n) >> 32) as usize;
            let rank = source.rank(x.row(rows[pick] as usize)[source.column]);
            if rank != missing { thresholds.push(rank); }
        }
        let end = thresholds.len();
        thresholds[start..end].sort_unstable();
        let (mut prev, mut dup) = (u32::MAX, false);
        for i in start..end {
            let r = thresholds[i];
            if r == prev {
                if !dup && r + 1 < observed {
                    thresholds.push(r + 1);
                    dup = true;
                }
            } else {
                if r == 0 && 1 < observed { thresholds[i] = 1; }
                (prev, dup) = (r, false);
            }
        }
        thresholds[start..].sort_unstable();
        let (mut write, mut last) = (start, 0u32);
        for read in start..thresholds.len() {
            let r = thresholds[read];
            if r > last {
                thresholds[write] = r;
                write += 1;
                last = r;
            }
        }
        thresholds.truncate(write);
        (start, write - start)
    }

    fn bin_features(&mut self, rows: &[u32], features: &[usize], rng: &mut StdRng) {
        let sort_work = rows.len() * (rows.len().ilog2() as usize + 1);
        let mut bins = 0;
        self.dense.clear();
        self.sampled.clear();
        self.thresholds.clear();
        for &cut_col in features {
            let cardinality = self.x.cardinality(cut_col);
            let source = &self.x.features[cut_col];
            if cardinality <= rows.len() && cardinality * self.tally.bin_width() <= sort_work {
                self.dense.push(DenseFeature { cut_col, source, offset: bins });
                bins += cardinality;
            } else if let Some(max_cuts) = self.config.max_cuts && cardinality > self.config.max_node_samples && rows.len() > max_cuts + 1 {
                let has_missing = source.missing != u32::MAX;
                let (start, len) = self.sample_thresholds(rows, cut_col, max_cuts, rng);
                self.sampled.push(SampledFeature { cut_col, source, offset: bins, start, len, has_missing });
                bins += len + 1 + usize::from(has_missing);
            }
        }
        if bins == 0 { return; }
        self.tally.clear_bins(bins);
        for (pos, &row) in rows.iter().enumerate() {
            let values = self.x.row(row as usize);
            for feature in &self.dense { self.tally.bin_row(feature.offset + feature.source.rank(values[feature.source.column]) as usize, row as usize, pos); }
            for feature in &self.sampled { self.tally.bin_row(feature.bin(values, &self.thresholds), row as usize, pos); }
        }
    }

    /// Count the ranks of a feature when that takes less work than sorting its rows, or bin continuous features into sampled thresholds.
    fn try_every_cut(&mut self, rows: &[u32], features: Vec<usize>, best: &mut Best, rng: &mut StdRng) {
        self.bin_features(rows, &features, rng);
        let mut sides = std::mem::take(&mut self.sides);
        let (mut dense, mut sampled) = (0, 0);
        for cut_col in features {
            let missing_rank = self.x.features[cut_col].missing;
            if let Some(&DenseFeature { offset, .. }) = self.dense.get(dense).filter(|feature| feature.cut_col == cut_col) {
                dense += 1;
                let observed = self.x.cardinality(cut_col).min(missing_rank as usize);
                let filled = |rank: usize| (self.tally.bin_count(offset + rank) > 0).then_some((rank as u32, Level::Counted(offset + rank)));
                let missing = (missing_rank != u32::MAX).then(|| filled(observed)).flatten().map(|(_, level)| level);
                self.sweep(&mut sides, cut_col, || (0..observed).filter_map(filled), missing, true, best);
            } else if let Some(feature) = self.sampled.get(sampled).filter(|feature| feature.cut_col == cut_col) {
                sampled += 1;
                feature.sweep(&self.tally, &self.thresholds, &mut sides.left, best);
            } else {
                self.sorted.clear();
                self.sorted.extend(rows.iter().enumerate().map(|(pos, &row)| RankedRow { rank: self.x.value(row as usize, cut_col), row, pos: pos as u32 }));
                self.sorted.sort_unstable_by_key(|row| row.rank);
                let (observed, missing) = self.sorted.split_at(self.sorted.partition_point(|row| row.rank != missing_rank));
                let levels = || observed.chunk_by(|a, b| a.rank == b.rank).map(|rows| (rows[0].rank, Level::Sorted(rows)));
                self.sweep(&mut sides, cut_col, levels, (!missing.is_empty()).then_some(Level::Sorted(missing)), false, best);
            }
        }
        self.sides = sides;
    }

    /// Try each cut between a feature's `levels`, and each level alone, first with any `missing` rows on the right and then on the left.
    ///
    /// `counted` and sorted features differ in two ways: which of two equally good cuts wins, and whether to split the missing rows from all the others.
    fn sweep<'l, I: Iterator<Item = (u32, Level<'l>)>>(
        &self, Sides { left, equal }: &mut Sides<T::Side>, cut_col: usize, levels: impl Fn() -> I, missing: Option<Level<'l>>, counted: bool, best: &mut Best) {
        let tally = &self.tally;
        let missing_rank = self.x.features[cut_col].missing;
        let observed = self.x.cardinality(cut_col).min(missing_rank as usize);
        let missing_right = missing.map(|_| true);
        let set = |side: &mut T::Side, level| {
            tally.clear(side);
            match level { Level::Counted(bin) => tally.add_bin(side, bin), Level::Sorted(rows) => tally.fill(side, rows) }
        };
        let advance = |left: &mut T::Side, level| match level {
            Level::Counted(bin) => tally.add_bin(left, bin),
            Level::Sorted(rows) => { for row in rows { tally.add_row(left, row.row as usize, row.pos as usize) } }
        };
        tally.clear(left);
        for (rank, level) in levels() {
            if !counted { best.offer(tally, left, (cut_col, rank), false, missing_right); }
            if rank > 0 && (rank as usize) + 1 < observed && (!best.full_node || level.count(tally) > 1) {
                set(equal, level);
                best.offer(tally, equal, (cut_col, rank), true, missing_right);
            }
            if counted { best.offer(tally, left, (cut_col, rank), false, missing_right); }
            advance(left, level);
        }
        let Some(missing) = missing else { return };
        if counted { best.offer(tally, left, (cut_col, missing_rank), false, missing_right); }
        set(left, missing);
        for (index, (rank, level)) in levels().enumerate() {
            if rank > 0 && (counted || index > 0) { best.offer(tally, left, (cut_col, rank), false, Some(false)); }
            advance(left, level);
        }
    }
}
