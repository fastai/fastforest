/// Where an encoded feature's ranks come from: a column of the training matrix, read directly or through a lookup table.
///
/// `table` is empty for a direct read. `missing` is the rank of a missing value, or `u32::MAX` if training had none. `cutoffs` holds the native value of each rank.
#[derive(Clone, Debug)]
pub(crate) struct Projection { pub column: usize, pub table: Vec<u32>, pub missing: u32, pub cutoffs: Vec<f32> }

impl Projection { pub(crate) fn rank(&self, raw: u32) -> u32 { if self.table.is_empty() { raw } else { self.table[raw as usize] } } }

/// The ranks that an encoder produced from its training rows.
#[derive(Clone, Copy)]
pub(crate) struct TrainingData<'a> { pub data: &'a [u32], pub n_rows: usize, pub n_columns: usize, pub features: &'a [Projection] }

impl TrainingData<'_> {
    pub(crate) fn row(&self, row: usize) -> &[u32] { &self.data[row * self.n_columns..(row + 1) * self.n_columns] }

    pub(crate) fn value(&self, row: usize, feature: usize) -> u32 {
        let source = &self.features[feature];
        source.rank(self.data[row * self.n_columns + source.column])
    }

    pub(crate) fn cardinality(&self, feature: usize) -> usize { self.features[feature].cutoffs.len() }

    pub(crate) fn observed(&self, feature: usize) -> usize { self.cardinality(feature).min(self.features[feature].missing as usize) }

    pub(crate) fn cutoff(&self, feature: usize, rank: u32) -> f32 { self.features[feature].cutoffs[rank as usize] }
}
