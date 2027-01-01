/// Where an encoded feature's ranks come from: a column of the training matrix, read directly or through a lookup table.
///
/// `table` is empty for a direct read. `missing` is the rank of a missing value, or `u32::MAX` if training had none. `cutoffs` holds the native value of each rank.
#[derive(Clone, Debug)]
pub(crate) struct Projection { pub column: usize, pub table: Vec<u32>, pub missing: u32, pub cutoffs: Vec<f32> }

impl Projection {
    pub(crate) fn rank(&self, raw: u32) -> u32 { if self.table.is_empty() { raw } else { self.table[raw as usize] } }
    pub(crate) fn at(&self, row: &[u32]) -> u32 { self.rank(row[self.column]) }
}

/// Encoded training ranks and cutoff tables produced by `Encoder::fit_arrow`.
#[derive(Clone, Debug)]
pub struct EncodedData { data: Vec<u32>, n_rows: usize, n_columns: usize, pub(crate) features: Vec<Projection> }

impl EncodedData {
    pub(crate) fn new(data: Vec<u32>, n_rows: usize, n_columns: usize, features: Vec<Projection>) -> Self { Self { data, n_rows, n_columns, features } }

    pub fn n_rows(&self) -> usize { self.n_rows }

    pub fn n_columns(&self) -> usize { self.n_columns }

    pub fn n_features(&self) -> usize { self.features.len() }

    pub fn n_projected(&self) -> usize { self.features.iter().filter(|f| !f.table.is_empty()).count() }

    pub(crate) fn row(&self, row: usize) -> &[u32] { &self.data[row * self.n_columns..(row + 1) * self.n_columns] }

    pub(crate) fn value(&self, row: usize, feature: usize) -> u32 {
        let source = &self.features[feature];
        source.rank(self.data[row * self.n_columns + source.column])
    }

    pub(crate) fn cardinality(&self, feature: usize) -> usize { self.features[feature].cutoffs.len() }

    pub(crate) fn observed(&self, feature: usize) -> usize { self.cardinality(feature).min(self.features[feature].missing as usize) }

    pub(crate) fn cutoff(&self, feature: usize, rank: u32) -> f32 { self.features[feature].cutoffs[rank as usize] }
}
