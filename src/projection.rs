use ndarray::ArrayView2;

#[derive(Clone, Debug, Default)]
pub(crate) struct Projections { pub phys: Vec<u32>, pub base: Vec<u32>, pub tables: Vec<u32>, pub offsets: Vec<usize> }

impl Projections {
    pub(crate) fn n_features(&self) -> usize { self.phys.len() }

    pub(crate) fn push_direct(&mut self, column: u32) {
        self.phys.push(column);
        self.base.push(0);
        self.offsets.push(self.tables.len());
    }

    pub(crate) fn push_projected(&mut self, base: u32, table: &[u32]) {
        self.phys.push(u32::MAX);
        self.base.push(base);
        self.tables.extend_from_slice(table);
        self.offsets.push(self.tables.len());
    }

    /// The number of training matrix columns these features read.
    pub(crate) fn n_columns(&self) -> usize {
        self.phys.iter().zip(&self.base).map(|(&phys, &base)| if phys == u32::MAX { base } else { phys }).max().map_or(0, |last| last as usize + 1)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct TrainingData<'a> { pub matrix: ArrayView2<'a, u32>, pub projections: &'a Projections }

impl<'a> TrainingData<'a> {
    pub(crate) fn n_features(&self) -> usize { self.projections.n_features() }

    pub(crate) fn n_rows(&self) -> usize { self.matrix.nrows() }

    #[inline]
    pub(crate) fn source(&self, feature: usize) -> (usize, &'a [u32]) {
        let phys = self.projections.phys[feature];
        if phys == u32::MAX {
            let table = &self.projections.tables[self.projections.offsets[feature]..self.projections.offsets[feature + 1]];
            (self.projections.base[feature] as usize, table)
        } else { (phys as usize, &[]) }
    }

    #[inline]
    pub(crate) fn value(&self, row: usize, feature: usize) -> u32 {
        let (column, table) = self.source(feature);
        let raw = self.matrix[[row, column]];
        if table.is_empty() { raw } else { table[raw as usize] }
    }
}
