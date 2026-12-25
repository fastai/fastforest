use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::classification::ClassTree;
use crate::forest::Tree;
use crate::tree::{EQUALITY_BIT, FEATURE_MASK, MISSING_RIGHT_BIT, TreeNode};
use crate::{ClassifierForest, Encoder, Forest, ForestError, Trend};

const MAGIC: &[u8; 8] = b"FFM\0\x0b\0\0\0";

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SavedValue { pub kind: u8, pub value: String }

impl SavedValue {
    pub fn validate(&self) -> Result<(), ForestError> {
        if self.kind > 5 { return Err(ForestError::new("saved model contains an unknown scalar type")); }
        match self.kind {
            2 if self.value != "0" && self.value != "1" => Err(ForestError::new("saved model contains an invalid boolean")),
            3 => self.value.parse::<i64>().map(|_| ()).map_err(|_| ForestError::new("saved model contains an invalid integer")),
            4 => self.value.parse::<f64>().map(|_| ()).map_err(|_| ForestError::new("saved model contains an invalid float")), _ => Ok(())
        }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ModelMetadata { pub markers: Vec<SavedValue>, pub date_columns: Vec<(usize, String)>, pub parameters: Vec<(String, SavedValue)> }

#[derive(Clone, Debug)]
pub enum SavedModel {
    Regression { encoder: Encoder, forest: Forest, metadata: ModelMetadata },
    Classification { encoder: Encoder, forest: ClassifierForest, metadata: ModelMetadata, classes: Vec<SavedValue> },
}

#[derive(Serialize, Deserialize)]
enum SavedTask { Regression { trend: Option<Trend> }, Classification { n_classes: usize, multilabel: bool, classes: Vec<SavedValue> } }

#[derive(Serialize, Deserialize)]
struct Header { writer_version: String, encoder: Encoder, metadata: ModelMetadata, n_trees: usize, feature_importances: Vec<f32>, task: SavedTask }

#[derive(Default)]
struct Bits(Vec<u8>, usize);

impl Bits {
    fn push(&mut self, v: bool) {
        if self.1 & 7 == 0 { self.0.push(0); }
        if v { *self.0.last_mut().unwrap() |= 1 << (self.1 & 7); }
        self.1 += 1;
    }
}

fn bit_at(bytes: &[u8], i: usize) -> bool { (bytes[i >> 3] >> (i & 7)) & 1 != 0 }
fn feat_width(n_features: usize) -> usize { if n_features <= 256 { 1 } else if n_features <= 65_536 { 2 } else { 4 } }
fn write_count(out: &mut Vec<u8>, n: u32) {
    let v = n - 1;
    if v < 255 { out.push(v as u8); } else {
        out.push(255);
        out.extend_from_slice(&v.to_le_bytes());
    }
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn err() -> ForestError { ForestError::new("truncated or malformed FastForest model") }
    fn take(&mut self, n: usize) -> Result<&'a [u8], ForestError> {
        let (head, tail) = self.0.split_at_checked(n).ok_or_else(Self::err)?;
        self.0 = tail;
        Ok(head)
    }
    fn count(&mut self) -> Result<u32, ForestError> {
        let v = match self.take(1)?[0] { 255 => u32::from_le_bytes(self.take(4)?.try_into().unwrap()), b => u32::from(b) };
        v.checked_add(1).ok_or_else(Self::err)
    }
}

fn encode_trees<'a, P: Copy + 'a>(
    trees: impl IntoIterator<Item = &'a [TreeNode<f32, P>]>, n_features: usize, out: &mut Vec<u8>, mut on_node: impl FnMut(&TreeNode<f32, P>)) {
    let (mut is_leaf, mut eq, mut mr) = (Bits::default(), Bits::default(), Bits::default());
    let (mut feats, mut cuts, mut work, width) = (Vec::new(), Vec::new(), Vec::new(), feat_width(n_features));
    for nodes in trees {
        work.push(0usize);
        while let Some(idx) = work.pop() {
            let node = &nodes[idx];
            on_node(node);
            is_leaf.push(node.is_leaf());
            if !node.is_leaf() {
                feats.extend_from_slice(&(node.feature() as u32).to_le_bytes()[..width]);
                eq.push(node.equality());
                mr.push(node.missing_right());
                cuts.extend_from_slice(&node.cut_val.to_le_bytes());
                work.extend([node.child as usize + 1, node.child as usize]);
            }
        }
    }
    for part in [&is_leaf.0, &feats, &eq.0, &mr.0, &cuts] { out.extend_from_slice(part); }
}

fn decode_trees<P: Default>(
    r: &mut Reader<'_>, n_trees: usize, n_features: usize, mut on_node: impl FnMut(&mut P, bool, u32, &mut Reader<'_>) -> Result<(), ForestError>
) -> Result<Vec<Vec<TreeNode<f32, P>>>, ForestError> {
    if n_trees == 0 { return Err(ForestError::new("saved forest contains no trees")); }
    let (max_bits, mut bit_pos, mut total_internal) = (r.0.len().saturating_mul(8), 0usize, 0usize);
    let (mut trees, mut work) = (Vec::with_capacity(n_trees.min(r.0.len())), Vec::new());
    for _ in 0..n_trees {
        let mut nodes = vec![TreeNode::new()];
        work.push(0usize);
        while let Some(idx) = work.pop() {
            if bit_pos >= max_bits { return Err(Reader::err()); }
            let leaf = bit_at(r.0, bit_pos);
            bit_pos += 1;
            if !leaf {
                let left = u32::try_from(nodes.len()).map_err(|_| Reader::err())?;
                (nodes[idx].child, nodes[idx].cut_col) = (left, 0);
                nodes.extend([TreeNode::new(), TreeNode::new()]);
                work.extend([left as usize + 1, left as usize]);
                total_internal += 1;
            }
        }
        trees.push(nodes);
    }
    r.take(bit_pos.div_ceil(8))?;
    let width = feat_width(n_features);
    let feats = r.take(total_internal.checked_mul(width).ok_or_else(Reader::err)?)?;
    let (eq, mr) = (r.take(total_internal.div_ceil(8))?, r.take(total_internal.div_ceil(8))?);
    let cuts = r.take(total_internal.checked_mul(4).ok_or_else(Reader::err)?)?;
    let mut k = 0usize;
    for nodes in &mut trees {
        let mut leaf_idx = 0u32;
        work.push(0usize);
        while let Some(idx) = work.pop() {
            let node = &mut nodes[idx];
            let leaf = node.is_leaf();
            on_node(&mut node.value, leaf, leaf_idx, r)?;
            if leaf { leaf_idx += 1; continue; }
            let mut raw = [0u8; 4];
            raw[..width].copy_from_slice(&feats[k * width..(k + 1) * width]);
            let feat = u32::from_le_bytes(raw);
            if feat as usize >= n_features || feat >= FEATURE_MASK { return Err(Reader::err()); }
            let flags = (if bit_at(eq, k) { EQUALITY_BIT } else { 0 }) | (if bit_at(mr, k) { MISSING_RIGHT_BIT } else { 0 });
            node.cut_col = feat | flags;
            node.cut_val = f32::from_le_bytes(cuts[4 * k..4 * k + 4].try_into().unwrap());
            work.extend([node.child as usize + 1, node.child as usize]);
            k += 1;
        }
    }
    Ok(trees)
}

fn encode_class_leaves(trees: &[ClassTree], n_classes: usize, multilabel: bool, out: &mut Vec<u8>) {
    let total_leaves: usize = trees.iter().map(|t| t.leaf_rows.len()).sum();
    for &n in trees.iter().flat_map(|t| &t.leaf_rows) { write_count(out, n); }
    let stored_cols = if multilabel { n_classes } else { n_classes - 1 };
    let mut nz_mask = vec![0u8; total_leaves.saturating_mul(stored_cols).div_ceil(8)];
    let mut nz_vals = vec![Vec::new(); stored_cols];
    for (g, (p, &n)) in trees.iter().flat_map(|t| t.probabilities.chunks_exact(n_classes).zip(&t.leaf_rows)).enumerate() {
        let nf = n as f64;
        for (col, vals) in nz_vals.iter_mut().enumerate() {
            let val = p[col];
            if val == 0.0 { continue; }
            let k = (val as f64 * nf).round().clamp(0.0, nf) as u32;
            if k == 0 { continue; }
            let bit = col * total_leaves + g;
            nz_mask[bit >> 3] |= 1 << (bit & 7);
            write_count(vals, k);
        }
    }
    out.extend_from_slice(&nz_mask);
    for vals in nz_vals { out.extend_from_slice(&vals); }
}

fn decode_tree_col(tree: &mut ClassTree, col: usize, nz_mask: &[u8], bit_idx: &mut usize, rem: &mut [u32], r: &mut Reader<'_>) -> Result<(), ForestError> {
    let (mut l, n_leaves, n_classes) = (0usize, tree.leaf_rows.len(), tree.n_classes);
    while l < n_leaves {
        if *bit_idx & 7 == 0 && l + 8 <= n_leaves && nz_mask[*bit_idx >> 3] == 0 { (l, *bit_idx) = (l + 8, *bit_idx + 8); continue; }
        if bit_at(nz_mask, *bit_idx) {
            let (n, k) = (tree.leaf_rows[l], r.count()?);
            if k > n { return Err(Reader::err()); }
            tree.probabilities[l * n_classes + col] = k as f32 * (1.0 / n as f32);
            if let Some(left) = rem.get_mut(l) { *left = left.checked_sub(k).ok_or_else(Reader::err)?; }
        }
        (l, *bit_idx) = (l + 1, *bit_idx + 1);
    }
    Ok(())
}

fn decode_class_trees(r: &mut Reader<'_>, nodes_list: Vec<Vec<TreeNode<f32, u32>>>, n_classes: usize, multilabel: bool) -> Result<Vec<ClassTree>, ForestError> {
    if n_classes < if multilabel { 1 } else { 2 } { return Err(ForestError::new("saved classifier dimensions are invalid")); }
    let stored_cols = if multilabel { n_classes } else { n_classes - 1 };
    let total_leaves: usize = nodes_list.iter().map(|n| n.len().div_ceil(2)).sum();
    let mask_len = total_leaves.checked_mul(stored_cols).ok_or_else(Reader::err)?.div_ceil(8);
    if mask_len > r.0.len() { return Err(Reader::err()); }
    let mut trees: Vec<_> = nodes_list.into_iter().map(|nodes| {
        let n_leaves = nodes.len().div_ceil(2);
        let leaf_rows: Vec<u32> = (0..n_leaves).map(|_| r.count()).collect::<Result<_, _>>()?;
        let probabilities = vec![0.0_f32; n_leaves.checked_mul(n_classes).ok_or_else(Reader::err)?];
        Ok(ClassTree { nodes, probabilities, leaf_rows, n_classes })
    }).collect::<Result<_, ForestError>>()?;
    let nz_mask = r.take(mask_len)?;
    let mut rem: Vec<u32> = if multilabel { Vec::new() } else { trees.iter().flat_map(|t| t.leaf_rows.iter().copied()).collect() };
    let mut bit_idx = 0usize;
    for col in 0..stored_cols {
        let mut offset = 0usize;
        for tree in &mut trees {
            let slice = if multilabel { &mut [][..] } else { &mut rem[offset..offset + tree.leaf_rows.len()] };
            decode_tree_col(tree, col, nz_mask, &mut bit_idx, slice, r)?;
            offset += tree.leaf_rows.len();
        }
    }
    for ((p, &n), left) in trees.iter_mut().flat_map(|t| t.probabilities.chunks_exact_mut(n_classes).zip(&t.leaf_rows)).zip(rem) {
        p[n_classes - 1] = left as f32 * (1.0 / n as f32);
    }
    Ok(trees)
}

impl SavedModel {
    pub fn regression(encoder: Encoder, forest: Forest, metadata: ModelMetadata) -> Self { Self::Regression { encoder, forest, metadata } }

    pub fn classification(encoder: Encoder, forest: ClassifierForest, metadata: ModelMetadata, classes: Vec<SavedValue>) -> Self {
        Self::Classification { encoder, forest, metadata, classes }
    }

    pub fn validate(&self) -> Result<(), ForestError> {
        let (encoder, metadata) = match self {
            Self::Regression { encoder, forest, metadata } => {
                encoder.validate_loaded()?;
                forest.validate_loaded(encoder.n_features())?;
                (encoder, metadata)
            }
            Self::Classification { encoder, forest, metadata, classes } => {
                encoder.validate_loaded()?;
                forest.validate_loaded(encoder.n_features())?;
                if classes.len() != forest.n_classes() { return Err(ForestError::new("saved classifier class dimensions are inconsistent")); }
                classes.iter().try_for_each(SavedValue::validate)?;
                (encoder, metadata)
            }
        };
        if metadata.markers.len() != encoder.input_names().len() { return Err(ForestError::new("saved missing-value metadata has the wrong length")); }
        metadata.markers.iter().try_for_each(SavedValue::validate)
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, ForestError> {
        self.validate()?;
        let n_features = self.encoder().n_features();
        let (n_trees, feature_importances, task) = match self {
            Self::Regression { forest, .. } => (forest.n_trees(), forest.feature_importances().to_vec(), SavedTask::Regression { trend: forest.trend }),
            Self::Classification { forest, classes, .. } => (forest.n_trees(), forest.feature_importances().to_vec(),
                SavedTask::Classification { n_classes: forest.n_classes(), multilabel: forest.is_multilabel(), classes: classes.clone() })
        };
        let header = Header { writer_version: env!("CARGO_PKG_VERSION").to_owned(), encoder: self.encoder().clone(), metadata: self.metadata().clone(), n_trees,
            feature_importances, task };
        let mut raw = bincode::serde::encode_to_vec(&header, bincode::config::standard())
            .map_err(|error| ForestError::new(format!("could not encode model: {error}")))?;
        match self {
            Self::Regression { forest, .. } => {
                let mut values = Vec::new();
                encode_trees(forest.trees().iter().map(|t| t.nodes.as_slice()), n_features, &mut raw, |n| values.extend_from_slice(&n.value.to_le_bytes()));
                raw.extend_from_slice(&values);
            }
            Self::Classification { forest, .. } => {
                let trees = forest.trees();
                encode_trees(trees.iter().map(|t| t.nodes.as_slice()), n_features, &mut raw, |_| {});
                encode_class_leaves(trees, forest.n_classes(), forest.is_multilabel(), &mut raw);
            }
        }
        let compressed = fbz::compress(&raw, fbz::EncodeFormat::Bzip2, fbz::EncodeOptions { level: Some(1), ..fbz::EncodeOptions::default() })
            .map_err(|error| ForestError::new(format!("could not compress model: {error}")))?;
        let mut bytes = Vec::with_capacity(MAGIC.len() + compressed.len());
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&compressed);
        Ok(bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ForestError> {
        if !bytes.starts_with(MAGIC) { return Err(ForestError::new("unsupported or malformed FastForest model")); }
        let raw = fbz::decompress(&bytes[MAGIC.len()..], fbz::DecodeOptions::default())
            .map_err(|error| ForestError::new(format!("could not decompress model: {error}")))?;
        let (header, used): (Header, usize) = bincode::serde::decode_from_slice(&raw, bincode::config::standard())
            .map_err(|error| ForestError::new(format!("could not decode model: {error}")))?;
        let (n_features, mut reader) = (header.encoder.n_features(), Reader(&raw[used..]));
        let model = match header.task {
            SavedTask::Regression { trend } => {
                let trees = decode_trees::<f32>(&mut reader, header.n_trees, n_features, |v, _, _, r| {
                    *v = f32::from_le_bytes(r.take(4)?.try_into().unwrap());
                    Ok(())
                })?;
                let forest = Forest::from_loaded(trees.into_iter().map(|nodes| Tree { nodes }).collect(), n_features, header.feature_importances, trend);
                Self::Regression { encoder: header.encoder, forest, metadata: header.metadata }
            }
            SavedTask::Classification { n_classes, multilabel, classes } => {
                let nodes_list = decode_trees::<u32>(&mut reader, header.n_trees, n_features, |v, leaf, idx, _| {
                    if leaf { *v = idx; }
                    Ok(())
                })?;
                let trees = decode_class_trees(&mut reader, nodes_list, n_classes, multilabel)?;
                let forest = ClassifierForest::from_loaded(trees, n_features, n_classes, multilabel, header.feature_importances);
                Self::Classification { encoder: header.encoder, forest, metadata: header.metadata, classes }
            }
        };
        if !reader.0.is_empty() { return Err(ForestError::new("saved model contains trailing data")); }
        model.validate()?;
        Ok(model)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, ForestError> {
        let path = path.as_ref();
        let mut file = File::open(path).map_err(|error| ForestError::new(format!("could not open {:?}: {error}", path)))?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).map_err(|error| ForestError::new(format!("could not read {:?}: {error}", path)))?;
        Self::from_bytes(&bytes)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), ForestError> {
        let path = path.as_ref();
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        let bytes = self.to_bytes()?;
        // `NamedTempFile` would make the saved model private.
        let mut temporary = tempfile::Builder::new().make_in(parent, |path| File::create_new(path))
            .map_err(|error| ForestError::new(format!("could not create model file: {error}")))?;
        if let Ok(existing) = std::fs::metadata(path) {
            temporary.as_file().set_permissions(existing.permissions()).map_err(|error| ForestError::new(format!("could not create model file: {error}")))?;
        }
        temporary.write_all(&bytes).and_then(|_| temporary.as_file_mut().sync_all())
            .map_err(|error| ForestError::new(format!("could not write model: {error}")))?;
        temporary.persist(path).map_err(|error| ForestError::new(format!("could not save {:?}: {}", path, error.error)))?;
        Ok(())
    }

    pub fn encoder(&self) -> &Encoder { match self { Self::Regression { encoder, .. } | Self::Classification { encoder, .. } => encoder } }

    pub fn metadata(&self) -> &ModelMetadata { match self { Self::Regression { metadata, .. } | Self::Classification { metadata, .. } => metadata } }
}
