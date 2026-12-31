use std::cmp::Ordering;
use std::fs::File;
use std::hash::{Hash, Hasher};
use std::io::{Read, Write};
use std::path::Path;
use std::slice;

use serde::{Deserialize, Serialize};

use crate::classification::ClassTree;
use crate::ensemble::FittedTrees;
use crate::forest::Tree;
use crate::tree::TreeNode;
use crate::{ClassifierForest, Encoder, Forest, ForestError};

const MAGIC: &[u8; 8] = b"FFM\0\x0d\0\0\0";

#[derive(Clone, Debug, Serialize, Deserialize)]
pub enum SavedValue { Null, Bool(bool), Int(i128), Float(f64), Text(String) }

#[derive(PartialEq, Eq, PartialOrd, Ord, Hash)]
enum SavedKey<'a> { Null, Bool(bool), Int(i128), Float(u64), Text(&'a str) }

impl SavedValue {
    fn key(&self) -> SavedKey<'_> {
        match self {
            Self::Null => SavedKey::Null,
            Self::Bool(v) => SavedKey::Bool(*v),
            Self::Int(v) => SavedKey::Int(*v),
            Self::Float(v) if v.is_nan() => SavedKey::Float(u64::MAX),
            Self::Float(v) => {
                let b = (if *v == 0.0 { 0.0 } else { *v }).to_bits();
                SavedKey::Float(b ^ if b >> 63 != 0 { u64::MAX } else { 1 << 63 })
            }
            Self::Text(v) => SavedKey::Text(v),
        }
    }
}

impl Ord for SavedValue { fn cmp(&self, other: &Self) -> Ordering { self.key().cmp(&other.key()) } }
impl PartialOrd for SavedValue { fn partial_cmp(&self, other: &Self) -> Option<Ordering> { Some(self.cmp(other)) } }
impl PartialEq for SavedValue { fn eq(&self, other: &Self) -> bool { self.key() == other.key() } }
impl Eq for SavedValue {}
impl Hash for SavedValue { fn hash<H: Hasher>(&self, state: &mut H) { self.key().hash(state) } }

#[derive(Clone, Debug)]
pub enum SavedModel {
    Regression { encoder: Encoder, forest: Forest, parameters: Vec<(String, SavedValue)> },
    Classification { encoder: Encoder, forest: ClassifierForest, parameters: Vec<(String, SavedValue)>, classes: Vec<SavedValue> },
}

#[derive(Clone, Copy, Debug)]
pub enum ModelRef<'a> {
    Regression { encoder: &'a Encoder, forest: &'a Forest, parameters: &'a [(String, SavedValue)] },
    Classification { encoder: &'a Encoder, forest: &'a ClassifierForest, parameters: &'a [(String, SavedValue)], classes: &'a [SavedValue] },
}

impl<'a> From<&'a SavedModel> for ModelRef<'a> { fn from(model: &'a SavedModel) -> Self { model.as_ref() } }

#[derive(Serialize, Deserialize)]
struct SavedTrees { tags: Vec<u8>, feats: Vec<u32>, cuts: Vec<f32> }

#[derive(Serialize, Deserialize)]
enum SavedPayload<C = Vec<SavedValue>> { Regression { values: Vec<f32> }, Classification { multilabel: bool, classes: C, gaps: Vec<u64>, values: Vec<f32> } }

#[derive(Serialize, Deserialize)]
struct SavedFile<W = String, E = Encoder, P = Vec<(String, SavedValue)>, I = Vec<f32>, C = Vec<SavedValue>> {
    #[allow(dead_code)] writer_version: W, encoder: E, parameters: P, n_trees: usize, feature_importances: I, trees: SavedTrees, payload: SavedPayload<C>
}

fn malformed() -> ForestError { ForestError::new("truncated or malformed FastForest model") }

fn encode_trees<'a, P: Copy + 'a>(trees: impl IntoIterator<Item = &'a [TreeNode<f32, P>]>, mut on_node: impl FnMut(usize, &TreeNode<f32, P>)) -> SavedTrees {
    let (mut tags, mut feats, mut cuts, mut work) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (tree_idx, nodes) in trees.into_iter().enumerate() {
        work.push(0usize);
        while let Some(idx) = work.pop() {
            let node = &nodes[idx];
            on_node(tree_idx, node);
            if node.is_leaf() { tags.push(0); continue; }
            tags.push(1 | u8::from(node.equality()) << 1 | u8::from(node.missing_right()) << 2);
            feats.push(node.feature() as u32);
            cuts.push(node.cut_val);
            work.extend([node.child as usize + 1, node.child as usize]);
        }
    }
    SavedTrees { tags, feats, cuts }
}

struct TreeDecoder<'a, F> { tags: slice::Iter<'a, u8>, feats: slice::Iter<'a, u32>, cuts: slice::Iter<'a, f32>, n_features: usize, on_node: F }

impl<F> TreeDecoder<'_, F> {
    fn decode_tree<P: Default>(&mut self, work: &mut Vec<usize>) -> Result<Vec<TreeNode<f32, P>>, ForestError> where
        F: FnMut(bool, u32) -> Result<P, ForestError> {
        let (mut nodes, mut leaf_idx) = (vec![TreeNode::new()], 0u32);
        work.push(0);
        while let Some(idx) = work.pop() {
            match *self.tags.next().ok_or_else(malformed)? {
                0 => {
                    nodes[idx].value = (self.on_node)(true, leaf_idx)?;
                    leaf_idx += 1;
                }
                tag if tag & 1 != 0 && tag <= 7 => {
                    let (&feat, &cut) = (self.feats.next().ok_or_else(malformed)?, self.cuts.next().ok_or_else(malformed)?);
                    if feat as usize >= self.n_features { return Err(malformed()); }
                    if !cut.is_finite() { return Err(ForestError::new("saved forest contains a non-finite value")); }
                    let left = u32::try_from(nodes.len()).map_err(|_| malformed())?;
                    nodes[idx] = TreeNode::split(feat as usize, cut, (self.on_node)(false, 0)?, left, tag & 2 != 0, tag & 4 != 0).ok_or_else(malformed)?;
                    nodes.extend([TreeNode::new(), TreeNode::new()]);
                    work.extend([left as usize + 1, left as usize]);
                }
                _ => return Err(malformed()),
            }
        }
        Ok(nodes)
    }
}

fn decode_trees<P: Default>(
    saved: SavedTrees, n_trees: usize, n_features: usize, on_node: impl FnMut(bool, u32) -> Result<P, ForestError>
) -> Result<Vec<Vec<TreeNode<f32, P>>>, ForestError> {
    if n_trees == 0 { return Err(ForestError::new("saved forest contains no trees")); }
    let mut dec = TreeDecoder { tags: saved.tags.iter(), feats: saved.feats.iter(), cuts: saved.cuts.iter(), n_features, on_node };
    let (mut trees, mut work) = (Vec::with_capacity(n_trees.min(saved.tags.len())), Vec::new());
    for _ in 0..n_trees { trees.push(dec.decode_tree(&mut work)?); }
    if dec.tags.next().is_some() || dec.feats.next().is_some() || dec.cuts.next().is_some() { return Err(malformed()); }
    Ok(trees)
}

pub(crate) fn validate_labels(classes: &[SavedValue]) -> Result<(), ForestError> {
    if classes.iter().any(|v| matches!(v, SavedValue::Int(i) if i64::try_from(*i).is_err())) {
        return Err(ForestError::new("integer class labels must fit in signed 64-bit integers; pass larger identifiers as strings"));
    }
    Ok(())
}

impl<'a> ModelRef<'a> {
    pub fn validate(&self) -> Result<(), ForestError> {
        match self {
            Self::Regression { encoder, forest, .. } => {
                encoder.validate_loaded()?;
                if forest.n_features() != encoder.n_features() { return Err(ForestError::new("saved forest feature dimensions are inconsistent")); }
                Ok(())
            }
            Self::Classification { encoder, forest, classes, .. } => {
                encoder.validate_loaded()?;
                if forest.n_features() != encoder.n_features() { return Err(ForestError::new("saved classifier feature dimensions are inconsistent")); }
                if classes.len() != forest.n_classes() { return Err(ForestError::new("saved classifier class dimensions are inconsistent")); }
                validate_labels(classes)
            }
        }
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>, ForestError> {
        self.validate()?;
        let (n_trees, feature_importances, trees, payload) = match self {
            Self::Regression { forest, .. } => {
                let mut values = Vec::new();
                let trees = encode_trees(forest.fitted.trees.iter().map(|t| t.nodes.as_slice()), |_, n| values.push(n.value));
                (forest.n_trees(), forest.feature_importances(), trees, SavedPayload::Regression { values })
            }
            Self::Classification { forest, classes, .. } => {
                let (src, n_classes) = (&forest.fitted.trees, forest.n_classes());
                let (mut gaps, mut values, mut gap) = (Vec::new(), Vec::new(), 0u64);
                let trees = encode_trees(src.iter().map(|t| t.nodes.as_slice()), |ti, n| {
                    if !n.is_leaf() { return; }
                    let start = n.value as usize * n_classes;
                    for &p in &src[ti].probabilities[start..start + n_classes] {
                        if p != 0.0 {
                            gaps.push(gap);
                            values.push(p);
                            gap = 0;
                        } else { gap += 1; }
                    }
                });
                let payload = SavedPayload::Classification { multilabel: forest.is_multilabel(), classes: *classes, gaps, values };
                (forest.n_trees(), forest.feature_importances(), trees, payload)
            }
        };
        let file = SavedFile { writer_version: env!("CARGO_PKG_VERSION"), encoder: self.encoder(), parameters: self.parameters(), n_trees, feature_importances,
            trees, payload };
        let raw =
            bincode::serde::encode_to_vec(&file, bincode::config::standard()).map_err(|error| ForestError::new(format!("could not encode model: {error}")))?;
        let compressed = fbz::compress(&raw, fbz::EncodeFormat::Bzip2, fbz::EncodeOptions { level: Some(1), ..fbz::EncodeOptions::default() })
            .map_err(|error| ForestError::new(format!("could not compress model: {error}")))?;
        let mut bytes = Vec::with_capacity(MAGIC.len() + compressed.len());
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&compressed);
        Ok(bytes)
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

    pub fn encoder(&self) -> &'a Encoder { match self { Self::Regression { encoder, .. } | Self::Classification { encoder, .. } => encoder } }

    pub fn parameters(&self) -> &'a [(String, SavedValue)] {
        match self { Self::Regression { parameters, .. } | Self::Classification { parameters, .. } => parameters }
    }
}

impl SavedModel {
    pub fn regression(encoder: Encoder, forest: Forest, parameters: Vec<(String, SavedValue)>) -> Self { Self::Regression { encoder, forest, parameters } }

    pub fn classification(encoder: Encoder, forest: ClassifierForest, parameters: Vec<(String, SavedValue)>, classes: Vec<SavedValue>) -> Self {
        Self::Classification { encoder, forest, parameters, classes }
    }

    pub fn as_ref(&self) -> ModelRef<'_> {
        match self {
            Self::Regression { encoder, forest, parameters } => ModelRef::Regression { encoder, forest, parameters },
            Self::Classification { encoder, forest, parameters, classes } => ModelRef::Classification { encoder, forest, parameters, classes },
        }
    }

    pub fn validate(&self) -> Result<(), ForestError> { self.as_ref().validate() }

    pub fn to_bytes(&self) -> Result<Vec<u8>, ForestError> { self.as_ref().to_bytes() }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ForestError> {
        if !bytes.starts_with(MAGIC) { return Err(ForestError::new("unsupported or malformed FastForest model")); }
        let raw = fbz::decompress(&bytes[MAGIC.len()..], fbz::DecodeOptions::default())
            .map_err(|error| ForestError::new(format!("could not decompress model: {error}")))?;
        let (file, used): (SavedFile, usize) = bincode::serde::decode_from_slice(&raw, bincode::config::standard())
            .map_err(|error| ForestError::new(format!("could not decode model: {error}")))?;
        if used != raw.len() { return Err(ForestError::new("saved model contains trailing data")); }
        file.encoder.validate_loaded()?;
        let n_features = file.encoder.n_features();
        if file.feature_importances.len() != n_features { return Err(ForestError::new("saved forest feature dimensions are inconsistent")); }
        match file.payload {
            SavedPayload::Regression { values } => {
                let mut vals = values.into_iter();
                let trees = decode_trees::<f32>(file.trees, file.n_trees, n_features, |_, _| {
                    let val = vals.next().ok_or_else(malformed)?;
                    if !val.is_finite() { return Err(ForestError::new("saved forest contains a non-finite value")); }
                    Ok(val)
                })?;
                if vals.next().is_some() { return Err(malformed()); }
                let forest = Forest { fitted: FittedTrees::new(trees.into_iter().map(|nodes| Tree { nodes }), file.feature_importances, None) };
                Ok(Self::Regression { encoder: file.encoder, forest, parameters: file.parameters })
            }
            SavedPayload::Classification { multilabel, classes, gaps, values } => {
                let n_classes = classes.len();
                if n_classes < if multilabel { 1 } else { 2 } { return Err(ForestError::new("saved classifier dimensions are invalid")); }
                validate_labels(&classes)?;
                if gaps.len() != values.len() { return Err(malformed()); }
                let nodes_list = decode_trees::<u32>(file.trees, file.n_trees, n_features, |leaf, idx| Ok(if leaf { idx } else { 0 }))?;
                let mut trees: Vec<_> = nodes_list.into_iter().map(|nodes| {
                    let len = nodes.len().div_ceil(2).checked_mul(n_classes).ok_or_else(malformed)?;
                    Ok(ClassTree { nodes, probabilities: vec![0.0_f32; len], n_classes })
                }).collect::<Result<_, ForestError>>()?;
                let (mut t, mut off) = (0usize, 0usize);
                for (gap, val) in gaps.into_iter().zip(values) {
                    if !val.is_finite() { return Err(ForestError::new("saved classifier contains a non-finite value")); }
                    off = usize::try_from(gap).ok().and_then(|g| off.checked_add(g)).ok_or_else(malformed)?;
                    while t < trees.len() && off >= trees[t].probabilities.len() {
                        off -= trees[t].probabilities.len();
                        t += 1;
                    }
                    if t >= trees.len() { return Err(malformed()); }
                    trees[t].probabilities[off] = val;
                    off += 1;
                }
                let forest = ClassifierForest { fitted: FittedTrees::new(trees, file.feature_importances, None), n_classes, multilabel };
                Ok(Self::Classification { encoder: file.encoder, forest, parameters: file.parameters, classes })
            }
        }
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, ForestError> {
        let path = path.as_ref();
        let mut file = File::open(path).map_err(|error| ForestError::new(format!("could not open {:?}: {error}", path)))?;
        let mut bytes = Vec::new();
        file.read_to_end(&mut bytes).map_err(|error| ForestError::new(format!("could not read {:?}: {error}", path)))?;
        Self::from_bytes(&bytes)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), ForestError> { self.as_ref().save(path) }

    pub fn encoder(&self) -> &Encoder { self.as_ref().encoder() }

    pub fn parameters(&self) -> &[(String, SavedValue)] { self.as_ref().parameters() }
}
