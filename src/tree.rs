use serde::{Deserialize, Serialize};

use crate::projection::TrainingData;

pub(crate) const LEAF_COL: u32 = u32::MAX;
pub(crate) const EQUALITY_BIT: u32 = 1 << 31;
pub(crate) const MISSING_RIGHT_BIT: u32 = 1 << 30;
pub(crate) const FEATURE_MASK: u32 = MISSING_RIGHT_BIT - 1;

#[derive(Clone, Copy, Debug)]
pub(crate) struct Branch { pub(crate) cut_col: usize, pub(crate) cut_val: u32, pub(crate) equality: bool, pub(crate) missing_right: bool, pub(crate) gain: f32 }

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub(crate) struct TreeNode<C, P> { pub(crate) cut_val: C, pub(crate) value: P, pub(crate) child: u32, pub(crate) cut_col: u32 }

impl<C: Default, P: Default> TreeNode<C, P> { pub(crate) fn new() -> Self { Self { cut_val: C::default(), value: P::default(), child: 0, cut_col: LEAF_COL } } }

impl<C, P> TreeNode<C, P> {
    pub(crate) fn is_leaf(&self) -> bool { self.cut_col == LEAF_COL }
    pub(crate) fn equality(&self) -> bool { !self.is_leaf() && self.cut_col & EQUALITY_BIT != 0 }
    pub(crate) fn missing_right(&self) -> bool { !self.is_leaf() && self.cut_col & MISSING_RIGHT_BIT != 0 }
    pub(crate) fn feature(&self) -> usize { (self.cut_col & FEATURE_MASK) as usize }
}

fn leaf_value<C: Copy + PartialEq, P: Copy>(
    nodes: &[TreeNode<C, P>], value: impl Fn(usize) -> C, missing: impl Fn(usize, C) -> bool, ordered_right: impl Fn(C, C) -> bool) -> P {
    let mut node_idx = 0;
    loop {
        let node = &nodes[node_idx];
        if node.is_leaf() { return node.value; }
        let observed = value(node.feature());
        let go_right = usize::from(if missing(node.feature(), observed) { node.missing_right() }
        else if node.equality() { observed != node.cut_val }
        else { ordered_right(observed, node.cut_val) });
        node_idx = node.child as usize + go_right;
    }
}

/// The value of the leaf that a row of native feature values reaches.
pub(crate) fn native_leaf<P: Copy>(nodes: &[TreeNode<f32, P>], value: impl Fn(usize) -> f32) -> P {
    leaf_value(nodes, value, |_, observed| observed.is_nan(), |observed, cutoff| observed > cutoff)
}

/// The value of the leaf that a training row reaches.
pub(crate) fn training_leaf<P: Copy>(nodes: &[TreeNode<u32, P>], x: TrainingData<'_>, row: usize) -> P {
    let missing = |feature: usize, observed| observed == x.features[feature].missing;
    leaf_value(nodes, |feature| x.value(row, feature), missing, |observed, cutoff| observed >= cutoff)
}

pub(crate) fn structure<C, P>(nodes: &[TreeNode<C, P>]) -> (usize, usize, usize) {
    let mut leaves = 0;
    let mut depth = 0;
    let mut stack = vec![(0, 0)];
    while let Some((index, node_depth)) = stack.pop() {
        let node = &nodes[index];
        depth = depth.max(node_depth);
        if node.is_leaf() { leaves += 1 } else {
            stack.push((node.child as usize, node_depth + 1));
            stack.push((node.child as usize + 1, node_depth + 1));
        }
    }
    (nodes.len(), leaves, depth)
}

/// Replace each rank cutoff with the greatest native value on its left, or for equality with the value itself.
pub(crate) fn native_nodes<P>(nodes: Vec<TreeNode<u32, P>>, x: TrainingData<'_>) -> Vec<TreeNode<f32, P>> {
    nodes.into_iter().map(|node| {
        let cut_val = if node.is_leaf() { 0.0 } else { x.cutoff(node.feature(), node.cut_val + u32::from(node.equality())) };
        TreeNode { cut_val, value: node.value, child: node.child, cut_col: node.cut_col }
    }).collect()
}

/// Move the rows that `branch` sends left to the front, and return their number.
fn partition(x: TrainingData<'_>, rows: &mut [u32], branch: &Branch) -> usize {
    let missing = x.features[branch.cut_col].missing;
    let (mut left, mut right) = (0, rows.len());
    while left < right {
        let value = x.value(rows[left] as usize, branch.cut_col);
        if if value == missing { !branch.missing_right }
        else if branch.equality { value == branch.cut_val }
        else { value < branch.cut_val } { left += 1; } else {
            right -= 1;
            rows.swap(left, right);
        }
    }
    left
}

/// Grow a tree over `rows`, returning its nodes and the gain of each feature. `visit` sets a node's value and picks its branch, or None for a leaf.
pub(crate) fn grow_tree<P: Default>(
    x: TrainingData<'_>, rows: &mut [u32], mut visit: impl FnMut(&[u32], &mut P) -> Option<Branch>) -> (Vec<TreeNode<u32, P>>, Vec<f32>) {
    let mut nodes = vec![TreeNode::new()];
    let mut importance = vec![0.0; x.features.len()];
    let mut work = vec![(0, 0, rows.len())];
    while let Some((index, start, end)) = work.pop() {
        let node: &mut TreeNode<u32, P> = &mut nodes[index];
        let Some(branch) = visit(&rows[start..end], &mut node.value) else { continue };
        importance[branch.cut_col] += branch.gain * (end - start) as f32;
        let middle = start + partition(x, &mut rows[start..end], &branch);
        debug_assert!(start < middle && middle < end);
        let equality = if branch.equality { EQUALITY_BIT } else { 0 };
        let missing_right = if branch.missing_right { MISSING_RIGHT_BIT } else { 0 };
        node.cut_col = u32::try_from(branch.cut_col).expect("matrix has too many columns") | equality | missing_right;
        node.cut_val = branch.cut_val;
        let left = nodes.len();
        nodes[index].child = u32::try_from(left).expect("tree has too many nodes");
        nodes.extend([TreeNode::new(), TreeNode::new()]);
        work.extend([(left + 1, middle, end), (left, start, middle)]);
    }
    (nodes, importance)
}

const _: () = assert!(std::mem::size_of::<TreeNode<f32, f32>>() == 16);
const _: () = assert!(std::mem::size_of::<TreeNode<u32, f32>>() == 16);
const _: () = assert!(std::mem::size_of::<TreeNode<f32, u32>>() == 16);
const _: () = assert!(std::mem::size_of::<TreeNode<u32, u32>>() == 16);
