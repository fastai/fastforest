"Automatic sample and forest sizing for fastforest."

import numpy as np

from .core import FastForest,FastForestClassifier,_TrainingPool,_estimated_sample_scale,_sample_indices,_REG_DEFAULTS,_CLASS_DEFAULTS
from .preprocessing import _take_rows
from .tools import _level_text,_oob_loss,validate

__all__ = ["AutoForest", "AutoForestClassifier"]

_BOOTSTRAP_LEVELS = (320_000,480_000)
_NODE_LEVELS = (640,1_280)
_GROW_NODE_LEVELS = (640,1_280,1_920)
_FEATURE_LEVELS = (.8,1.)
_SIZING_MIN_IMPROVEMENT = .01
_MIN_TRACKING_ROWS = 500

def _seed(value):
    return int(np.random.default_rng().integers(0, 2**63)) if value is None else int(value)

def _loss(task, forest, target, weights):
    valid = np.asarray(forest.oob_counts) > 0
    if not valid.any(): raise RuntimeError("the forest produced no OOB predictions")
    return _oob_loss(task, forest, target, valid, weights)

def _improvement(baseline, loss): return (baseline-loss)/baseline if baseline else 0.

def _chosen_level(requested, losses, baseline):
    "Convert noisy cumulative evidence into the furthest justified level."
    chosen = 0
    for level,loss in enumerate(losses.values(), 1):
        improvement = _improvement(baseline, loss)
        chosen = max(chosen, min(level, int(np.floor(improvement/_SIZING_MIN_IMPROVEMENT+1e-12))))
    return (requested,*losses)[chosen]

class _Auto:
    def __init__(self, autogrow=False, tree_batch_size=32, min_improvement=.01, keep_last_batch=False, max_trees=512, **kwargs):
        if "n_trees" in kwargs or "oob" in kwargs: raise TypeError(f"{type(self).__name__} controls n_trees and oob")
        if kwargs.get("detrend"): raise TypeError(f"{type(self).__name__} does not support detrend yet")
        super().__init__(n_trees=None, oob=autogrow, **kwargs)
        if tree_batch_size<1: raise ValueError("tree_batch_size must be positive")
        if not 0<min_improvement<1: raise ValueError("min_improvement must be in (0, 1)")
        if max_trees<tree_batch_size or max_trees%tree_batch_size: raise ValueError("max_trees must be a multiple of tree_batch_size")
        self.autogrow,self.tree_batch_size,self.min_improvement = autogrow,tree_batch_size,min_improvement
        self.keep_last_batch,self.max_trees = keep_last_batch,max_trees
        self._requested = dict(bootstrap_max=self.bootstrap_max, max_node_samples=self.max_node_samples,
            max_features=self.max_features, target_statistics=self.target_statistics)

    def get_params(self):
        params = super().get_params()
        params.pop("n_trees"),params.pop("oob")
        return params | dict(autogrow=self.autogrow, tree_batch_size=self.tree_batch_size, min_improvement=self.min_improvement,
            keep_last_batch=self.keep_last_batch, max_trees=self.max_trees)

    def __repr__(self): return f"{type(self).__name__}(autogrow={self.autogrow})"

    def _keeps_statistics(self, X, y):
        "Fit the encoder on a bounded sample: does any column keep a target statistic?"
        rows = min(len(X), 50_000)
        indices = np.sort(_sample_indices(len(X), rows, self.seed_, 6)) if rows < len(X) else None
        encoder = _TrainingPool(self, X, y, indices, self.seed_, rows).encoder
        return any(kind == "stat" for column in encoder.columns for kind,_ in column.encoded)

    def _size_samples(self, X, y, sample_scale):
        for name,value in self._requested.items(): setattr(self, name, value)
        inactive = dict(active=False, **self._requested, changes={}, results=())
        if self.bootstrap_max is None:
            self.sizing_ = inactive | dict(threshold=None)
            return
        threshold = int(1.8*self.bootstrap_max)*sample_scale
        tracking_rows = min(40_000*sample_scale, len(X)//5)
        row_sizing = len(X)>threshold
        stats_candidate = tracking_rows >= _MIN_TRACKING_ROWS and self.order is None and self.target_statistics and self._keeps_statistics(X, y)
        if not row_sizing and not stats_candidate:
            self.sizing_ = inactive | dict(threshold=threshold)
            return
        cap = len(X)//sample_scale
        bootstrap_rungs = tuple(value for value in _BOOTSTRAP_LEVELS if self.bootstrap_max<value<=cap) if row_sizing else ()
        if bootstrap_rungs and stats_candidate: bootstrap_rungs = bootstrap_rungs[:-1]
        node_levels = _GROW_NODE_LEVELS if self.autogrow else _NODE_LEVELS
        defaults = _CLASS_DEFAULTS if isinstance(self, FastForestClassifier) else _REG_DEFAULTS
        feature_base = defaults["capped_sqrt_fraction"] if self.max_features == "capped_sqrt" else self.max_features
        levels = dict(target_statistics=[False] if stats_candidate else [], bootstrap_max=bootstrap_rungs,
            max_node_samples=[v for v in node_levels if v > self.max_node_samples],
            max_features=[v for v in _FEATURE_LEVELS if v > feature_base] if isinstance(feature_base, float) else [])
        params = super().get_params()
        configs = [("defaults", {}, params)]
        if not row_sizing: params = params | {"target_statistics":False}
        for name,values in levels.items():
            for value in values:
                change = {name:value}
                configs.append((f"{name}={_level_text(value)}", change, params|change))
        tracking = np.sort(_sample_indices(len(X), tracking_rows, self.seed_, 5))
        rest = np.delete(np.arange(len(X)), tracking)
        report = validate(self, _take_rows(X, rest), _take_rows(y, rest), _take_rows(X, tracking), _take_rows(y, tracking),
            configs, seed=self.seed_, trees=8, allow_unseen_classes=True, score_train=False)
        baseline = report.results[0].validation_loss
        losses = {name:{} for name in levels}
        for result in report.results[1:]:
            (name,value), = result.changes.items()
            losses[name][value] = result.validation_loss
        stats_losses = losses.pop("target_statistics")
        if stats_candidate:
            off_loss = stats_losses[False]
            stats_losses = {True:baseline, False:off_loss}
            if _improvement(baseline, off_loss) >= _SIZING_MIN_IMPROVEMENT: self.target_statistics = False
        rung_baseline = baseline if row_sizing else stats_losses[False]
        for name,trials in losses.items(): setattr(self, name, _chosen_level(self._requested[name], trials, rung_baseline))
        current = {name:getattr(self, name) for name in self._requested}
        changes = {name:value for name,value in current.items() if value != self._requested[name]}
        self.sizing_ = dict(active=True, threshold=threshold, tracking_rows=tracking_rows, baseline_loss=baseline,
            changes=changes, bootstrap_losses=losses["bootstrap_max"], node_losses=losses["max_node_samples"], feature_losses=losses["max_features"],
            stats_losses=stats_losses, seconds=report.batch_seconds, **current)

    def fit(self, X, y):
        "Size samples and fit an approximate forest."
        self.seed_ = _seed(self.seed)
        self._size_samples(X, y, _estimated_sample_scale(y, self.seed_) if isinstance(self, FastForestClassifier) else 1)
        if self.autogrow: return self._fit(X, y, self.tree_batch_size, self.seed_, self._grow)
        self.tree_history_ = ()
        return self._fit(X, y, None, self.seed_)

    def _grow(self, fit, target, sample_scale, label_weights):
        task = "classification" if isinstance(self, FastForestClassifier) else "regression"
        rng = np.random.default_rng(self.seed_)
        tracking_rows = min(len(target),40_000*sample_scale)
        tracking = np.asarray(_sample_indices(len(target), tracking_rows, self.seed_, 4))
        def fit_batch(): return fit(int(rng.integers(0,2**63)), tracking)
        forest = fit_batch()
        loss = _loss(task, forest, target, label_weights)
        self.tree_history_ = [dict(trees=self.tree_batch_size, loss=loss, improvement=None, accepted=True)]
        while loss > 0 and forest.n_trees+self.tree_batch_size<=self.max_trees:
            batch = fit_batch()
            combined = forest.combined(batch)
            new_loss = _loss(task, combined, target, label_weights)
            improvement = _improvement(loss, new_loss)
            accepted = improvement>=self.min_improvement
            self.tree_history_.append(dict(trees=combined.n_trees, loss=new_loss, improvement=improvement, accepted=accepted))
            if not accepted:
                if self.keep_last_batch: forest,loss = combined,new_loss
                break
            forest,loss = combined,new_loss
        return forest


class AutoForest(_Auto, FastForest):
    "A regressor that automatically sizes samples and optionally grows the forest."

class AutoForestClassifier(_Auto, FastForestClassifier):
    "A classifier that automatically sizes samples and optionally grows the forest."
