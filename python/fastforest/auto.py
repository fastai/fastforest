"Automatic sample and forest sizing for fastforest."

import numpy as np

from .core import (FastForest,FastForestClassifier,_ClassifierForest,_Encoder,_Forest,_class_vector,
    _estimated_outputs,_finish_classifier,_finish_regression,_fit_plan,_fit_pool,_native_config,
    _resolve_replacement,_sample_indices,_take_rows,_vector)
from .tools import _level_text,_oob_loss,validate

__all__ = ["AutoForest", "AutoForestClassifier"]

_BOOTSTRAP_LEVELS = (320_000,480_000)
_NODE_LEVELS = (640,1_280)
_GROW_NODE_LEVELS = (640,1_280,1_920)
_FEATURE_LEVELS = (.8,1.)
_SIZING_MIN_IMPROVEMENT = .01

def _seed(value):
    return int(np.random.default_rng().integers(0, 2**63)) if value is None else int(value)

def _loss(task, forest, target):
    valid = np.asarray(forest.oob_counts) > 0
    if not valid.any(): raise RuntimeError("the forest produced no OOB predictions")
    return _oob_loss(task, forest, target, valid)

def _chosen_level(results, name, values, baseline_loss, min_improvement):
    "Convert noisy cumulative evidence into the furthest justified level."
    chosen = 0
    losses = {}
    for level,value in enumerate(values[1:], 1):
        result = next(result for result in results if result.changes == {name:value})
        losses[value] = result.validation_loss
        improvement = max(0., (baseline_loss-result.validation_loss)/baseline_loss)
        chosen = max(chosen, min(level, int(np.floor(improvement/min_improvement+1e-12))))
    return values[chosen],losses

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

    def _keeps_statistics(self, X, y, task, fit_seed):
        "Fit the encoder on a bounded sample: does any column keep a target statistic?"
        rows = min(len(X), 50_000)
        indices = np.sort(np.asarray(_sample_indices(len(X), rows, fit_seed, 6))) if rows < len(X) else None
        if task == "classification":
            classes,target = _class_vector(y, indices)
            targets = dict(y_class=(target, len(classes)))
        else: targets = dict(y=_vector(y, indices=indices))
        encoder = _Encoder(self.missing_values, self.date_columns, self.allow_new_missing, fit_seed, self._stat_options(), self.order, rows)
        encoder.fit_transform(X, indices, **targets)
        return any(kind == "stat" for column in encoder.columns for kind,_ in column.encoded)

    def _size_samples(self, X, y, task, outputs, fit_seed):
        for name,value in self._requested.items(): setattr(self, name, value)
        inactive = dict(active=False, **self._requested, changes={}, results=())
        if self.bootstrap_max is None:
            self.sizing_ = inactive | dict(threshold=None)
            return
        threshold = int(1.8*self.bootstrap_max)*outputs
        row_sizing = len(X)>threshold
        stats_candidate = self.order is None and self.target_statistics and self._keeps_statistics(X, y, task, fit_seed)
        if not row_sizing and not stats_candidate:
            self.sizing_ = inactive | dict(threshold=threshold)
            return
        cap = max(self.bootstrap_max, len(X)//outputs)
        bootstrap_rungs = tuple(value for value in _BOOTSTRAP_LEVELS if self.bootstrap_max<value<=cap) if row_sizing else ()
        if bootstrap_rungs and stats_candidate: bootstrap_rungs = bootstrap_rungs[:-1]
        node_levels = _GROW_NODE_LEVELS if self.autogrow else _NODE_LEVELS
        bootstrap = (self.bootstrap_max,)+bootstrap_rungs
        nodes = (self.max_node_samples,)+tuple(value for value in node_levels if value>self.max_node_samples)
        features = (self.max_features,)+(tuple(value for value in _FEATURE_LEVELS if value>self.max_features)
            if isinstance(self.max_features, float) else ())
        params = super().get_params()
        base = FastForestClassifier(**params) if task=="classification" else FastForest(**params)
        regime = {} if row_sizing else {"target_statistics":False}
        configs = [("defaults", {}, dict(params))]
        if stats_candidate: configs.append(("target_statistics=false", {"target_statistics":False}, params|{"target_statistics":False}))
        for name,values in (("bootstrap_max",bootstrap), ("max_node_samples",nodes), ("max_features",features)):
            configs += [(f"{name}={_level_text(value)}", {name:value}, params|regime|{name:value}) for value in values[1:]]
        tracking_rows = min(40_000*outputs, len(X)//5)
        tracking = np.sort(np.asarray(_sample_indices(len(X), tracking_rows, fit_seed, 5)))
        rest = np.setdiff1d(np.arange(len(X)), tracking)
        report = validate(base, _take_rows(X, rest), _take_rows(y, rest), _take_rows(X, tracking), _take_rows(y, tracking),
            configs, seed=fit_seed, trees=8, allow_unseen_classes=True)
        baseline = report.results[0].validation_loss
        stats_losses = {}
        rung_baseline = baseline
        if stats_candidate:
            off_loss = next(result.validation_loss for result in report.results if result.changes == {"target_statistics":False})
            stats_losses = {True:baseline, False:off_loss}
            if (baseline-off_loss)/baseline >= _SIZING_MIN_IMPROVEMENT: self.target_statistics = False
            if not row_sizing: rung_baseline = off_loss
        self.bootstrap_max,bootstrap_losses = _chosen_level(report.results, "bootstrap_max", bootstrap, baseline, _SIZING_MIN_IMPROVEMENT)
        self.max_node_samples,node_losses = _chosen_level(report.results, "max_node_samples", nodes, rung_baseline, _SIZING_MIN_IMPROVEMENT)
        self.max_features,feature_losses = _chosen_level(report.results, "max_features", features, rung_baseline, _SIZING_MIN_IMPROVEMENT)
        current = {name:getattr(self, name) for name in self._requested}
        changes = {name:value for name,value in current.items() if value != self._requested[name]}
        self.sizing_ = dict(active=True, threshold=threshold, tracking_rows=tracking_rows, baseline_loss=baseline,
            changes=changes, bootstrap_losses=bootstrap_losses, node_losses=node_losses, feature_losses=feature_losses,
            stats_losses=stats_losses, seconds=report.batch_seconds, **current)

    def fit(self, X, y):
        "Size samples and fit an approximate forest."
        self.seed_ = _seed(self.seed)
        classifier = isinstance(self, FastForestClassifier)
        task = "classification" if classifier else "regression"
        outputs = _estimated_outputs(y, self.seed_) if classifier else 1
        self._size_samples(X, y, task, outputs, self.seed_)
        replacement = _resolve_replacement(self.replacement, len(X), classification=classifier)
        trees = self.tree_batch_size if self.autogrow else None
        n_rows,_,sample_rows,indices = _fit_pool(X, y, trees, self.bootstrap_fraction,
            self.bootstrap_max, replacement, self.autogrow, self.seed_, classification=classifier)
        encoder = _Encoder(self.missing_values, self.date_columns, self.allow_new_missing, self.seed_, self._stat_options(), self.order, sample_rows)
        if classifier:
            self.classes_,target = _class_vector(y, indices)
            self.n_classes_ = len(self.classes_)
            outputs = max(1,self.n_classes_-1)
            encoded = encoder.fit_transform(X, indices, y_class=(target, self.n_classes_))
        else:
            target = _vector(y, indices=indices)
            encoded = encoder.fit_transform(X, indices, y=target)
        self.replacement_ = replacement
        plan = _fit_plan(n_rows, trees, self.bootstrap_fraction, self.bootstrap_max, replacement, self.autogrow, outputs)

        def fit_batch(seed, tracking=None):
            config = _native_config(self.get_params(), replacement, plan, len(target), seed, self.autogrow)
            if classifier: return _ClassifierForest.fit(encoded, target, self.n_classes_, encoder.fit_layout, config, tracking)
            return _Forest.fit(encoded, target, encoder.fit_layout, config, tracking, None)

        if self.autogrow: native = self._grow(fit_batch, task, target, outputs)
        else:
            self.tree_history_ = ()
            native = fit_batch(self.seed_)
        if classifier: return _finish_classifier(self, encoder, native, indices, target)
        return _finish_regression(self, encoder, native, indices)

    def _grow(self, fit, task, target, outputs):
        rng = np.random.default_rng(self.seed_)
        tracking_rows = min(len(target),40_000*outputs)
        tracking = np.asarray(_sample_indices(len(target), tracking_rows, self.seed_, 4))
        def fit_batch(): return fit(int(rng.integers(0,2**63)), tracking)
        forest = fit_batch()
        loss = _loss(task, forest, target)
        self.tree_history_ = [dict(trees=self.tree_batch_size, loss=loss, improvement=None, accepted=True)]
        while forest.n_trees+self.tree_batch_size<=self.max_trees:
            batch = fit_batch()
            combined = forest.combined(batch)
            new_loss = _loss(task, combined, target)
            improvement = (loss-new_loss)/loss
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
