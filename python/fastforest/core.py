import numpy as np,pyarrow as pa

from ._core import Forest as _Forest
from ._core import _defaults as _native_defaults
from ._core import _fit_plan,_load_model,_sample_indices
from ._core import __version__
from .preprocessing import ColumnInfo,_Encoder,_take_rows,_take_xy
from .sklearn import sklearn_hist_preprocessor,sklearn_preprocessor

_REG_DEFAULTS,_CLASS_DEFAULTS = _native_defaults(False),_native_defaults(True)

__all__ = ["FastForest", "FastForestClassifier", "load", "ColumnInfo", "Importance", "Explanation", "PartialDependence", "FeatureRelations", "FeatureDependence",
    "permutation_importance", "prediction_importance", "drop_column_importance", "partial_dependence", "feature_relations", "feature_dependence",
    "sklearn_preprocessor", "sklearn_hist_preprocessor", "__version__"]

def _target(y, *, regression=False):
    "Validate a one-dimensional target, converting regression values to contiguous float32."
    label_error = "integer class labels must fit in signed 64-bit integers; pass larger identifiers as strings"
    def _bad_int(seq): return any(isinstance(v, (int,np.integer)) and not -2**63 <= int(v) < 2**63 for v in seq)
    if not regression and isinstance(y, (list,tuple)) and _bad_int(y): raise ValueError(label_error)
    y = np.asarray(y)
    if y.ndim != 1: raise ValueError("y must be a one-dimensional array")
    if not regression:
        if y.dtype == np.uint64 and np.any(y >= 2**63) or y.dtype == object and _bad_int(y): raise ValueError(label_error)
        if _has_missing(y): raise ValueError("class labels cannot be missing")
        return y
    try: return np.ascontiguousarray(y, dtype=np.float32)
    except (TypeError,ValueError) as error: raise ValueError("y must be numeric") from error

def _has_missing(arr):
    kind = arr.dtype.kind
    if kind in "fc": return bool(np.isnan(arr).any())
    if kind in "mM": return bool(np.isnat(arr).any())
    return bool(np.equal(arr, None).any() or np.not_equal(arr, arr).any()) if kind == "O" else False

def _class_vector(y):
    "Map arbitrary class labels to contiguous native integer IDs."
    y = _target(y)
    try: classes,codes = np.unique(y, return_inverse=True)
    except TypeError as error: raise ValueError("class labels must be mutually comparable") from error
    if len(classes) < 2: raise ValueError("classification requires at least two classes")
    return classes,np.ascontiguousarray(codes, dtype=np.uint32)

def _is_multilabel(y):
    "Whether `y` is a two-dimensional table or array of binary labels."
    if isinstance(y, (pa.Table, pa.RecordBatch)) or getattr(y, "columns", None) is not None: return True
    if isinstance(y, (pa.Array, pa.ChunkedArray)): return False
    if (ndim := getattr(y, "ndim", None)) is not None: return ndim == 2
    if isinstance(y, (list, tuple)) and (not y or np.ndim(y[0]) == 0): return False
    return np.asarray(y).ndim == 2

def _multilabel_source(sub):
    "Extract `(labels, named, arr)` from an Arrow table, DataFrame, or array."
    if isinstance(sub, (pa.Table, pa.RecordBatch)):
        if any(col.null_count for col in sub.columns): raise ValueError("multi-label targets cannot be missing")
        arr = np.column_stack([col.to_numpy(zero_copy_only=False) for col in sub.columns]) if sub.num_columns else np.empty((len(sub), 0), dtype=np.uint8)
        return tuple(str(name) for name in sub.schema.names),True,arr
    if getattr(sub, "columns", None) is not None:
        if sub.isna().any().any(): raise ValueError("multi-label targets cannot be missing")
        return tuple(str(name) for name in sub.columns),True,sub.to_numpy()
    arr = np.asarray(sub)
    if arr.ndim != 2: raise ValueError("y must be a one- or two-dimensional array")
    return tuple(range(arr.shape[1])),False,arr

def _multilabel_matrix(y, expected_labels=None):
    "Validate and convert a two-dimensional binary target to contiguous uint8."
    labels,named,arr = _multilabel_source(y)
    if arr.shape[1] == 0: raise ValueError("multi-label classification requires at least one label")
    if named and len(set(labels)) != len(labels): raise ValueError("multi-label names must be unique")
    if expected_labels is not None:
        if len(labels) != len(expected_labels): raise ValueError(f"expected {len(expected_labels)} labels, got {len(labels)}")
        if named and labels != tuple(str(name) for name in expected_labels): raise ValueError("validation label columns must match training labels")
    return np.asarray(labels),_binary_codes(arr, "multi-label targets must be binary (0/1 or boolean)", "multi-label targets cannot be missing")

def _label_weights(spec, labels):
    "Resolve optional per-label split and tracking weights to a contiguous float32 vector."
    if spec is None: return None
    if isinstance(spec, dict):
        names,raw = [str(label) for label in labels],[1.]*len(labels)
        for key,value in spec.items():
            if isinstance(key, str) and key in names: idx = names.index(key)
            elif isinstance(key, (int, np.integer)) and not isinstance(key, bool) and 0 <= int(key) < len(names): idx = int(key)
            else: raise ValueError(f"unknown label_weights key {key!r}")
            raw[idx] = value
    else: raw = spec
    try: values = np.ascontiguousarray(raw, dtype=np.float32)
    except (TypeError,ValueError) as error: raise ValueError("label_weights must be finite and non-negative") from error
    if values.ndim != 1: raise ValueError(f"expected 1D label_weights, got {values.shape}")
    return values

def _estimated_sample_scale(y, seed):
    "Estimate the per-tree sample-budget multiplier from at most 1,000 targets."
    if _is_multilabel(y): return 1
    indices = np.asarray(_sample_indices(len(y), 1_000, seed, 1)) if len(y) > 1_000 else None
    sample = _target(_take_rows(y, indices))
    try: return max(1, len(np.unique(sample))-1)
    except TypeError: return 1

def _pool_indices(n_rows, pool_rows, seed):
    "Sorted pool selection: pool order carries nothing, and a sorted take is much faster."
    if pool_rows >= n_rows: return None
    return np.sort(np.asarray(_sample_indices(n_rows, pool_rows, seed, 2)))

class _TrainingPool:
    "Encode the selected rows once for all fits on this pool."
    def __init__(self, model, X, y, seed, plan=None, statistics=None):
        stats = model._stat_options()
        if statistics: stats.update(statistics)
        self.multilabel,self.label_weights = False,None
        self.classes,self.sample_scale = None,1
        if not isinstance(model, FastForestClassifier):
            self.target = _target(y, regression=True)
            fit_kw = dict(y=self.target)
        elif _is_multilabel(y):
            self.multilabel = True
            self.classes,self.target = _multilabel_matrix(y)
            self.label_weights = _label_weights(model.label_weights, self.classes)
            fit_kw = dict(y_multilabel=(self.target, self.label_weights))
        else:
            if model.label_weights is not None: raise ValueError("label_weights requires multi-label targets")
            self.classes,self.target = _class_vector(y)
            self.sample_scale = len(self.classes)-1
            fit_kw = dict(y_class=(self.target, len(self.classes)))
        self.plan = None if plan is None else plan(self.sample_scale)
        sample_rows = None if self.plan is None else self.plan[1]
        self.encoder = _Encoder(model.missing_values, model.date_columns, model.allow_new_missing, seed, stats, model.order, sample_rows)
        self.encoded = self.encoder.fit_transform(X, **fit_kw)
        self.tracking_rows = min(len(self.target), 40_000*self.sample_scale)

    def fit(self, configs, *, oob_rows=None, tracking=None):
        "Fit one native forest per configuration."
        if self.multilabel:
            return _Forest.fit_multilabel(self.encoded, self.target, configs,
                label_weights=self.label_weights, oob_rows=oob_rows, tracking=tracking)
        if self.classes is not None:
            return _Forest.fit_classification(self.encoded, self.target, len(self.classes), configs, oob_rows=oob_rows, tracking=tracking)
        return _Forest.fit(self.encoded, self.target, configs, oob_rows=oob_rows, tracking=tracking)

def _original_indices(pool_indices, local_indices):
    "Map fitted-pool rows back to the caller's original row positions."
    if local_indices is None: return None
    local_indices = np.asarray(local_indices)
    return local_indices if pool_indices is None else pool_indices[local_indices]

def _saved_parameters(model):
    excluded = {"missing_values", "date_columns", "label_weights"}
    return [(name,value) for name,value in _ForestFacade.get_params(model).items() if name not in excluded]

def load(path):
    "Load a portable `.ffm` regression or classification model."
    is_classifier,encoder,forest,params,classes = _load_model(str(path))
    params = dict(params)
    adapted = _Encoder.from_native(encoder)
    params.update(missing_values=adapted.markers, date_columns=None if encoder.auto_dates else adapted.date_columns.copy())
    if not is_classifier: return _finish_regression(FastForest(**params), adapted, forest, None)
    model = FastForestClassifier(**params)
    model.classes_ = np.asarray(classes)
    model.n_classes_ = len(model.classes_)
    return _finish_classifier(model, adapted, forest, None, None)

_STAT_PARAMS = ("target_statistics", "min_rows_per_level", "min_stat_agreement", "stat_components", "frequency", "natural_sort")

def _native_config(params, plan, seed, oob, multilabel):
    "Build the native fit-configuration dict from public parameters and a resolved `(n_trees, rows_per_tree, pool_rows, replacement)` plan."
    power = params.get("class_weight_power", _CLASS_DEFAULTS["class_weight_power"])
    if multilabel and power != _CLASS_DEFAULTS["class_weight_power"]:
        raise ValueError("class_weight_power applies only to single-target classification; use label_weights for multi-label")
    return dict(n_trees=plan[0], min_node_size=params["min_node_size"], bootstrap_fraction=params["bootstrap_fraction"],
        bootstrap_max=params["bootstrap_max"], sample_rows=plan[1], replacement=plan[3],
        max_node_samples=params["max_node_samples"], max_cuts=params.get("max_cuts", _REG_DEFAULTS["max_cuts"]),
        split_prior_rows=params.get("split_prior_rows", _REG_DEFAULTS["split_prior_rows"]),
        class_weight_power=power, cutoff_divisor=params["cutoff_divisor"], seed=seed, oob=oob,
        random_splitter=params["random_splitter"], max_features=params["max_features"],
        max_labels=params.get("max_labels", _CLASS_DEFAULTS["max_labels"]),
        multilabel_split=params.get("multilabel_split", _CLASS_DEFAULTS["multilabel_split"]))

def _finish_common(model, encoder, native, pool_indices):
    "Attach task-independent native results to a fitted estimator."
    model._encoder,model._model = encoder,native
    model.n_trees_ = native.n_trees
    model.n_features_in_ = len(encoder.names)
    model.feature_names_in_ = encoder.names
    model.date_columns_ = encoder.date_columns
    model.column_info_ = encoder.column_info
    model.feature_importances_ = encoder.aggregate(native.feature_importances)
    oob = native.oob
    oob_values,model.oob_counts_,local_oob = oob if oob is not None else (None, None, None)
    model.oob_indices_ = _original_indices(pool_indices, local_oob)
    structures = np.asarray(native.tree_structures, dtype=np.int64)
    model.tree_node_counts_,model.tree_leaf_counts_,model.tree_depths_ = structures.T
    return oob_values,local_oob

def _finish_regression(model, encoder, native, pool_indices):
    "Attach native regression results to a fitted public estimator."
    model.oob_prediction_,_ = _finish_common(model, encoder, native, pool_indices)
    return model

def _finish_classifier(model, encoder, native, pool_indices, target):
    "Attach native classification results to a fitted public estimator."
    model.oob_decision_function_,local_oob = _finish_common(model, encoder, native, pool_indices)
    model.multilabel_ = bool(native.is_multilabel)
    model.prediction_trees_per_batch_ = native.prediction_trees_per_batch
    model.oob_score_ = None
    if model.oob and target is not None:
        valid = model.oob_counts_ > 0
        if valid.any():
            if model.multilabel_:
                model.oob_score_ = _average_precision(target[np.asarray(local_oob)[valid]], model.oob_decision_function_[valid])
            else:
                model.oob_score_ = float(np.mean(
                    model.classes_[model.oob_decision_function_[valid].argmax(axis=1)] == model.classes_[target[np.asarray(local_oob)[valid]]]))
    return model

class _ForestFacade:
    _analysis_metric = "r2"

    def _init_params(self, params):
        self._param_names = tuple(k for k in params if k != "self")
        for k in self._param_names: setattr(self, k, params[k])
        self._model = None

    def fit(self, X, y):
        "Fit a forest to feature rows `X` and targets `y`."
        return self._fit(X, y, self.n_trees, self.seed)

    def _fit(self, X, y, trees, seed, grow=None):
        if len(X) != len(y): raise ValueError(f"X has {len(X)} rows but y has {len(y)} values")
        classifier = isinstance(self, FastForestClassifier)
        def plan(scale): return _fit_plan(len(X), trees, self.bootstrap_fraction, self.bootstrap_max, self.replacement, self.oob, scale, classifier)
        indices = _pool_indices(len(X), plan(_estimated_sample_scale(y, seed) if classifier else 1)[2], seed)
        pool = _TrainingPool(self, *_take_xy(X, y, indices), seed, plan)
        self.replacement_ = pool.plan[3]
        def fit_batch(seed, tracking=None):
            config = _native_config(_ForestFacade.get_params(self), pool.plan, seed, self.oob, pool.multilabel)
            return pool.fit([config], tracking=tracking)[0]
        native = grow(fit_batch, pool) if grow else fit_batch(seed)
        if not classifier: return _finish_regression(self, pool.encoder, native, indices)
        self.classes_,self.n_classes_ = pool.classes,len(pool.classes)
        return _finish_classifier(self, pool.encoder, native, indices, pool.target)

    def split_importance(self, feature_names=None):
        "Return fast split-gain importance; prefer permutation importance for reliable analysis."
        if self._model is None: raise RuntimeError(f"{type(self).__name__} must be fitted before importance analysis")
        names = tuple(str(name) for name in feature_names) if feature_names is not None else self.feature_names_in_
        values = np.asarray(self.feature_importances_)
        return Importance(names, values, np.zeros_like(values), np.nan, "split-gain")

    def feature_importance(self, X=None, y=None, method="permutation", **kwargs):
        "Measure feature importance by validation permutation, prediction movement, or split gain."
        if method == "split": return self.split_importance(kwargs.pop("feature_names", None))
        if method == "prediction":
            if X is None: raise ValueError("prediction importance requires X")
            if y is not None: raise ValueError("prediction importance does not take y")
            return prediction_importance(self, X, **kwargs)
        if method != "permutation": raise ValueError("method must be 'permutation', 'prediction', or 'split'")
        if X is None or y is None: raise ValueError("permutation importance requires X and y")
        return permutation_importance(self, X, y, **kwargs)

    def drop_column_importance(self, X_train, y_train, X_valid=None, y_valid=None, **kwargs):
        "Measure importance by refitting without each feature or feature group."
        if self._model is None: raise RuntimeError(f"{type(self).__name__} must be fitted before importance analysis")
        return drop_column_importance(self, X_train, y_train, X_valid, y_valid, **kwargs)

    def partial_dependence(self, X, features, **kwargs):
        "Compute partial dependence and ICE values for one or two features."
        if self._model is None: raise RuntimeError(f"{type(self).__name__} must be fitted before analysis")
        return partial_dependence(self, X, features, **kwargs)

    def _saved_classes(self): return []

    def save(self, path):
        "Save this fitted model and preprocessing schema to a portable `.ffm` file."
        if self._model is None: raise RuntimeError(f"{type(self).__name__} must be fitted before saving")
        self._model.save(str(path), self._encoder._native, _saved_parameters(self), self._saved_classes())

    def save_executable(self, output):
        "Build a standalone native executable containing this fitted model."
        if self._model is None: raise RuntimeError(f"{type(self).__name__} must be fitted before compilation")
        self._model.compile(str(output), self._encoder._native, _saved_parameters(self), self._saved_classes())

    def get_params(self):
        "Return constructor parameters."
        return {name:getattr(self, name) for name in self._param_names}

    def _stat_options(self): return {name:getattr(self, name) for name in _STAT_PARAMS}

    def __repr__(self):
        args = f"n_trees={self.n_trees}, min_node_size={self.min_node_size}"
        if self.seed is not None: args += f", seed={self.seed}"
        if self.oob: args += ", oob=True"
        return f"{type(self).__name__}({args})"

class FastForest(_ForestFacade):
    "A fast approximate-forest regressor."
    def __init__(self, n_trees=_REG_DEFAULTS["n_trees"], min_node_size=_REG_DEFAULTS["min_node_size"],
        bootstrap_fraction=_REG_DEFAULTS["bootstrap_fraction"], bootstrap_max=_REG_DEFAULTS["bootstrap_max"], replacement=None,
        max_node_samples=_REG_DEFAULTS["max_node_samples"], max_cuts=_REG_DEFAULTS["max_cuts"],
        split_prior_rows=_REG_DEFAULTS["split_prior_rows"], cutoff_divisor=_REG_DEFAULTS["cutoff_divisor"],
        random_splitter=_REG_DEFAULTS["random_splitter"], max_features=_REG_DEFAULTS["max_features"], seed=_REG_DEFAULTS["seed"],
        oob=_REG_DEFAULTS["oob"], missing_values=None, date_columns=None, allow_new_missing=_REG_DEFAULTS["allow_new_missing"],
        target_statistics=_REG_DEFAULTS["target_statistics"], min_rows_per_level=_REG_DEFAULTS["min_rows_per_level"],
        min_stat_agreement=_REG_DEFAULTS["min_stat_agreement"], stat_components=_REG_DEFAULTS["stat_components"],
        frequency=_REG_DEFAULTS["frequency"], natural_sort=_REG_DEFAULTS["natural_sort"], order=None):
        self._init_params(locals())

    def predict(self, X):
        "Predict regression targets for feature rows `X`."
        if self._model is None: raise RuntimeError("FastForest must be fitted before prediction")
        return self._encoder.predict(self._model, X)

    def predict_file(self, input, output, batch_size=65_536):
        "Stream predictions from `input` to `output` with bounded memory."
        if self._model is None: raise RuntimeError("FastForest must be fitted before prediction")
        self._model.predict_file(self._encoder._native, str(input), str(output), batch_size)

    def predict_trees(self, X):
        "Return one prediction per `(row, tree)`."
        if self._model is None: raise RuntimeError("FastForest must be fitted before prediction")
        return self._model.predict_trees(self._encoder.transform(X))

    def predict_std(self, X):
        "Return the standard deviation of the trees' predictions for each row."
        return self.predict_trees(X).std(axis=1)

    def explain(self, X, feature_names=None):
        "Decompose predictions into the forest bias and additive feature contributions."
        if self._model is None: raise RuntimeError("FastForest must be fitted before explanation")
        native = self._encoder.transform(X)
        prediction,bias,contributions = self._model.explain(native)
        contributions = self._encoder.aggregate(contributions)
        values = self._encoder.display(X)
        names = tuple(str(name) for name in feature_names) if feature_names is not None else self.feature_names_in_
        if len(names) != self.n_features_in_: raise ValueError("feature_names must have one name per column")
        return Explanation(prediction, bias, contributions, values, names)

class FastForestClassifier(_ForestFacade):
    "A fast multiclass and multi-label approximate-forest classifier."
    @property
    def _analysis_metric(self): return "average_precision" if getattr(self, "multilabel_", False) else "accuracy"

    def __init__(self, n_trees=_CLASS_DEFAULTS["n_trees"], min_node_size=_CLASS_DEFAULTS["min_node_size"],
        bootstrap_fraction=_CLASS_DEFAULTS["bootstrap_fraction"], bootstrap_max=_CLASS_DEFAULTS["bootstrap_max"], replacement=None,
        max_node_samples=_CLASS_DEFAULTS["max_node_samples"], max_cuts=_CLASS_DEFAULTS["max_cuts"],
        class_weight_power=_CLASS_DEFAULTS["class_weight_power"], max_labels=_CLASS_DEFAULTS["max_labels"],
        multilabel_split=_CLASS_DEFAULTS["multilabel_split"], label_weights=None, cutoff_divisor=_CLASS_DEFAULTS["cutoff_divisor"],
        random_splitter=_CLASS_DEFAULTS["random_splitter"], max_features=_CLASS_DEFAULTS["max_features"], seed=_CLASS_DEFAULTS["seed"],
        oob=_CLASS_DEFAULTS["oob"], missing_values=None, date_columns=None, allow_new_missing=_CLASS_DEFAULTS["allow_new_missing"],
        target_statistics=_CLASS_DEFAULTS["target_statistics"], min_rows_per_level=_CLASS_DEFAULTS["min_rows_per_level"],
        min_stat_agreement=_CLASS_DEFAULTS["min_stat_agreement"], stat_components=_CLASS_DEFAULTS["stat_components"], frequency=_CLASS_DEFAULTS["frequency"],
        natural_sort=_CLASS_DEFAULTS["natural_sort"], order=None):
        self._init_params(locals())

    def predict_proba(self, X):
        "Return one probability per `(row, class)`, ordered as `classes_`."
        if self._model is None: raise RuntimeError("FastForestClassifier must be fitted before prediction")
        return self._encoder.predict(self._model, X, proba=True)

    def predict(self, X):
        "Predict class labels or multi-label binary indicators for feature rows `X`."
        if self._model is None: raise RuntimeError("FastForestClassifier must be fitted before prediction")
        if self.multilabel_: return (self.predict_proba(X) >= .5).astype(np.uint8)
        return self.classes_[self._encoder.predict(self._model, X)]

    def _saved_classes(self): return self.classes_.tolist()

    def predict_file(self, input, output, batch_size=65_536, proba=False):
        "Stream class predictions or probabilities with bounded memory."
        if self._model is None: raise RuntimeError("FastForestClassifier must be fitted before prediction")
        self._model.predict_file(self._encoder._native, str(input), str(output), batch_size, proba, self._saved_classes())

from .analysis import (Explanation, FeatureDependence, FeatureRelations, Importance, PartialDependence,
    _average_precision, _binary_codes, drop_column_importance, feature_dependence, feature_relations, partial_dependence, permutation_importance,
    prediction_importance)
