from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pyarrow as pa,pyarrow.compute as pc

from .preprocessing import _arrow_batch,_column_index,_date_columns,_markers,_missing_mask,_take_rows,_values

def _names(names, feature_names):
    if feature_names is None: return names
    size = len(names)
    names = tuple(map(str,feature_names))
    if len(names) != size: raise ValueError("feature_names must have one name per column")
    if len(set(names)) != len(names): raise ValueError("feature_names must be unique")
    return names

def _data(X, feature_names, model=None):
    batch,names = _arrow_batch(X, model._encoder.input_names if hasattr(model, "_encoder") else None)
    return _values(batch),_names(names, feature_names)

def _indices(features, names):
    if isinstance(features, (str, int, np.integer)): features = [features]
    return tuple(_column_index(feature, names, "feature") for feature in features)

def _groups(features, names):
    if features is None: return list(names),[(i,) for i in range(len(names))]
    if isinstance(features, dict): labels,items = list(features),list(features.values())
    else:
        if isinstance(features, (str, int, np.integer)): features = [features]
        labels,items = [],features
    groups = []
    for item in items:
        idx = _indices(item, names)
        if not idx: raise ValueError("feature groups cannot be empty")
        groups.append(idx)
        if not isinstance(features, dict): labels.append(" + ".join(names[i] for i in idx))
    return [str(label) for label in labels],groups

def _sample(X, n_samples, seed, y=None):
    if y is not None and len(X) != len(y): raise ValueError("X and y must contain the same number of rows")
    if n_samples is None or n_samples < 0 or n_samples >= len(X): return (X,y) if y is not None else X
    idx = np.random.default_rng(seed).choice(len(X), n_samples, replace=False)
    return (_take_rows(X, idx),_take_rows(y, idx)) if y is not None else _take_rows(X, idx)

def _r2(y, prediction):
    residual = np.square(y-prediction).sum()
    total = np.square(y-y.mean()).sum()
    return 1-residual/total if total else np.nan

def _binary_ap(y, score):
    pos = int(np.count_nonzero(y))
    if pos == 0 or pos == len(y): return np.nan
    order = np.argsort(-score, kind="mergesort")
    y_sorted,s_sorted = y[order],score[order]
    ends = np.append(np.flatnonzero(np.diff(s_sorted)), len(y_sorted)-1)
    tps = np.cumsum(y_sorted, dtype=np.float64)[ends]
    prev = np.empty_like(tps)
    prev[0],prev[1:] = 0.,tps[:-1]
    return float(np.sum((tps-prev)*(tps/(ends+1)))/pos)

def _binary_targets(y):
    err = ValueError("average_precision requires binary or multi-label targets")
    if y.dtype.kind == "b": return y.astype(np.uint8, copy=False)
    if y.dtype.kind in "iu":
        if y.size and (y.min() < 0 or y.max() > 1): raise err
        return y.astype(np.uint8, copy=False)
    if y.dtype.kind == "O":
        if not all(isinstance(v, (bool, np.bool_, int, np.integer, float, np.floating)) for v in y.ravel()): raise err
        y = np.asarray(y, dtype=np.float64)
    if y.dtype.kind == "f":
        if np.isnan(y).any() or np.any((y != 0) & (y != 1)): raise err
        return y.astype(np.uint8, copy=False)
    raise err

def _average_precision(y, proba):
    y,proba = _binary_targets(np.asarray(y)),np.asarray(proba, dtype=np.float64)
    if y.ndim == 1:
        if proba.ndim == 2 and proba.shape == (len(y), 2): return _binary_ap(y, proba[:,1])
        if proba.ndim == 1 and len(proba) == len(y): return _binary_ap(y, proba)
        raise ValueError("average_precision requires binary or multi-label targets")
    if y.ndim == 2 and proba.shape == y.shape:
        valid = [v for j in range(y.shape[1]) if not np.isnan(v := _binary_ap(y[:,j], proba[:,j]))]
        return float(np.mean(valid)) if valid else np.nan
    raise ValueError("average_precision requires binary or multi-label targets")

def _target_array(y):
    if isinstance(y, (pa.Table, pa.RecordBatch)): return np.column_stack([col.to_numpy(zero_copy_only=False) for col in y.columns])
    return np.asarray(y)

def _metric(metric):
    if callable(metric): return metric
    if metric == "r2": return _r2
    if metric == "neg_rmse": return lambda y,p: -np.sqrt(np.square(y-p).mean())
    if metric == "accuracy": return lambda y,p: np.mean(y == p)
    if metric == "average_precision": return _average_precision
    raise ValueError("metric must be 'r2', 'neg_rmse', 'accuracy', 'average_precision', or a callable")

def _plt():
    try: import matplotlib.pyplot as plt
    except ImportError as error: raise ImportError("plotting requires matplotlib") from error
    return plt

@dataclass
class Importance:
    "Feature importance values and their measurement metadata."
    names: tuple
    values: np.ndarray
    std: np.ndarray
    baseline: float
    method: str

    def sorted(self):
        "Return importance ordered from largest to smallest."
        order = np.argsort(-self.values)
        return Importance(tuple(self.names[i] for i in order), self.values[order], self.std[order], self.baseline, self.method)

    def plot(self, top=None, ax=None):
        "Plot a compact horizontal importance chart."
        result = self.sorted()
        if top is not None: result = Importance(result.names[:top], result.values[:top], result.std[:top], result.baseline, result.method)
        order = np.arange(len(result.names))[::-1]
        if ax is None: _,ax = _plt().subplots(figsize=(7, max(2, len(order)*0.32)))
        errors = result.std[order] if np.any(result.std) else None
        ax.barh(order, result.values[order], xerr=errors)
        ax.set(yticks=order, yticklabels=np.asarray(result.names)[order], xlabel=f"{result.method} importance")
        return ax

@dataclass
class Explanation:
    "Additive per-feature explanations for one or more predictions."
    prediction: np.ndarray
    bias: float
    contributions: np.ndarray
    values: np.ndarray
    names: tuple

    def row(self, row=0):
        "Return `(feature, value, contribution)` entries ordered by absolute contribution."
        order = np.argsort(-np.abs(self.contributions[row]))
        return [(self.names[i], self.values[row,i].item() if isinstance(self.values[row,i], np.generic) else self.values[row,i],
            float(self.contributions[row,i])) for i in order]

    def plot(self, row=0, top=12, ax=None):
        "Plot the strongest positive and negative contributions for one row."
        entries = self.row(row)[:top][::-1]
        if ax is None: _,ax = _plt().subplots(figsize=(7, max(2, len(entries)*0.35)))
        labels = [f"{name} = {value:g}" if isinstance(value, (int, float, np.number)) else f"{name} = {value}" for name,value,_ in entries]
        values = np.asarray([contribution for _,_,contribution in entries])
        ax.barh(np.arange(len(entries)), values, color=np.where(values >= 0, "#3a923a", "#c44e52"))
        ax.set(yticks=np.arange(len(entries)), yticklabels=labels, xlabel="contribution",
            title=f"prediction={self.prediction[row]:g}, bias={self.bias:g}")
        ax.axvline(0, color="black", linewidth=.7)
        return ax

@dataclass
class PartialDependence:
    "One- or two-feature partial dependence and optional ICE values."
    names: tuple
    grids: tuple
    average: np.ndarray
    individual: np.ndarray

    def clustered_ice(self, n_clusters=5, centered=True, seed=42):
        "Return representative ICE curves from a small dependency-free k-means."
        if self.individual is None: raise ValueError("ICE clustering requires one-feature partial dependence")
        curves = self.individual-self.individual[:,:1] if centered else self.individual
        if n_clusters < 1 or n_clusters > len(curves): raise ValueError("n_clusters must be between 1 and the number of ICE rows")
        rng = np.random.default_rng(seed)
        centers = curves[rng.choice(len(curves), n_clusters, replace=False)].copy()
        for _ in range(50):
            labels = np.square(curves[:,None]-centers).sum(axis=2).argmin(axis=1)
            updated = np.asarray([curves[labels == i].mean(axis=0) if np.any(labels == i) else centers[i] for i in range(n_clusters)])
            if np.allclose(updated, centers): break
            centers = updated
        return centers

    def plot(self, ice=True, centered=False, clusters=None, ax=None):
        "Plot a PDP with ICE lines, or a two-feature dependence surface."
        plt = _plt()
        if ax is None: _,ax = plt.subplots(figsize=(7, 4.5))
        if len(self.names) == 1:
            individual,average = self.individual,self.average
            if centered:
                individual = individual-individual[:,:1]
                average = individual.mean(axis=0)
            if clusters is not None: ax.plot(self.grids[0], self.clustered_ice(clusters, centered).T, alpha=.7, linewidth=1)
            elif ice and individual is not None: ax.plot(self.grids[0], individual.T, color="#777777", alpha=.08, linewidth=.7)
            ax.plot(self.grids[0], average, color="#1f77b4", linewidth=2.5)
            ax.set(xlabel=self.names[0], ylabel="partial prediction")
        else:
            contour = ax.contourf(self.grids[0], self.grids[1], self.average.T, levels=20)
            plt.colorbar(contour, ax=ax, label="partial prediction")
            ax.set(xlabel=self.names[0], ylabel=self.names[1])
        return ax

@dataclass
class FeatureRelations:
    "Spearman correlation and average-linkage clustering of features."
    names: tuple
    correlation: np.ndarray
    linkage: np.ndarray
    order: tuple

    def groups(self, threshold=.2):
        "Return average-linkage feature groups merged within `threshold` distance."
        groups = {i:(i,) for i in range(len(self.names))}
        for i,(left,right,distance,_) in enumerate(self.linkage, len(self.names)):
            if not distance <= threshold: break
            groups[i] = groups.pop(int(left))+groups.pop(int(right))
        return [tuple(self.names[i] for i in sorted(group)) for group in sorted(groups.values(), key=min)]

    def plot(self, ax=None):
        "Plot the reordered Spearman correlation matrix."
        plt = _plt()
        if ax is None: _,ax = plt.subplots(figsize=(max(5, len(self.names)*.45), max(4, len(self.names)*.4)))
        order = np.asarray(self.order)
        image = ax.imshow(self.correlation[np.ix_(order, order)], vmin=-1, vmax=1, cmap="coolwarm")
        labels = np.asarray(self.names)[order]
        ax.set(xticks=np.arange(len(order)), yticks=np.arange(len(order)), xticklabels=labels, yticklabels=labels)
        ax.tick_params(axis="x", labelrotation=70)
        plt.colorbar(image, ax=ax, label="Spearman correlation")
        return ax

    def plot_dendrogram(self, ax=None):
        "Plot the dependency-free average-linkage dendrogram."
        if ax is None: _,ax = _plt().subplots(figsize=(max(7, len(self.names)*.55), 4))
        x = {feature:i for i,feature in enumerate(self.order)}
        height = {feature:0.0 for feature in range(len(self.names))}
        for i,(left,right,distance,_) in enumerate(self.linkage):
            left,right = int(left),int(right)
            xl,xr,hl,hr = x[left],x[right],height[left],height[right]
            ax.plot([xl,xl,xr,xr], [hl,distance,distance,hr], color="#444444")
            x[len(self.names)+i],height[len(self.names)+i] = (xl+xr)/2,distance
        ax.set(xticks=np.arange(len(self.names)), xticklabels=np.asarray(self.names)[np.asarray(self.order)], ylabel="1 - |correlation|")
        ax.tick_params(axis="x", labelrotation=70)
        return ax

@dataclass
class FeatureDependence:
    "How well each feature can be predicted from, and depends on, the others."
    names: tuple
    predictability: np.ndarray
    importance: np.ndarray

    def plot(self, ax=None):
        "Plot nonlinear feature dependencies as a heatmap."
        plt = _plt()
        if ax is None: _,ax = plt.subplots(figsize=(max(6, len(self.names)*.5), max(4, len(self.names)*.42)))
        image = ax.imshow(self.importance, vmin=0, vmax=max(1, np.nanmax(self.importance)), cmap="Blues")
        labels = [f"{name} ({score:.2f})" for name,score in zip(self.names, self.predictability)]
        ax.set(xticks=np.arange(len(self.names)), yticks=np.arange(len(self.names)), xticklabels=self.names, yticklabels=labels)
        ax.tick_params(axis="x", labelrotation=70)
        plt.colorbar(image, ax=ax, label="permutation dependence")
        return ax

def _permutation_drops(model, X, y, groups, score, n_repeats, seed, *, proba=False):
    predict = model.predict_proba if proba else model.predict
    baseline = score(y, predict(X))
    rng = np.random.default_rng(seed)
    drops = np.empty((len(groups), n_repeats))
    shuffled = X.copy()
    for i,group in enumerate(groups):
        original = X[:,group]
        for repeat in range(n_repeats):
            shuffled[:,group] = rng.permutation(original)
            drops[i,repeat] = baseline-score(y, predict(shuffled))
        shuffled[:,group] = original
    return baseline,drops

def permutation_importance(model, X, y, features=None, n_repeats=5, n_samples=5000, metric="r2", seed=42, feature_names=None):
    "Measure validation-set importance by permuting individual or grouped features."
    X,y = _sample(X, n_samples, seed, y)
    X,names = _data(X, feature_names, model)
    y = _target_array(y)
    if n_repeats < 1: raise ValueError("n_repeats must be at least 1")
    labels,groups = _groups(features, names)
    baseline,drops = _permutation_drops(model, X, y, groups, _metric(metric), n_repeats, seed, proba=metric == "average_precision")
    return Importance(tuple(labels), drops.mean(axis=1), drops.std(axis=1), float(baseline), "permutation")

def drop_column_importance(model, X_train, y_train, X_valid=None, y_valid=None, features=None, metric="r2", seed=42,
    feature_names=None, n_train_samples=40_000, n_valid_samples=5000):
    "Measure importance by retraining after dropping each feature or feature group."
    if (X_valid is None) != (y_valid is None): raise ValueError("X_valid and y_valid must be provided together")
    X_train,y_train = _sample(X_train, n_train_samples, seed, y_train)
    X_train,columns = _arrow_batch(X_train, model._encoder.input_names if hasattr(model, "_encoder") else None)
    if X_valid is None: X_valid,y_valid = X_train,y_train
    X_valid,y_valid = _sample(X_valid, n_valid_samples, seed+1, y_valid)
    X_valid,_ = _arrow_batch(X_valid, columns)
    y_valid = _target_array(y_valid)
    labels,groups = _groups(features, _names(columns, feature_names))
    params = model.get_params() | {"seed":seed}
    if "n_trees" in params: params["oob"] = False
    markers = _markers(model.missing_values, columns)
    order = _column_index(model.order, columns, "order")
    dates = _date_columns(model.date_columns, columns)[0] if model.date_columns is not None else None
    score = _metric(metric)
    def without(group):
        keep = [i for i in range(len(columns)) if i not in group]
        if not keep: raise ValueError("cannot drop every feature")
        options = params | dict(missing_values=[markers[i] for i in keep])
        if dates is not None: options["date_columns"] = {columns[i]:fmt for i,fmt in dates if i in keep}
        if order is not None: options["order"] = columns[order] if order in keep else None
        if order in group and options.get("detrend"): options["detrend"] = False
        fitted = type(model)(**options).fit(X_train.select(keep), y_train)
        predict = fitted.predict_proba if metric == "average_precision" else fitted.predict
        return score(y_valid, predict(X_valid.select(keep)))
    baseline = without(())
    values = np.asarray([baseline-without(group) for group in groups])
    return Importance(tuple(labels), values, np.zeros_like(values), float(baseline), "drop-column")

def _ice(model, X, label, indices, grid, active=None):
    values = grid if active is None else (np.equal(indices, i).astype(int) for i in active)
    individual = np.empty((len(X), len(grid)))
    for j,value in enumerate(values):
        X[:,indices] = value
        individual[:,j] = model.predict(X)
    return PartialDependence((label,), (grid,), individual.mean(axis=0), individual)

def _pdp_grid(encoder, X, i, grid_points):
    column = X[:,i]
    all_int = False
    if encoder is not None and i in encoder._direct:
        schema = encoder.columns[encoder._direct.index(i)]
        column = column[~_missing_mask(column, schema.marker)].astype(np.float32 if schema.numeric else str)
        all_int = schema.all_int
    else:
        try:
            column = np.asarray(column, dtype=np.float32)
            if not np.isfinite(column).all(): raise ValueError
        except (TypeError, ValueError): column = np.asarray(column, dtype=str)
    unique = np.unique(column)
    if len(unique) <= grid_points: grid = unique
    elif all_int or not np.issubdtype(column.dtype, np.number): grid = unique[np.linspace(0, len(unique)-1, grid_points).astype(int)]
    else: grid = np.unique(np.quantile(column, np.linspace(0, 1, grid_points)))
    return grid.astype(np.int64) if all_int else grid

def partial_dependence(model, X, features, grid_points=20, n_samples=500, seed=42, feature_names=None):
    "Compute one-feature PDP/ICE data or a two-feature partial-dependence surface."
    X = _sample(X, n_samples, seed)
    X,names = _data(X, feature_names, model)
    encoder = getattr(model, "_encoder", None)
    if isinstance(features, str) and encoder is not None:
        for name,indices,members in encoder._bundles:
            if name == features:
                grid = np.asarray(("(none)",*members), dtype=object)
                return _ice(model, X, name, indices, grid, (-1,*indices))
    if isinstance(features, dict):
        if len(features) != 1: raise ValueError("categorical partial dependence requires one named feature group")
        (label,),(idx,) = _groups(features, names)
        return _ice(model, X, label, idx, np.asarray(names)[list(idx)], idx)
    idx = _indices(features, names)
    if len(idx) not in (1, 2): raise ValueError("partial dependence requires one or two features")
    grids = tuple(_pdp_grid(encoder, X, i, grid_points) for i in idx)
    if len(idx) == 1: return _ice(model, X, names[idx[0]], idx, grids[0])
    left,right = grids
    average = np.empty((len(left), len(right)))
    for i,j in np.ndindex(average.shape):
        X[:,idx] = left[i],right[j]
        average[i,j] = model.predict(X).mean()
    return PartialDependence(tuple(names[i] for i in idx), grids, average, None)

def _ranks(values):
    if (values == None).all(): return np.zeros(len(values))
    low = np.asarray(pc.rank(values, tiebreaker="min"))
    high = np.asarray(pc.rank(values, tiebreaker="max"))
    return (low+high)/2 - 1

def feature_relations(X, feature_names=None, n_samples=5000, seed=42):
    "Compute tie-aware Spearman correlation and average-linkage feature clustering."
    X = _sample(X, n_samples, seed)
    X,names = _data(X, feature_names)
    if X.shape[1] < 2: raise ValueError("feature relations require at least two features")
    ranked = [_ranks(col) for col in X.T]
    with np.errstate(invalid="ignore"): correlation = np.nan_to_num(np.corrcoef(ranked))
    np.fill_diagonal(correlation, 1)
    distance = 1-np.abs(correlation)
    clusters = {i:(i,) for i in range(len(names))}
    linkage = []
    while len(clusters) > 1:
        value,left,right = min((distance[np.ix_(clusters[a], clusters[b])].mean(),a,b) for a,b in combinations(clusters, 2))
        members = clusters.pop(left)+clusters.pop(right)
        clusters[len(names)+len(linkage)] = members
        linkage.append((left, right, value, len(members)))
    order, = clusters.values()
    return FeatureRelations(names, correlation, np.asarray(linkage), order)

def feature_dependence(X, n_samples=5000, n_trees=25, seed=42, feature_names=None):
    """Predict each feature from the others and measure nonlinear permutation dependencies.

    Split each target's observed rows 80/20. Missing predictors stay in the fit. Scores and importances are NaN when the validation target has fewer than two distinct values."""
    from .core import FastForest
    X = _sample(X, n_samples, seed)
    X,names = _data(X, feature_names)
    if X.shape[1] < 2: raise ValueError("feature dependence requires at least two features")
    if len(X) < 5: raise ValueError("feature dependence requires at least five rows")
    X = X[np.random.default_rng(seed).permutation(len(X))]
    X[X != X] = None  # Treat NumPy NaNs like Arrow nulls for both predictors and targets.
    scores = np.full(len(names), np.nan)
    matrix = np.full((len(names), len(names)), np.nan)
    columns,groups = np.arange(len(names)),range(len(names)-1)
    for target,column in enumerate(X.T):
        observed = ~_missing_mask(column, "")
        y = column[observed]
        try: y = y.astype(np.float32)
        except (TypeError, ValueError): y = _ranks(y).astype(np.float32)
        split = len(y)*4//5
        if np.unique(y[split:]).size < 2: continue
        keep = columns != target
        inputs = X[np.ix_(observed,keep)]
        model = FastForest(n_trees=n_trees, seed=seed+target, allow_new_missing=True).fit(inputs[:split], y[:split])
        scores[target],drops = _permutation_drops(model, inputs[split:], y[split:], groups, _r2, 1, seed)
        matrix[target,keep] = np.maximum(0, drops[:,0])
    return FeatureDependence(names, scores, matrix)
