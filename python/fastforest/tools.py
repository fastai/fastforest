import csv
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from .preprocessing import _take_rows

@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    maximize: bool

REGRESSION = (Metric("rmse", "RMSE ↓", False), Metric("r2", "R² ↑", True),
    Metric("fit", "Fit (s) ↓", False), Metric("predict", "Predict (s) ↓", False))
CLASSIFICATION = (Metric("f1", "F1 acc ↑", True), Metric("log_loss", "Log loss ↓", False),
    Metric("fit", "Fit (s) ↓", False), Metric("proba", "Proba (s) ↓", False))
MODEL_ORDER = ("fastforest", "AutoForest", "autogrow", "sklearn RF", "sklearn HistGBM")

def _num(value): return f"{value:#.4g}" if isinstance(value, float) else str(value)

def _md_table(headers, rows):
    head = "| " + " | ".join(headers) + " |"
    rule = "|---"*len(headers) + "|"
    return "\n".join((head, rule, *("| " + " | ".join(row) + " |" for row in rows)))

@dataclass(frozen=True)
class ScreenResult:
    label: str
    changes: dict
    oob_loss: float
    train_loss: float
    coverage: float
    evaluated_rows: int
    nodes_mean: float
    leaves_mean: float
    depth_mean: float

    def __repr__(self): return f"{self.label}: oob {_num(self.oob_loss)}, train {_num(self.train_loss)}, coverage {self.coverage:.0%}"

@dataclass(frozen=True)
class ScreenReport:
    task: str
    trees: int
    pool_rows: int
    batch_seconds: float
    results: tuple
    feature_metadata: dict

    def __repr__(self):
        head = f"screen: {self.task}, {self.trees} trees, {self.pool_rows:,} pool rows, {_num(self.batch_seconds)}s"
        return "\n".join((head, *map(repr, self.results)))

    def _repr_markdown_(self):
        rows = ([r.label, _num(r.oob_loss), _num(r.train_loss), f"{r.coverage:.0%}", f"{r.evaluated_rows:,}",
            _num(r.nodes_mean), _num(r.leaves_mean), _num(r.depth_mean)] for r in self.results)
        return _md_table(("config", "oob loss", "train loss", "coverage", "rows", "nodes", "leaves", "depth"), rows)

@dataclass(frozen=True)
class ValidationResult:
    label: str
    changes: dict
    validation_loss: float
    train_loss: float
    fit_seconds: float
    predict_seconds: float
    trees: int
    pool_rows: int
    nodes_mean: float
    leaves_mean: float
    depth_mean: float

    def __repr__(self):
        return f"{self.label}: validation {_num(self.validation_loss)}, train {_num(self.train_loss)}, fit {_num(self.fit_seconds)}s, trees {self.trees}"

@dataclass(frozen=True)
class ValidationReport:
    task: str
    batch_seconds: float
    results: tuple

    def __repr__(self):
        head = f"validate: {self.task}, {_num(self.batch_seconds)}s total fit"
        return "\n".join((head, *map(repr, self.results)))

    def _repr_markdown_(self):
        rows = ([r.label, _num(r.validation_loss), _num(r.train_loss), _num(r.fit_seconds), _num(r.predict_seconds),
            str(r.trees), _num(r.nodes_mean), _num(r.leaves_mean), _num(r.depth_mean)] for r in self.results)
        return _md_table(("config", "validation loss", "train loss", "fit (s)", "predict (s)", "trees", "nodes", "leaves", "depth"), rows)

def _target_metadata(y, task):
    y = np.asarray(y)
    if task == "classification":
        if y.ndim == 2:
            rates = np.asarray(y, dtype=np.float64).mean(axis=0)
            clipped = np.clip(rates, 1e-12, 1-1e-12)
            entropy = float(np.mean(-(clipped*np.log(clipped)+(1-clipped)*np.log(1-clipped))))
            return dict(n_classes=y.shape[1], output_dimensions=y.shape[1], majority_fraction=float(np.maximum(rates, 1-rates).mean()),
                minority_fraction=float(np.minimum(rates, 1-rates).mean()), target_entropy=entropy, target_mean=float(rates.mean()),
                target_std=float(rates.std()), target_unique_fraction=y.shape[1]/len(y))
        _,counts = np.unique(y, return_counts=True)
        probabilities = counts/counts.sum()
        return dict(n_classes=len(counts), output_dimensions=max(1,len(counts)-1),
            majority_fraction=float(probabilities.max()), minority_fraction=float(probabilities.min()),
            target_entropy=float(-(probabilities*np.log(probabilities)).sum()), target_mean=0., target_std=0.,
            target_unique_fraction=len(counts)/len(y))
    values = np.asarray(y, dtype=np.float64)
    return dict(n_classes=1, output_dimensions=1, majority_fraction=1., minority_fraction=1., target_entropy=0.,
        target_mean=float(values.mean()), target_std=float(values.std()), target_unique_fraction=len(np.unique(values))/len(values))

def sweep_rows(suite, screened, validated, meta):
    "Join each fitted configuration to its measured screen and validation results."
    def metrics(prefix, result):
        return {f"{prefix}_{k}":v for k,v in vars(result).items() if k not in ("label","changes")}
    base = dict(meta, task=screened.task, loss="brier" if screened.task == "classification" else "mse",
        screen_trees=screened.trees, **screened.feature_metadata)
    return [dict(base, label=label, **metrics("screen", s), **metrics("full", v), **params)
        for (label,_,params),s,v in zip(suite,screened.results,validated.results,strict=True)]

FOREST_PARAMS = ("min_node_size", "bootstrap_fraction", "bootstrap_max", "replacement", "max_node_samples",
    "cutoff_divisor", "random_splitter", "max_features")
ADVISOR_PARAMS = tuple(name for name in FOREST_PARAMS if name != "cutoff_divisor")
STANDARD_ALTERNATIVES = {
    "min_node_size":(2,4,16,64), "bootstrap_fraction":(.5,), "bootstrap_max":(80_000,240_000),
    "replacement":(True,False), "max_node_samples":(160,640,2560),
    "split_prior_rows":(1.,3.,5.,8.), "class_weight_power":(.25,.5,1.),
    "max_labels":(4,8,16,32,None),
    "multilabel_split":("entropy_unweighted","entropy_uniform","gaussian_node_std","rademacher_node_std"),
    "stat_components":(1,2,4),
    "cutoff_divisor":(), "random_splitter":(True,),
    "max_features":(.6,.9,1.,"sqrt")}

def forest_params(model, multilabel=False):
    "Forest parameters shared by a task's batched screening configurations."
    from .core import FastForestClassifier
    if not isinstance(model, FastForestClassifier): return FOREST_PARAMS+("split_prior_rows",)
    return FOREST_PARAMS+(("max_labels", "multilabel_split", "stat_components") if multilabel else ("class_weight_power",))

def standard_levels(model, multilabel=False):
    "One-axis levels beginning with this model's task-specific baseline."
    base = model.get_params()
    return {name:(base[name],)+tuple(value for value in STANDARD_ALTERNATIVES[name] if value != base[name])
        for name in forest_params(model, multilabel=multilabel)}

def _level_text(value):
    if value is None: return "none"
    if isinstance(value, bool): return str(value).lower()
    return f"{value:g}" if isinstance(value, float) else str(value)

def forest_suite(model, levels=None, multilabel=False):
    "Return one-axis forest configurations; every level list starts with its shared baseline."
    standard = standard_levels(model, multilabel=multilabel)
    base = {name:values[0] for name,values in standard.items()}
    if levels is None: levels = standard
    unknown = set(levels)-set(base)
    if unknown: raise ValueError(f"unknown forest parameters: {sorted(unknown)}")
    result = [("defaults", {}, base)]
    for name,default in base.items():
        values = tuple(dict.fromkeys(levels.get(name, (default,))))
        if not values: raise ValueError(f"{name} must contain at least its baseline")
        if values[0] != default: raise ValueError(f"the first {name} value must equal the model baseline {default!r}")
        for value in values[1:]:
            changes = {name:value}
            result.append((f"{name}={_level_text(value)}", changes, base|changes))
    return result

def advisor_features(data, categorical=False, task=None, sweep_labels=None, params=None):
    "Build advisor inputs from one row per screened forest configuration."
    import pandas as pd
    data = data.copy(deep=False)
    tasks = set(data.task)
    if task is None:
        if len(tasks) != 1: raise ValueError("task is required when advisor rows contain multiple tasks")
        task, = tasks
    if task not in ("regression", "classification") or tasks != {task}: raise ValueError(f"invalid advisor task {task!r}")
    if "n_rows" not in data: data["n_rows"] = data.rows
    for name in ("n_observed_missing_cols", "n_date_cols"):
        if name not in data: data[name] = 0
    measures = ["screen_oob_loss", "screen_train_loss", "screen_nodes_mean", "screen_depth_mean"]
    defaults = data.loc[data.label == "defaults", ["dataset", *measures]].set_index("dataset")
    for name in measures:
        data[name.removesuffix("_loss")+"_relative"] = data[name]/data.dataset.map(defaults[name])
    data["changed_param"] = data.label.str.partition("=")[0].where(~data.label.str.startswith("joint_"), "joint")
    inputs = ["n_rows", "n_raw_cols", "n_logical_cols", "n_encoded_cols", "n_numeric_cols", "n_lexical_cols",
        "n_binary_cols", "n_low_card_cols", "n_high_card_cols", "n_constant_cols", "n_observed_missing_cols", "n_date_cols",
        "screen_oob_loss", "screen_train_loss", "screen_oob_relative", "screen_train_relative",
        "screen_coverage", "screen_evaluated_rows", "screen_nodes_mean", "screen_depth_mean",
        "screen_nodes_mean_relative", "screen_depth_mean_relative", "full_trees", "full_pool_rows", "changed_param"]
    if sweep_labels is not None:
        if len(sweep_labels) != 8 or len(set(sweep_labels)) != 8: raise ValueError("sweep_labels must contain eight unique configurations")
        n_datasets = data.dataset.nunique()
        for number,label in enumerate(sweep_labels, 1):
            values = data.loc[data.label == label, ["dataset", "screen_oob_relative"]].set_index("dataset").screen_oob_relative
            if len(values) != n_datasets: raise ValueError(f"every dataset must contain {label!r}")
            name = f"hparam_rel_oob{number}"
            data[name] = data.dataset.map(values)
            inputs.append(name)
    inputs += (["target_mean", "target_std", "target_unique_fraction"] if task == "regression" else
        ["n_classes", "majority_fraction", "target_entropy", "target_unique_fraction"])
    upstream = ["task_type", "domain", "source", "has_datetime", "has_categorical", "has_numerical", "has_binary",
        "has_high_cardinality_categorical", "num_instance_groups", "num_high_cardinality_cats", "missing_value_fraction", "dataset_year"]
    if params is None:
        score = "split_prior_rows" if task == "regression" else "class_weight_power"
        params = (*ADVISOR_PARAMS,score) if score in data else ADVISOR_PARAMS
    X = pd.concat([data[inputs], data.reindex(columns=upstream), data[list(params)]], axis=1)
    for name in X.select_dtypes(include=["object", "str"]):
        if name not in FOREST_PARAMS: X[name] = X[name].fillna("(missing)").astype(str)
    for name in X.columns[X.isna().any()]:
        if name not in FOREST_PARAMS: X[name] = X[name].fillna(-1)
    if categorical:
        for name in params: X[name] = X[name].fillna("none").astype(str)
    else:
        X.bootstrap_fraction = X.bootstrap_fraction.fillna(1.)
        X.replacement = X.replacement.map({True:1.,False:0.}).fillna(-1.)
        X.random_splitter = X.random_splitter.astype(np.uint8)
        X["max_features_sqrt"] = (X.max_features == "sqrt").astype(np.uint8)
        X.max_features = pd.to_numeric(X.max_features, errors="coerce").fillna(0.)
    return X

def _predict(task, forest, encoded):
    return np.asarray(forest.predict_proba(encoded) if task == "classification" else forest.predict(encoded))

def _multilabel_brier(prediction, target, weights):
    sq = np.square(prediction-target, dtype=np.float64)
    if weights is None: return float(np.mean(sq))
    w = np.asarray(weights, dtype=np.float64)
    return float(np.mean(sq @ (w/w.sum())))

def _prediction_loss(task, prediction, target, weights):
    if task == "regression": return float(np.mean(np.square(prediction-target, dtype=np.float64)))
    if target.ndim == 2: return _multilabel_brier(prediction, target, weights)
    losses = np.square(prediction).sum(axis=1)+1
    known = target < prediction.shape[1]
    losses[known] -= 2*prediction[np.arange(len(target))[known],target[known]]
    return float(np.mean(losses))

def _tree_means(forest):
    return np.asarray(forest.tree_structures).mean(axis=0).tolist()

def _oob_loss(task, forest, target, valid, weights):
    expected = target[np.asarray(forest.oob_indices)[valid]]
    predicted = forest.oob_prediction if task == "regression" else forest.oob_decision_function
    return _prediction_loss(task, np.asarray(predicted)[valid], expected, weights)

def _feature_metadata(encoder):
    "Summarize the bounded fitted schema for sweep meta-learning."
    n_dates = len(encoder._dates)
    columns = encoder.column_info[:-16*n_dates] if n_dates else encoder.column_info
    cardinalities = np.asarray([column.cardinality for column in columns])
    return dict(n_raw_cols=len(encoder.input_names), n_logical_cols=len(encoder.column_info),
        n_encoded_cols=len(encoder.encoded_names), n_numeric_cols=sum(column.kind == "numeric" for column in columns),
        n_lexical_cols=sum(column.kind == "lexical" for column in columns), n_binary_cols=int((cardinalities == 2).sum()),
        n_low_card_cols=int(((cardinalities > 2)&(cardinalities <= 4)).sum()),
        n_high_card_cols=int((cardinalities > 4).sum()), n_constant_cols=int((cardinalities <= 1).sum()),
        n_observed_missing_cols=sum(column.had_missing for column in columns), n_date_cols=n_dates,
        n_grouped_cols=len(encoder._bundles))

class _Sweep:
    def __init__(self, model, X, y, configs, seed, trees, oob):
        from .core import FastForest,FastForestClassifier,_estimated_sample_scale,_is_multilabel,_resolve_replacement
        if not isinstance(model, (FastForest,FastForestClassifier)): raise TypeError("model must be FastForest or FastForestClassifier")
        classifier = isinstance(model, FastForestClassifier)
        self.task = "classification" if classifier else "regression"
        if seed is None: seed = model.seed
        self.seed = 42 if seed is None else seed
        multilabel = classifier and _is_multilabel(y)
        self.configs = tuple(forest_suite(model, multilabel=multilabel) if configs is None else configs)
        if not self.configs: raise ValueError("configs must contain at least one configuration")
        if len(X) != len(y): raise ValueError(f"X has {len(X)} rows but y has {len(y)} values")
        self.rows,self.trees,self.oob = len(X),trees,oob
        self.replacements = [_resolve_replacement(self.rows, params["replacement"], classifier) for _,_,params in self.configs]
        self.stat_configs = [(params.get("target_statistics", model.target_statistics), params.get("stat_components", model.stat_components))
            for _,_,params in self.configs]
        scale = _estimated_sample_scale(y, self.seed) if classifier else 1
        self.plans = [self.plan(i, scale) for i in range(len(self.configs))]

    def plan(self, i, scale):
        from .core import _fit_plan
        params = self.configs[i][2]
        return _fit_plan(self.rows, self.trees, params["bootstrap_fraction"], params["bootstrap_max"], self.replacements[i], self.oob, scale)

    def config(self, i, pool):
        from .core import _native_config
        return _native_config(self.configs[i][2], self.replacements[i], self.plan(i, pool.sample_scale), len(pool.target), self.seed, self.oob, pool.multilabel)

def screen(model, X, y, configs=None, trees=8, seed=None):
    "Fit one encoded, parallel OOB batch per encoder setting and return forest-configuration diagnostics."
    from .core import _TrainingPool,_pool_indices
    if trees < 1: raise ValueError("trees must be positive")
    sweep = _Sweep(model, X, y, configs, seed, trees, True)
    task,seed,configs = sweep.task,sweep.seed,sweep.configs
    if any(ts != model.target_statistics for ts,_ in sweep.stat_configs):
        raise ValueError("screen shares one encoder across configurations; use validate for target_statistics changes")
    for (_,_,params),replacement,plan in zip(configs, sweep.replacements, sweep.plans):
        if not replacement and plan[1] >= plan[2]:
            raise ValueError(f"configuration {params} leaves no rows for OOB evaluation")
    pool_rows = max(plan[2] for plan in sweep.plans)
    indices = _pool_indices(len(X), pool_rows, seed)
    grouped = {}
    for i,key in enumerate(sweep.stat_configs): grouped.setdefault(key, []).append(i)
    results = [None]*len(configs)
    batch_seconds,meta = 0.,None
    for (ts,sc),group in grouped.items():
        pool = _TrainingPool(model, X, y, indices, seed, sweep.plans[0][1], dict(target_statistics=ts, stat_components=sc))
        if 0 in group: meta = _feature_metadata(pool.encoder) | _target_metadata(pool.target, task)
        training = pool.encoder.transform(_take_rows(X, indices))
        native_configs = [sweep.config(i, pool) for i in group]
        oob_rows = min(len(pool.target), 40_000*pool.sample_scale)
        started = perf_counter()
        forests = pool.fit(native_configs, oob_rows=oob_rows)
        batch_seconds += perf_counter()-started
        for i,forest in zip(group, forests):
            label,changes,_ = configs[i]
            valid = np.asarray(forest.oob_counts) > 0
            loss = _oob_loss(task, forest, pool.fit_target, valid, pool.label_weights)
            train_loss = _prediction_loss(task, _predict(task, forest, training), pool.target, pool.label_weights)
            results[i] = ScreenResult(label, changes, loss, train_loss, float(valid.mean()), len(valid), *_tree_means(forest))
    return ScreenReport(task, trees, pool_rows, batch_seconds, tuple(results), meta)

def _validation_target(y, pool, allow_unseen_classes):
    "Map validation labels to this pool's class IDs. For Brier loss, permitted unseen classes have zero predicted probability."
    from .core import _multilabel_matrix,_target
    classes = pool.classes
    if pool.multilabel: return _multilabel_matrix(y, None, expected_labels=classes)[1]
    y = _target(y, regression=classes is None)
    if classes is None: return y
    lookup = {value:index for index,value in enumerate(classes)}
    unseen = len(classes)
    target = np.asarray([lookup.get(value, unseen) for value in y], dtype=np.uint32)
    if not allow_unseen_classes and unseen in target:
        raise ValueError(f"validation target contains unseen class {y[target == unseen][0]!r}")
    return target

def validate(model, X_train, y_train, X_valid, y_valid, configs=None, seed=None, trees=None, allow_unseen_classes=False, *, score_train=True):
    """Fit one-axis configurations and score each on validation and training data.

    `trees` overrides the resolved tree counts. Pass `score_train=False` to skip training predictions and report NaN for training loss."""
    from .core import _TrainingPool,_pool_indices
    sweep = _Sweep(model, X_train, y_train, configs, seed, trees, False)
    task,seed,configs = sweep.task,sweep.seed,sweep.configs
    if len(X_valid) != len(y_valid): raise ValueError("feature and target row counts must match")
    grouped = {}
    for index,key in enumerate(zip(sweep.plans, sweep.stat_configs)): grouped.setdefault(key, []).append(index)
    results = [None]*len(configs)
    batch_seconds = 0.
    for ((_,rows_per_tree,pool_rows),(ts,sc)),indices_in_group in grouped.items():
        started = perf_counter()
        indices = _pool_indices(len(X_train), pool_rows, seed)
        pool = _TrainingPool(model, X_train, y_train, indices, seed, rows_per_tree, dict(target_statistics=ts, stat_components=sc))
        fit_preprocess_seconds = perf_counter()-started
        valid_target = _validation_target(y_valid, pool, allow_unseen_classes)
        if score_train: training = pool.encoder.transform(_take_rows(X_train, indices))
        started = perf_counter()
        validation = pool.encoder.transform(X_valid)
        predict_preprocess_seconds = perf_counter()-started
        for index in indices_in_group:
            native_config = sweep.config(index, pool)
            started = perf_counter()
            forest = pool.fit([native_config])[0]
            native_fit_seconds = perf_counter()-started
            batch_seconds += native_fit_seconds
            started = perf_counter()
            prediction = _predict(task, forest, validation)
            native_predict_seconds = perf_counter()-started
            validation_loss = _prediction_loss(task, prediction, valid_target, pool.label_weights)
            label,changes,_ = configs[index]
            train_loss = _prediction_loss(task, _predict(task, forest, training), pool.target, pool.label_weights) if score_train else np.nan
            results[index] = ValidationResult(label, changes, validation_loss, train_loss, fit_preprocess_seconds+native_fit_seconds,
                predict_preprocess_seconds+native_predict_seconds, forest.n_trees, pool_rows, *_tree_means(forest))
    return ValidationReport(task, batch_seconds, tuple(results))

def _read_csv(path):
    with open(path, newline="") as f: return list(csv.DictReader(f))

def write_csv(path, rows):
    if not rows: return
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0])
        writer.writeheader()
        writer.writerows(rows)

def load_datasets(path):
    "Load the shared dataset catalogue keyed by its stable name."
    return {row["dataset"]:row for row in _read_csv(path)}

def load_results(path, datasets):
    "Join benchmark measurements to their shared dataset metadata."
    rows = _read_csv(path)
    missing = {row["dataset"] for row in rows}-datasets.keys()
    if missing: raise ValueError(f"unknown benchmark datasets: {sorted(missing)}")
    return [{**datasets[row["dataset"]], **row} for row in rows]

def _display(metric, value):
    "Return the displayed text and its rounded numeric value."
    value = float(value)
    if metric.key == "rmse":
        text = f"{value:,.0f}" if abs(value) > 100 else f"{value:,.1f}" if abs(value) > 10 else f"{value:.2f}"
    elif metric.key in ("predict", "proba"): text = f"{value:.3f}"
    else: text = f"{value:.2f}"
    return text,float(text.replace(",", ""))

def _inline(*children):
    from fastcore.xml import Safe,to_xml
    return Safe(to_xml(children, indent=False))

def _dataset_cell(row, detail, rowspan):
    from fastcore.xml import A,Br,Strong,Sub,Td
    label = A(row["label"], href=row["url"])
    children = Strong(label),Br(),Sub(f'{int(row["rows"]):,} rows · {row[f"{detail}_detail"]}')
    return Td(_inline(*children), rowspan=rowspan if rowspan > 1 else None)

def mk_table(results, datasets, metrics, detail="benchmark"):
    "Render HTML rows for the requested dataset names in order, bolding every best value after display rounding."
    from fastcore.xml import Strong,Table,Tbody,Td,Th,Thead,Tr,to_xml
    from fastcore.basics import groupby
    by_dataset = groupby(results, lambda r: r["dataset"])
    order = {model:i for i,model in enumerate(MODEL_ORDER)}
    headers = [Th("Dataset"), Th("Model")]+[Th(metric.label, align="right") for metric in metrics]
    body = []
    for name in datasets:
        rows = sorted(by_dataset.get(name, ()), key=lambda r: order.get(r["model"], len(order)))
        if not rows: raise ValueError(f"no benchmark rows for {name!r}")
        shown = [[] if row["status"] else [_display(metric, row[metric.key]) for metric in metrics] for row in rows]
        columns = zip(*filter(None, shown))
        best = [(max if metric.maximize else min)(value for _,value in col) for metric,col in zip(metrics, columns)]
        for index,(row,display) in enumerate(zip(rows, shown)):
            cells = [_dataset_cell(row, detail, len(rows))] if index == 0 else []
            model = _inline(Strong(row["model"])) if row["model"].startswith("fastforest") else row["model"]
            cells.append(Td(model))
            if row["status"]: cells.append(Td(row["note"], colspan=len(metrics), align="center"))
            for (text,value),winner in zip(display, best):
                if value == winner: text = _inline(Strong(text))
                cells.append(Td(text, align="right"))
            body.append(Tr(*cells))
    return str(to_xml(Table(Thead(Tr(*headers)), Tbody(*body)))).rstrip()
