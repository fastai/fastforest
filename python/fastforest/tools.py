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

@dataclass(frozen=True)
class DatasetView:
    dataset: str
    comparison: str = None
    link: bool = True
    models: tuple = None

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
    "cutoff_divisor":(), "random_splitter":(True,),
    "max_features":(.6,.9,1.,"sqrt")}

def forest_params(model):
    "Forest parameters shared by a task's batched screening configurations."
    from .core import FastForestClassifier
    return FOREST_PARAMS+(("class_weight_power",) if isinstance(model, FastForestClassifier) else ("split_prior_rows",))

def standard_levels(model):
    "One-axis levels beginning with this model's task-specific baseline."
    base = model.get_params()
    return {name:(base[name],)+tuple(value for value in STANDARD_ALTERNATIVES[name] if value != base[name]) for name in forest_params(model)}

def _level_text(value):
    if value is None: return "none"
    if isinstance(value, bool): return str(value).lower()
    return f"{value:g}" if isinstance(value, float) else str(value)

def forest_suite(model, levels=None):
    "Return one-axis forest configurations; every level list starts with its shared baseline."
    standard = standard_levels(model)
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
    data = data.copy()
    tasks = data.task.unique()
    if task is None:
        if len(tasks) != 1: raise ValueError("task is required when advisor rows contain multiple tasks")
        task = tasks[0]
    if task not in ("regression", "classification") or set(tasks) != {task}: raise ValueError(f"invalid advisor task {task!r}")
    if "n_rows" not in data: data["n_rows"] = data.rows
    for name in ("n_missing_cols", "n_observed_missing_cols", "n_date_cols", "n_grouped_cols"):
        if name not in data: data[name] = 0
    screen_default = data.loc[data.label == "defaults", ["dataset", "screen_oob_loss", "screen_train_loss"]].set_index("dataset")
    data["screen_oob_relative"] = data.screen_oob_loss/data.dataset.map(screen_default.screen_oob_loss)
    data["screen_train_relative"] = data.screen_train_loss/data.dataset.map(screen_default.screen_train_loss)
    if sweep_labels is not None:
        if len(sweep_labels) != 8 or len(set(sweep_labels)) != 8: raise ValueError("sweep_labels must contain eight unique configurations")
        for number,label in enumerate(sweep_labels, 1):
            values = data.loc[data.label == label, ["dataset", "screen_oob_relative"]].set_index("dataset").screen_oob_relative
            if len(values) != data.dataset.nunique(): raise ValueError(f"every dataset must contain {label!r}")
            data[f"hparam_rel_oob{number}"] = data.dataset.map(values)
    data["changed_param"] = data.label.str.partition("=")[0].where(~data.label.str.startswith("joint_"), "joint")
    for name in ("screen_nodes_mean", "screen_depth_mean"):
        baseline = data.loc[data.label == "defaults", ["dataset", name]].set_index("dataset")[name]
        data[f"{name}_relative"] = data[name]/data.dataset.map(baseline)
    inputs = ["n_rows", "n_raw_cols", "n_logical_cols", "n_encoded_cols", "n_numeric_cols", "n_lexical_cols",
        "n_binary_cols", "n_low_card_cols", "n_high_card_cols", "n_constant_cols", "n_observed_missing_cols", "n_date_cols",
        "screen_oob_loss", "screen_train_loss", "screen_oob_relative", "screen_train_relative",
        "screen_coverage", "screen_evaluated_rows", "screen_nodes_mean", "screen_depth_mean",
        "screen_nodes_mean_relative", "screen_depth_mean_relative", "full_trees", "full_pool_rows", "changed_param"]
    if sweep_labels is not None: inputs += [f"hparam_rel_oob{number}" for number in range(1,9)]
    inputs += (["target_mean", "target_std", "target_unique_fraction"] if task == "regression" else
        ["n_classes", "majority_fraction", "target_entropy", "target_unique_fraction"])
    upstream = ["task_type", "domain", "source", "has_datetime", "has_categorical", "has_numerical", "has_binary",
        "has_high_cardinality_categorical", "num_instance_groups", "num_high_cardinality_cats", "missing_value_fraction", "dataset_year"]
    for name in upstream:
        if name not in data: data[name] = np.nan
    if params is None:
        score = "split_prior_rows" if task == "regression" else "class_weight_power"
        params = (*ADVISOR_PARAMS,score) if score in data else ADVISOR_PARAMS
    inputs += upstream+list(params)
    X = data[inputs].copy()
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

def _prediction_loss(task, prediction, target):
    if task == "regression": return float(np.mean(np.square(prediction-target, dtype=np.float64)))
    losses = np.square(prediction).sum(axis=1)+1
    known = target < prediction.shape[1]
    losses[known] -= 2*prediction[np.arange(len(target))[known],target[known]]
    return float(np.mean(losses))

def _tree_means(forest):
    return np.asarray(forest.tree_structures).mean(axis=0).tolist()

def _oob_loss(task, forest, target, valid):
    expected = target[np.asarray(forest.oob_indices)[valid]]
    if task == "regression":
        residual = np.asarray(forest.oob_prediction)[valid]-expected
        return float(np.mean(np.square(residual, dtype=np.float64)))
    probabilities = np.asarray(forest.oob_decision_function)[valid]
    rows = np.arange(len(expected))
    return float(np.mean(np.square(probabilities).sum(axis=1)-2*probabilities[rows,expected]+1))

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
        from .core import FastForest,FastForestClassifier,_estimated_outputs,_resolve_replacement
        if not isinstance(model, (FastForest,FastForestClassifier)): raise TypeError("model must be FastForest or FastForestClassifier")
        classifier = isinstance(model, FastForestClassifier)
        self.task = "classification" if classifier else "regression"
        if seed is None: seed = model.seed
        self.seed = 42 if seed is None else seed
        self.configs = tuple(forest_suite(model) if configs is None else configs)
        if not self.configs: raise ValueError("configs must contain at least one configuration")
        if len(X) != len(y): raise ValueError(f"X has {len(X)} rows but y has {len(y)} values")
        self.rows,self.trees,self.oob = len(X),trees,oob
        self.replacements = [_resolve_replacement(params["replacement"], self.rows, classifier) for _,_,params in self.configs]
        outputs = _estimated_outputs(y, self.seed) if classifier else 1
        self.plans = [self.plan(i, outputs) for i in range(len(self.configs))]

    def plan(self, i, outputs):
        from .core import _fit_plan
        params = self.configs[i][2]
        return _fit_plan(self.rows, self.trees, params["bootstrap_fraction"], params["bootstrap_max"], self.replacements[i], self.oob, outputs)

    def config(self, i, pool):
        from .core import _native_config
        return _native_config(self.configs[i][2], self.replacements[i], self.plan(i, pool.outputs), len(pool.target), self.seed, self.oob)

def screen(model, X, y, configs=None, trees=8, seed=None):
    "Fit one encoded, parallel OOB batch and return forest-configuration diagnostics."
    from .core import _ClassifierForest,_Forest,_TrainingPool,_pool_indices
    if trees < 1: raise ValueError("trees must be positive")
    sweep = _Sweep(model, X, y, configs, seed, trees, True)
    task,seed,configs = sweep.task,sweep.seed,sweep.configs
    if any(params.get("target_statistics", model.target_statistics) != model.target_statistics for _,_,params in configs):
        raise ValueError("screen shares one encoder across configurations; use validate for target_statistics changes")
    for (_,_,params),replacement,plan in zip(configs, sweep.replacements, sweep.plans):
        if not replacement and plan[1] >= plan[2]:
            raise ValueError(f"configuration {params} leaves no rows for OOB evaluation")
    pool_rows = max(plan[2] for plan in sweep.plans)
    indices = _pool_indices(len(X), pool_rows, seed)
    pool = _TrainingPool(model, X, y, indices, seed, sweep.plans[0][1])
    encoder,encoded,target = pool.encoder,pool.encoded,pool.fit_target
    training = encoder.transform(_take_rows(X, indices))
    native_configs = [sweep.config(i, pool) for i in range(len(configs))]
    oob_rows = min(len(target), 40_000*pool.outputs)
    started = perf_counter()
    layout = encoder.fit_layout
    if task == "classification": forests = _ClassifierForest.fit_batch(encoded, target, len(pool.classes), layout, native_configs, oob_rows)
    else: forests = _Forest.fit_batch(encoded, target, layout, native_configs, oob_rows)
    batch_seconds = perf_counter()-started

    def result(config, forest):
        label,changes,_ = config
        valid = np.asarray(forest.oob_counts) > 0
        loss = _oob_loss(task, forest, target, valid)
        train_loss = _prediction_loss(task, _predict(task, forest, training), target)
        return ScreenResult(label, changes, loss, train_loss, float(valid.mean()), len(valid), *_tree_means(forest))

    results = tuple(result(config, forest) for config,forest in zip(configs, forests))
    return ScreenReport(task, trees, pool_rows, batch_seconds, results, _feature_metadata(encoder) | _target_metadata(y, task))

def validate(model, X_train, y_train, X_valid, y_valid, configs=None, seed=None, trees=None, allow_unseen_classes=False):
    "Fit the same one-axis configurations and score train/validation data; `trees` overrides the ordinary resolved tree counts."
    from .core import _TrainingPool,_pool_indices,_target,_vector
    y_valid = _target(y_valid)
    if len(X_valid) != len(y_valid): raise ValueError("feature and target row counts must match")
    sweep = _Sweep(model, X_train, y_train, configs, seed, trees, False)
    task,seed,configs = sweep.task,sweep.seed,sweep.configs
    grouped = {}
    for index,plan in enumerate(sweep.plans):
        statistics = configs[index][2].get("target_statistics", model.target_statistics)
        grouped.setdefault((tuple(plan), statistics), []).append(index)
    results = [None]*len(configs)
    batch_seconds = 0.
    for ((_,rows_per_tree,pool_rows),statistics),indices_in_group in grouped.items():
        started = perf_counter()
        indices = _pool_indices(len(X_train), pool_rows, seed)
        pool = _TrainingPool(model, X_train, y_train, indices, seed, rows_per_tree, statistics)
        if task == "regression": valid_target = _vector(y_valid)
        else:
            lookup = {value:index for index,value in enumerate(pool.classes)}
            unseen = len(lookup)
            valid_target = np.asarray([lookup.get(value,unseen) for value in y_valid], dtype=np.uint32)
            if not allow_unseen_classes and unseen in valid_target:
                raise ValueError(f"validation target contains unseen class {y_valid[valid_target == unseen][0]!r}")
        fit_preprocess_seconds = perf_counter()-started
        training = pool.encoder.transform(_take_rows(X_train, indices))
        started = perf_counter()
        validation = pool.encoder.transform(X_valid)
        predict_preprocess_seconds = perf_counter()-started
        for index in indices_in_group:
            native_config = sweep.config(index, pool)
            started = perf_counter()
            forest = pool.fit(native_config)
            native_fit_seconds = perf_counter()-started
            batch_seconds += native_fit_seconds
            started = perf_counter()
            prediction = _predict(task, forest, validation)
            native_predict_seconds = perf_counter()-started
            validation_loss = _prediction_loss(task, prediction, valid_target)
            label,changes,_ = configs[index]
            results[index] = ValidationResult(label, changes, validation_loss,
                _prediction_loss(task, _predict(task, forest, training), pool.target), fit_preprocess_seconds+native_fit_seconds,
                predict_preprocess_seconds+native_predict_seconds, forest.n_trees, pool_rows,
                *_tree_means(forest))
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

def _dataset_rows(results, view):
    rows = [row for row in results if row["dataset"] == view.dataset]
    if view.comparison:
        models = {row["model"] for row in rows}
        rows += [row for row in results if row["dataset"] == view.comparison and row["model"] not in models]
    if view.models: rows = [row for row in rows if row["model"] in view.models]
    return sorted(rows, key=lambda row: MODEL_ORDER.index(row["model"]))

def _inline(*children):
    from fastcore.xml import Safe,to_xml
    return Safe(to_xml(children, indent=False))

def _dataset_cell(row, detail, rowspan, link):
    from fastcore.xml import A,Br,Strong,Sub,Td
    label = A(row["label"], href=row["url"]) if link else row["label"]
    children = Strong(label),Br(),Sub(f'{int(row["rows"]):,} rows · {row[f"{detail}_detail"]}')
    return Td(_inline(*children), rowspan=rowspan if rowspan > 1 else None)

def mk_table(results, datasets, metrics, detail="benchmark", dataset_col=True):
    "Render benchmark rows as HTML, bolding every best value after display rounding."
    from fastcore.xml import Strong,Table,Tbody,Td,Th,Thead,Tr,to_xml
    headers = ([Th("Dataset")] if dataset_col else [])+[Th("Model")]+[Th(metric.label, align="right") for metric in metrics]
    body = []
    for view in datasets:
        rows = _dataset_rows(results, view)
        if not rows: raise ValueError(f"no benchmark rows for {view.dataset!r}")
        shown = [{metric.key:_display(metric, row[metric.key]) for metric in metrics if row[metric.key]} for row in rows]
        best = {}
        for metric in metrics:
            values = [display[metric.key][1] for display in shown if metric.key in display]
            best[metric.key] = (max if metric.maximize else min)(values) if values else None
        for index,(row,display) in enumerate(zip(rows, shown)):
            cells = []
            if dataset_col and index == 0: cells.append(_dataset_cell(rows[0], detail, len(rows), view.link))
            model = _inline(Strong(row["model"])) if row["model"].startswith("fastforest") else row["model"]
            cells.append(Td(model))
            if row["status"]:
                cells.append(Td(row["note"], colspan=len(metrics), align="center"))
            else:
                for metric in metrics:
                    text,value = display[metric.key]
                    value = _inline(Strong(text)) if value == best[metric.key] else text
                    cells.append(Td(value, align="right"))
            body.append(Tr(*cells))
    return str(to_xml(Table(Thead(Tr(*headers)), Tbody(*body)))).rstrip()
