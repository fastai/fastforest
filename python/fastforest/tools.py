import csv
from pathlib import Path
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .preprocessing import _take_xy

def _max_features(value):
    "Parse capped square-root, square-root, or fractional feature selection."
    if isinstance(value, str) and value.lower() in ("capped_sqrt", "sqrt"): return value.lower()
    return float(value)

def _replacement(value, adaptive="none"):
    choices = {adaptive:None, "true":True, "false":False}
    if value.lower() not in choices: raise ValueError(f"replacement must be {adaptive}, true, or false")
    return choices[value.lower()]

@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    maximize: bool

REGRESSION = (Metric("rmse", "RMSE ↓", False), Metric("r2", "R² ↑", True),
    Metric("fit", "Fit (s) ↓", False), Metric("predict", "Predict (s) ↓", False))
CLASSIFICATION = (Metric("f1", "F1 acc ↑", True), Metric("log_loss", "Log loss ↓", False),
    Metric("fit", "Fit (s) ↓", False), Metric("proba", "Proba (s) ↓", False))
MULTILABEL = (Metric("ap", "AP ↑", True), Metric("log_loss", "Log loss ↓", False),
    Metric("fit", "Fit (s) ↓", False), Metric("proba", "Proba (s) ↓", False))
_TABLE_MODELS = dict(FastForest="fastforest", AutoForest="AutoForest", Autogrow="autogrow", RandomForest="sklearn RF",
    HistGBM="sklearn HistGBM", CatBoost="CatBoost", XGBoost="XGBoost")
MODEL_ORDER = tuple(_TABLE_MODELS)
METRICS = dict(regression=REGRESSION, classification=CLASSIFICATION, multilabel=MULTILABEL)

def _num(value): return f"{value:#.4g}" if isinstance(value, float) else str(value)

def _md_table(headers, rows):
    head = "| " + " | ".join(headers) + " |"
    rule = "|---"*len(headers) + "|"
    return "\n".join((head, rule, *("| " + " | ".join(row) + " |" for row in rows)))

@dataclass(frozen=True)
class ScreenResult:
    label: str
    params: dict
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
    params: dict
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

def sweep_rows(screened, validated, meta):
    "Join each fitted configuration to its measured screen and validation results."
    def metrics(prefix, result):
        return {f"{prefix}_{k}":v for k,v in vars(result).items() if k not in ("label","params")}
    base = dict(meta, task=screened.task, loss="mse" if screened.task == "regression" else "brier",
        screen_trees=screened.trees)
    return [dict(base, label=v.label, **metrics("screen", s), **metrics("full", v), **v.params)
        for s,v in zip(screened.results,validated.results,strict=True)]

FOREST_PARAMS = ("min_node_size", "bootstrap_fraction", "bootstrap_max", "replacement", "max_node_samples",
    "max_cuts", "cutoff_divisor", "random_splitter", "max_features")
STANDARD_ALTERNATIVES = {
    "min_node_size":(2,4,16,64), "bootstrap_fraction":(.5,), "bootstrap_max":(80_000,240_000),
    "replacement":(True,False), "max_node_samples":(160,640,2560), "max_cuts":(None,31,15),
    "split_prior_rows":(1.,3.,5.,8.), "class_weight_power":(.25,.5,1.),
    "max_labels":(4,8,16,32,None),
    "multilabel_split":("entropy_unweighted","gaussian_node_std"),
    "stat_components":(1,2,4),
    "cutoff_divisor":(), "random_splitter":(True,),
    "max_features":("capped_sqrt",.6,.9,1.,"sqrt")}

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

def _trial(base, name, value):
    if value is None or isinstance(value, bool): text = str(value).lower()
    else: text = f"{value:g}" if isinstance(value, float) else str(value)
    return f"{name}={text}", base|{name:value}

def forest_suite(model, levels=None, multilabel=False):
    "Return one-axis `(label, params)` pairs; every level list starts with its shared baseline."
    standard = standard_levels(model, multilabel=multilabel)
    base = {name:values[0] for name,values in standard.items()}
    if levels is None: levels = standard
    unknown = set(levels)-set(base)
    if unknown: raise ValueError(f"unknown forest parameters: {sorted(unknown)}")
    result = [("defaults", base)]
    for name,default in base.items():
        values = tuple(dict.fromkeys(levels.get(name, (default,))))
        if not values: raise ValueError(f"{name} must contain at least its baseline")
        if values[0] != default: raise ValueError(f"the first {name} value must equal the model baseline {default!r}")
        result.extend(_trial(base, name, value) for value in values[1:])
    return result

def _predict(task, forest, encoded):
    return np.asarray(forest.predict(encoded) if task == "regression" else forest.predict_proba(encoded))

def _multilabel_brier(prediction, target, weights):
    sq = np.square(prediction-target, dtype=np.float64)
    if weights is None: return float(np.mean(sq))
    w = np.asarray(weights, dtype=np.float64)
    return float(np.mean(sq @ (w/w.sum())))

def _prediction_loss(pool, prediction, target):
    if pool.classes is None: return float(np.mean(np.square(prediction-target, dtype=np.float64)))
    if pool.multilabel: return _multilabel_brier(prediction, target, pool.label_weights)
    losses = np.square(prediction).sum(axis=1)+1
    known = target < prediction.shape[1]
    losses[known] -= 2*prediction[np.arange(len(target))[known],target[known]]
    return float(np.mean(losses))

def _tree_means(forest):
    return np.asarray(forest.tree_structures).mean(axis=0).tolist()

def _oob_loss(pool, forest):
    predicted,counts,indices = forest.oob
    valid = np.asarray(counts) > 0
    if not valid.any(): raise RuntimeError("the forest produced no OOB predictions")
    return _prediction_loss(pool, np.asarray(predicted)[valid], pool.target[np.asarray(indices)[valid]]),valid

class _Sweep:
    def __init__(self, model, X, y, configs, seed, trees, oob):
        from .core import FastForest,FastForestClassifier,_estimated_sample_scale,_is_multilabel
        if not isinstance(model, (FastForest,FastForestClassifier)): raise TypeError("model must be FastForest or FastForestClassifier")
        self.classifier = isinstance(model, FastForestClassifier)
        multilabel = self.classifier and _is_multilabel(y)
        self.task = "multilabel" if multilabel else "classification" if self.classifier else "regression"
        if seed is None: seed = model.seed
        self.seed = 42 if seed is None else seed
        self.configs = tuple(forest_suite(model, multilabel=multilabel) if configs is None else configs)
        if not self.configs: raise ValueError("configs must contain at least one configuration")
        if len(X) != len(y): raise ValueError(f"X has {len(X)} rows but y has {len(y)} values")
        self.rows,self.trees,self.oob = len(X),trees,oob
        self.model,self.X,self.y = model,X,y
        scale = _estimated_sample_scale(y, self.seed) if self.classifier else 1
        plans = [self.plan(i, scale) for i in range(len(self.configs))]
        self.pool_rows = max(plan[2] for plan in plans)
        self.groups = {}
        for i,(_,_,rows,_) in enumerate(plans):
            params = self.configs[i][1]
            stats_key = params.get("target_statistics", model.target_statistics),params.get("stat_components", model.stat_components)
            key = stats_key if oob else (*stats_key, rows, params["bootstrap_fraction"], params["bootstrap_max"])
            self.groups.setdefault(key, []).append(i)

    def pools(self, score_train=True):
        from .core import _TrainingPool,_pool_indices
        if self.oob: indices = _pool_indices(self.rows, self.pool_rows, self.seed)
        for key,group in self.groups.items():
            started = perf_counter()
            if not self.oob: indices = _pool_indices(self.rows, key[2], self.seed)
            X,y = _take_xy(self.X, self.y, indices)
            stats = dict(target_statistics=key[0], stat_components=key[1])
            baseline = 0 if self.oob else group[0]
            pool = _TrainingPool(self.model, X, y, self.seed, lambda scale: self.plan(baseline, scale), stats)
            elapsed = perf_counter()-started
            yield group,pool,(pool.encoder.transform(X) if score_train else None),elapsed

    def plan(self, i, scale):
        from .core import _fit_plan
        params = self.configs[i][1]
        return _fit_plan(self.rows, self.trees, params["bootstrap_fraction"], params["bootstrap_max"], params["replacement"], self.oob, scale, self.classifier)

    def config(self, i, pool):
        from .core import _native_config
        return _native_config(self.configs[i][1], self.plan(i, pool.sample_scale), self.seed, self.oob, pool.multilabel)

def screen(model, X, y, configs=None, trees=8, seed=None):
    "Fit one encoded, parallel OOB batch per encoder setting and return forest-configuration diagnostics."
    if trees < 1: raise ValueError("trees must be positive")
    sweep = _Sweep(model, X, y, configs, seed, trees, True)
    task,configs = sweep.task,sweep.configs
    results = [None]*len(configs)
    batch_seconds = 0.
    for group,pool,training,_ in sweep.pools():
        native_configs = [sweep.config(i, pool) for i in group]
        started = perf_counter()
        forests = pool.fit(native_configs, oob_rows=pool.tracking_rows)
        batch_seconds += perf_counter()-started
        for i,forest in zip(group, forests):
            loss,valid = _oob_loss(pool, forest)
            train_loss = _prediction_loss(pool, _predict(task, forest, training), pool.target)
            results[i] = ScreenResult(*configs[i], loss, train_loss, float(valid.mean()), len(valid), *_tree_means(forest))
    return ScreenReport(task, trees, sweep.pool_rows, batch_seconds, tuple(results))

def _validation_target(y, pool, allow_unseen_classes):
    "Map validation labels to this pool's class IDs. For Brier loss, permitted unseen classes have zero predicted probability."
    from .core import _multilabel_matrix,_target
    classes = pool.classes
    if pool.multilabel: return _multilabel_matrix(y, expected_labels=classes)[1]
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
    sweep = _Sweep(model, X_train, y_train, configs, seed, trees, False)
    task,configs = sweep.task,sweep.configs
    if len(X_valid) != len(y_valid): raise ValueError("feature and target row counts must match")
    results = [None]*len(configs)
    batch_seconds = 0.
    for group,pool,training,fit_preprocess_seconds in sweep.pools(score_train):
        valid_target = _validation_target(y_valid, pool, allow_unseen_classes)
        started = perf_counter()
        validation = pool.encoder.transform(X_valid)
        predict_preprocess_seconds = perf_counter()-started
        for index in group:
            native_config = sweep.config(index, pool)
            started = perf_counter()
            forest = pool.fit([native_config])[0]
            native_fit_seconds = perf_counter()-started
            batch_seconds += native_fit_seconds
            started = perf_counter()
            prediction = _predict(task, forest, validation)
            native_predict_seconds = perf_counter()-started
            validation_loss = _prediction_loss(pool, prediction, valid_target)
            train_loss = _prediction_loss(pool, _predict(task, forest, training), pool.target) if score_train else np.nan
            results[index] = ValidationResult(*configs[index], validation_loss, train_loss, fit_preprocess_seconds+native_fit_seconds,
                predict_preprocess_seconds+native_predict_seconds, forest.n_trees, len(pool.target), *_tree_means(forest))
    return ValidationReport(task, batch_seconds, tuple(results))

def sweep(model, X_train, y_train, X_valid, y_valid, configs, screen_trees=8, seed=None, *, allow_unseen_classes=False):
    "Yield the OOB screen, then the full validation report for the same configurations."
    if configs is not None: configs = tuple(configs)
    yield screen(model, X_train, y_train, configs, screen_trees, seed)
    yield validate(model, X_train, y_train, X_valid, y_valid, configs, seed, allow_unseen_classes=allow_unseen_classes)

def _read_csv(path):
    with open(path, newline="") as f: return list(csv.DictReader(f))

def write_csv(path, rows, columns=None):
    if not rows and columns is None: return
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, columns or rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

def load_datasets(path):
    "Load the shared dataset catalogue keyed by its stable name."
    rows = _read_csv(path)
    for row in rows:
        if not row["url"]:
            from .datasets import amlb
            row["url"] = f"https://www.openml.org/d/{amlb(row['dataset']).openml_id}"
        for key in ("rows","features","labels"): row[key] = int(row[key]) if row[key] else None
    return {row["dataset"]:row for row in rows}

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

def _dataset_cell(row, detail, regression, rowspan):
    from fastcore.xml import A,Br,Strong,Sub,Td,to_xml
    label = A(row["label"], href=row["url"])
    count,kind = row["features"],row["kind"]
    labels = f' · {row["labels"]} labels' if row["labels"] else ""
    if count is None: info = f"{kind} features"
    elif detail == "summary": info = f"{count} features{labels} · {kind}"
    elif regression: info = f"{count} features"
    else: info = f"{count} {kind} features{labels}"
    children = Strong(label),Br(),Sub(f'{row["rows"]:,} rows · {info}')
    return Td(to_xml(children), rowspan=rowspan if rowspan > 1 else None)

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
            cells = [_dataset_cell(row, detail, metrics == REGRESSION, len(rows))] if index == 0 else []
            model = _TABLE_MODELS.get(row["model"], row["model"])
            if row["model"] == "FastForest": model = to_xml(Strong(model))
            cells.append(Td(model))
            if row["status"]: cells.append(Td(row["note"], colspan=len(metrics), align="center"))
            for (text,value),winner in zip(display, best):
                if value == winner: text = to_xml(Strong(text))
                cells.append(Td(text, align="right"))
            body.append(Tr(*cells))
    return str(to_xml(Table(Thead(Tr(*headers)), Tbody(*body)))).rstrip()

def benchmark_table(results_dir, task, datasets, detail="benchmark"):
    "Render selected datasets from the README benchmark CSVs using the metrics for `task`."
    root = Path(results_dir)
    results = load_results(root/f"{task}.csv", load_datasets(root/"datasets.csv"))
    return mk_table(results, datasets, METRICS[task], detail)
