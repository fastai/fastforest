import multiprocessing as mp,traceback
from pathlib import Path

import numpy as np
from fastcore.script import call_parse
from sklearn.model_selection import train_test_split

from fastforest.bench import _stop
from fastforest.datasets import Dataset,_rows,load_data,split_indices
from fastforest import FastForest,FastForestClassifier
from fastforest.tools import forest_params,forest_suite,screen,sweep_rows,validate,write_csv

def _values(raw, parse, name, none=False):
    tokens = [token.strip() for token in raw.split(",")]
    if not tokens or any(not token for token in tokens): raise ValueError(f"{name} must be a comma-separated list")
    def convert(token):
        if token.lower() == "default": return "default"
        if none and token.lower() in ("none", "null"): return None
        try: return parse(token)
        except ValueError as error: raise ValueError(f"invalid {name} value {token!r}") from error
    return tuple(convert(token) for token in tokens)

def _boolean(token):
    if token.lower() in ("true", "1", "yes"): return True
    if token.lower() in ("false", "0", "no"): return False
    raise ValueError

def _feature(token): return token.lower() if token.lower() in ("capped_sqrt", "sqrt") else float(token)

def _setup(task, levels):
    cls = FastForestClassifier if task in ("classification", "multilabel") else FastForest
    model = cls()
    multilabel = task == "multilabel"
    levels = {name:tuple(getattr(model,name) if value == "default" else value for value in levels[name])
        for name in forest_params(model, multilabel=multilabel)}
    baseline = {name:values[0] for name,values in levels.items()}
    return cls,baseline,levels

def _worker(send, dataset, data_home, max_rows, seed, screen_trees, levels):
    try:
        dataset = Dataset(dataset)
        _,X,y,missing,task = load_data(dataset, data_home)
        if task != "multilabel": y = np.asarray(y, dtype=np.float32 if task == "regression" else None)
        if max_rows is not None and max_rows < len(X):
            selected,_ = train_test_split(np.arange(len(X)), train_size=max_rows, random_state=seed,
                stratify=y if task == "classification" else None)
            X,y = _rows(X, selected),_rows(y, selected)
        train_idx,valid_idx,split = split_indices(dataset, X, y if task == "classification" else None)
        X_train,X_valid,y_train,y_valid = _rows(X, train_idx),_rows(X, valid_idx),_rows(y, train_idx),_rows(y, valid_idx)
        cls,model_args,levels = _setup(task, levels)
        model = cls(**model_args, missing_values=missing, seed=seed)
        suite = forest_suite(model, levels, multilabel=task == "multilabel")
        meta = dict(dataset=dataset, source_group=dataset, rows=len(X), features=X.shape[1], train_rows=len(train_idx),
            validation_rows=len(valid_idx), validation_split=split)
        send.send(("ready", (meta,suite)))
        send.send(("screen", screen(model, X_train, y_train, suite, screen_trees, seed)))
        send.send(("validation", validate(model, X_train, y_train, X_valid, y_valid, suite, seed)))
    except BaseException: send.send(("error", traceback.format_exc()))
    finally: send.close()

def _receive(receive, process, timeout, phase):
    if not receive.poll(timeout):
        _stop(process)
        raise TimeoutError(f"{phase} exceeded {timeout} seconds")
    status,result = receive.recv()
    if status == "error": raise RuntimeError(result)
    return status,result

def _run(dataset, data_home, max_rows, seed, screen_trees, load_timeout, screen_timeout, validation_timeout, levels):
    context = mp.get_context("spawn")
    receive,send = context.Pipe(False)
    process = context.Process(target=_worker, args=(send,dataset,data_home,max_rows,seed,screen_trees,levels))
    process.start()
    send.close()
    status,meta = _receive(receive, process, load_timeout, "dataset loading")
    if status != "ready": raise RuntimeError(f"expected ready message, got {status!r}")
    status,screen_report = _receive(receive, process, screen_timeout, "eight-tree OOB screen")
    if status != "screen": raise RuntimeError(f"expected screen result, got {status!r}")
    status,validation_report = _receive(receive, process, validation_timeout, "full-tree validation sweep")
    if status != "validation": raise RuntimeError(f"expected validation result, got {status!r}")
    process.join(5)
    if process.is_alive(): _stop(process)
    receive.close()
    return meta,screen_report,validation_report

@call_parse
def main(
    dataset:Dataset=Dataset.sgemm, # Dataset to evaluate
    screen_trees:int=8,            # Trees per batched OOB screening configuration
    min_node_size:str="default,4,16,32,64", # Model default first, followed by one-axis alternatives
    bootstrap_fraction:str="none,0.5", # Baseline first; none uses the model rule
    bootstrap_max:str="default,80000,160000", # Model default first; none disables the cap
    replacement:str="none,true,false", # Baseline first; none uses the adaptive task/row rule
    max_node_samples:str="default,160,640,1280,2560", # Model default first
    max_cuts:str="default,none,15", # Cap on random continuous cutoffs per feature; none for exact
    split_prior_rows:str="default,1,5,8", # Regression split-score prior rows
    class_weight_power:str="default,0,0.25,0.5,1", # Classification inverse-frequency weighting
    max_labels:str="default,4,16,32,none", # Multi-label labels/projections scored per node
    multilabel_split:str="default,entropy_uniform,gaussian_node_std", # Multi-label split strategy
    stat_components:str="default,2,4", # Multi-label target-statistic principal components
    cutoff_divisor:str="default", # Model default first; relevant to the random splitter
    random_splitter:str="false",  # Baseline first
    max_features:str="default,0.6,0.75,0.9,1,sqrt", # Task-specific model default first
    seed:int=42,                   # Sampling and forest seed
    load_timeout:int=180,          # Maximum dataset-loading seconds
    screen_timeout:int=180,        # Maximum eight-tree OOB batch seconds
    validation_timeout:int=180,    # Maximum full-tree sweep seconds
    max_rows:int=None,             # Optional reproducible dataset row limit
    output:str=None,               # Result CSV; defaults to meta/sweeps/<dataset>.csv
    data_home:str=None,            # Dataset cache directory
):
    "Compare an eight-tree OOB screen with ordinary resolved-tree validation fits."
    if min(load_timeout, screen_timeout, validation_timeout, screen_trees) < 1: raise ValueError("trees and timeouts must be positive")
    root = Path(__file__).parents[1]
    if data_home is None: data_home = root/".data"
    levels = {
        "min_node_size":_values(min_node_size, int, "min_node_size"),
        "bootstrap_fraction":_values(bootstrap_fraction, float, "bootstrap_fraction", True),
        "bootstrap_max":_values(bootstrap_max, int, "bootstrap_max", True),
        "replacement":_values(replacement, _boolean, "replacement", True),
        "max_node_samples":_values(max_node_samples, int, "max_node_samples"),
        "max_cuts":_values(max_cuts, int, "max_cuts", True),
        "split_prior_rows":_values(split_prior_rows, float, "split_prior_rows"),
        "class_weight_power":_values(class_weight_power, float, "class_weight_power"),
        "max_labels":_values(max_labels, int, "max_labels", True),
        "multilabel_split":_values(multilabel_split, str, "multilabel_split"),
        "stat_components":_values(stat_components, int, "stat_components"),
        "cutoff_divisor":_values(cutoff_divisor, float, "cutoff_divisor"),
        "random_splitter":_values(random_splitter, _boolean, "random_splitter"),
        "max_features":_values(max_features, _feature, "max_features"),
    }
    meta,screen_report,validation_report = _run(str(dataset), data_home, max_rows, seed, screen_trees,
        load_timeout, screen_timeout, validation_timeout, levels)
    metadata,suite = meta
    rows = sweep_rows(suite, screen_report, validation_report, metadata)
    for screened,validated in zip(screen_report.results, validation_report.results):
        print(f"{screened.label:<32} oob={screened.oob_loss:.6g} screen-train={screened.train_loss:.6g} "
            f"valid={validated.validation_loss:.6g} full-train={validated.train_loss:.6g} fit={validated.fit_seconds:.3f}s "
            f"predict={validated.predict_seconds:.3f}s trees={validated.trees}")
    output = Path(output) if output else root/"meta"/"sweeps"/f"{dataset}.csv"
    if not output.is_absolute(): output = root/output
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)
    print(f"{len(rows)} configurations · OOB batch {screen_report.batch_seconds:.3f}s · "
        f"full batches {validation_report.batch_seconds:.3f}s · saved to {output}")
