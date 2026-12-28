from pathlib import Path

from fastcore.basics import str2bool
from fastcore.script import call_parse

from fastforest.bench import sweep_dataset
from fastforest.datasets import Dataset,dataset_task
from fastforest import FastForest,FastForestClassifier
from fastforest.tools import _max_features,standard_levels,write_csv

def _values(raw, parse, name, default, none=False):
    tokens = [token.strip() for token in raw.split(",")]
    if not tokens or any(not token for token in tokens): raise ValueError(f"{name} must be a comma-separated list")
    def convert(token):
        if token.lower() == "default": return default
        if none and token.lower() in ("none", "null"): return None
        try: return parse(token)
        except (ValueError, TypeError) as error: raise ValueError(f"invalid {name} value {token!r}") from error
    return tuple(convert(token) for token in tokens)

@call_parse
def main(
    dataset:Dataset=Dataset.sgemm, # Dataset to evaluate
    screen_trees:int=8,            # Trees per batched OOB screening configuration
    min_node_size:str=None, # Model default first, followed by one-axis alternatives
    bootstrap_fraction:str=None, # Baseline first; none uses the model rule
    bootstrap_max:str=None, # Model default first; none disables the cap
    replacement:str=None, # Baseline first; none uses the adaptive task/row rule
    max_node_samples:str=None, # Model default first
    max_cuts:str=None, # Cap on random continuous cutoffs per feature; none for exact
    split_prior_rows:str=None, # Regression split-score prior rows
    class_weight_power:str=None, # Classification inverse-frequency weighting
    max_labels:str=None, # Multi-label labels/projections scored per node
    multilabel_split:str=None, # Multi-label split strategy
    stat_components:str=None, # Multi-label target-statistic principal components
    cutoff_divisor:str=None, # Model default first; relevant to the random splitter
    random_splitter:str=None, # Baseline first
    max_features:str=None, # Task-specific model default first
    seed:int=42,                   # Sampling and forest seed
    load_timeout:int=180,          # Maximum dataset-loading seconds
    screen_timeout:int=180,        # Maximum eight-tree OOB batch seconds
    validation_timeout:int=180,    # Maximum full-tree sweep seconds
    max_rows:int=None,             # Optional reproducible dataset row limit
    output:str=None,               # Result CSV; defaults to meta/sweeps/<dataset>.csv
    data_home:str=None,            # Dataset cache directory
):
    "Compare an OOB screen and full validation fits. Supply comma-separated levels to override individual axes of the standard grid."
    root = Path(__file__).parents[1]
    if data_home is None: data_home = root/".data"
    parsers = dict(min_node_size=int, bootstrap_fraction=float, bootstrap_max=int, replacement=str2bool, max_node_samples=int,
        max_cuts=int, split_prior_rows=float, class_weight_power=float, max_labels=int, multilabel_split=str, stat_components=int,
        cutoff_divisor=float, random_splitter=str2bool, max_features=_max_features)
    nullable = {"bootstrap_fraction", "bootstrap_max", "replacement", "max_cuts", "max_labels"}
    args = locals()
    task = dataset_task(dataset)
    model = FastForest() if task == "regression" else FastForestClassifier()
    levels = standard_levels(model, multilabel=task == "multilabel")
    for key,parse in parsers.items():
        if args[key] is None: continue
        if key not in levels: raise ValueError(f"{key} does not apply to {task}")
        levels[key] = _values(args[key], parse, key, levels[key][0], key in nullable)
    rows,screen_time,fit_time = sweep_dataset(dataset, levels, screen_trees=screen_trees, seed=seed, max_rows=max_rows,
        load_timeout=load_timeout, screen_timeout=screen_timeout, validation_timeout=validation_timeout, data_home=data_home)
    for row in rows:
        print("{label:<32} oob={screen_oob_loss:.6g} screen-train={screen_train_loss:.6g} "
              "valid={full_validation_loss:.6g} full-train={full_train_loss:.6g} fit={full_fit_seconds:.3f}s "
              "predict={full_predict_seconds:.3f}s trees={full_trees}".format_map(row))
    output = Path(output) if output else root/"meta"/"sweeps"/f"{dataset}.csv"
    if not output.is_absolute(): output = root/output
    output.parent.mkdir(parents=True, exist_ok=True)
    write_csv(output, rows)
    print(f"{len(rows)} configurations · OOB batch {screen_time:.3f}s · "
        f"full batches {fit_time:.3f}s · saved to {output}")
