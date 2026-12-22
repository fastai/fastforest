from pathlib import Path
from typing import Annotated

import numpy as np,pandas as pd
from fastcore.script import call_parse
from sklearn.model_selection import LeaveOneGroupOut

from fastforest import FastForest
from fastforest.tools import advisor_features

def _relative_targets(rows):
    default = rows.loc[rows.label == "defaults", ["dataset", "full_validation_loss"]].set_index("dataset").full_validation_loss
    baseline = rows.dataset.map(default)
    result = rows.full_validation_loss/baseline
    regression = rows.task == "regression"
    result.loc[regression] = np.sqrt(result.loc[regression])
    return result

def _evaluate(data, X, encoding, labels, fit):
    predictions = np.empty(len(data), dtype=np.float32)
    for train,valid in LeaveOneGroupOut().split(X, groups=data.source_group):
        model = fit(X.iloc[train], data.relative_quality.iloc[train])
        predictions[valid] = model.predict(X.iloc[valid])
    data = data[["dataset", "task", "label", "relative_quality", "source_group"]].copy()
    data["evaluation_group"] = data.source_group
    data["predicted_quality"] = predictions
    selected = []
    for dataset,group in data[data.label.isin(labels)].groupby("dataset", sort=False):
        chosen = group.loc[group.predicted_quality.idxmin()]
        oracle = group.loc[group.relative_quality.idxmin()]
        selected.append(dict(dataset=dataset, task=chosen.task, encoding=encoding,
            evaluation_group=chosen.evaluation_group,
            selected=chosen.label, selected_relative=chosen.relative_quality, predicted_relative=chosen.predicted_quality,
            oracle=oracle.label, oracle_relative=oracle.relative_quality, regret=chosen.relative_quality-oracle.relative_quality,
            exact=chosen.label == oracle.label))
    return data,pd.DataFrame(selected)

def _summary(task, encoding, predicted, selected):
    correlations = [rows.relative_quality.corr(rows.predicted_quality, method="spearman")
                    for _,rows in predicted.groupby("dataset")]
    return dict(task=task, encoding=encoding, datasets=len(selected),
        evaluation_groups=selected.evaluation_group.nunique(), exact=int(selected.exact.sum()),
        mean_selected=selected.selected_relative.mean(), mean_oracle=selected.oracle_relative.mean(),
        mean_regret=selected.regret.mean(), improved=int((selected.selected_relative < 1).sum()),
        prediction_mae=np.mean(np.abs(predicted.relative_quality-predicted.predicted_quality)),
        mean_rank_correlation=np.nanmean(correlations))

@call_parse
def main(
    results:Annotated[str,dict(opt=True,required=True)], # Consolidated sweep results with fitted schema and target summaries
    output_dir:str="meta/sweep_advisor",            # Advisor matrices, evaluations, and models
    exclude_csv:str="tools/results/datasets.csv",   # README dataset groups held out from advisor training
    seed:int=42,                                     # Forest seed
    trees:int=None,                                  # Advisor trees; defaults to FastForest's rule
    quick:bool=False,                                # Train continuous advisors without held-out evaluation
):
    "Fit and group-evaluate sweep advisors using continuous and categorical hyperparameter representations."
    root = Path(__file__).parents[1]
    rows = pd.read_csv(root/results, low_memory=False)
    exclusions = pd.read_csv(root/exclude_csv).meta_group.dropna().unique()
    rows = rows[~rows.source_group.isin(exclusions)].copy()
    if rows.empty: raise ValueError("No sweep results remain after exclusions")
    rows["relative_quality"] = _relative_targets(rows)
    sweep_labels = {
        "regression":["defaults", "split_prior_rows=3", "bootstrap_max=240000", "min_node_size=64",
            "split_prior_rows=8", "max_features=0.6", "max_node_samples=160", "replacement=false"],
        "classification":["defaults", "max_node_samples=2560", "replacement=false", "max_features=sqrt",
            "class_weight_power=0.5", "min_node_size=64", "max_features=1", "random_splitter=true"]}
    inputs = {"continuous":[]}
    if not quick: inputs["categorical"] = []
    for task,data in rows.groupby("task", sort=False):
        labels = None if quick else sweep_labels[task]
        for encoding,groups in inputs.items():
            X = advisor_features(data, encoding=="categorical", task, labels)
            groups.append((task,data,labels,X))
    output = root/output_dir
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"source_group":sorted(exclusions)}).to_csv(output/"held_out.csv", index=False)
    def fit(X, y): return FastForest(seed=seed, n_trees=trees).fit(X, y)

    summaries = []
    for encoding,groups in inputs.items():
        matrices,predictions,selections = [],[],[]
        for task,data,labels,X in groups:
            matrices.append(pd.concat([data[["dataset", "task", "label", "relative_quality"]], X], axis=1))
            if quick:
                summaries.append(dict(task=task, encoding=encoding, context_vectors=False, datasets=data.dataset.nunique()))
            else:
                predicted,selected = _evaluate(data, X, encoding, labels, fit)
                predictions.append(predicted)
                selections.append(selected)
                summaries.append(_summary(task, encoding, predicted, selected))
            fit(X, data.relative_quality).save(output/f"{task}_{encoding}.ffm")
        pd.concat(matrices, ignore_index=True).to_csv(output/f"features_{encoding}.csv", index=False)
        if not quick:
            pd.concat(predictions, ignore_index=True).to_csv(output/f"predictions_{encoding}.csv", index=False)
            pd.concat(selections, ignore_index=True).to_csv(output/f"selection_{encoding}.csv", index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(output/"summary.csv", index=False)
    print(summary.to_string(index=False, float_format=lambda value:f"{value:.4f}"))
    print(f"saved advisor artifacts to {output}")
