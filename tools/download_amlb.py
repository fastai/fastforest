import asyncio,json,urllib.request
from pathlib import Path

from fastcore.parallel import parallel_async
from fastcore.script import call_parse
from fastforest.datasets import AmlbDataset,_download_stream,amlb_slug
from fastforest.tools import _read_csv,write_csv

OPENML_TASK_API = "https://www.openml.org/api/v1/json/task"

def _task_inputs(handle):
    return {item["name"]:item for item in json.load(handle)["task"]["input"]}

def _number(value):
    try: return int(float(value))
    except (TypeError,ValueError): return None

def _download(job, task_metadata):
    row,d = job
    if task_metadata or d.openml_id is None:
        url = f"{OPENML_TASK_API}/{row['task_id']}"
        if task_metadata and not d.task.exists():
            d.folder.mkdir(parents=True, exist_ok=True)
            _download_stream(url, d.task, timeout=60).replace(d.task)
        if d.openml_id is None:
            with d.task.open() if d.task.exists() else urllib.request.urlopen(url, timeout=60) as handle:
                d.openml_id = int(_task_inputs(handle)["source_data"]["data_set"]["data_set_id"])
    d.fetch()
    print(f"ready {row['name']}", flush=True)
    return d.openml_id

def _procedure(path):
    with path.open() as handle: procedure = _task_inputs(handle)["estimation_procedure"]["estimation_procedure"]
    params = {item["name"]:item.get("value") for item in procedure.get("parameter", [])}
    return dict(procedure=procedure["type"], repeats=_number(params.get("number_repeats")), folds=_number(params.get("number_folds")),
        percentage=params.get("percentage"), split_url=procedure.get("data_splits_url"))

def _write_procedures(jobs, path):
    summaries = [dict(task_id=row["task_id"], name=row["name"], **_procedure(d.task)) for row,d in jobs if d.task.exists()]
    write_csv(path, summaries)

@call_parse
def main(
    manifest:str="meta/amlb/datasets.csv", # Dataset name, dimensions, task, classes, and optional OpenML dataset ID
    output_dir:str=".data/meta_benchmark/amlb", # Download directory
    workers:int=8, # Concurrent downloads
    timeout:int=120, # Maximum seconds per dataset
    limit:int=None, # Optional number of pending datasets
    task_metadata:bool=True, # Cache OpenML task descriptions without downloading split files
    procedures_csv:str="meta/amlb/task_procedures.csv", # Compact summary of cached split procedures
):
    "Download AMLB datasets from the GitLab OpenML mirror. Use each manifest ID or look it up in the OpenML task."
    rows = _read_csv(manifest)
    for row in rows: row.setdefault("openml_id", "")
    jobs = [(row, AmlbDataset(Path(output_dir)/amlb_slug(row["name"]), _number(row["openml_id"]))) for row in rows]
    pending = [(row,d) for row,d in jobs if d.openml_id is None or d.missing() or task_metadata and not d.task.exists()]
    if limit is not None: pending = pending[:limit]
    results = asyncio.run(parallel_async(_download, pending, task_metadata, n_workers=workers, timeout=timeout, return_exceptions=True))
    complete = failed = 0
    for (row,d),result in zip(pending,results):
        if isinstance(result,Exception):
            failed += 1
            print(f"failed {row['name']}: {type(result).__name__}: {result}")
        else:
            row["openml_id"] = result
            complete += 1
    write_csv(manifest, rows)
    if task_metadata: _write_procedures(jobs, procedures_csv)
    print(f"{complete} complete · {failed} failed")
