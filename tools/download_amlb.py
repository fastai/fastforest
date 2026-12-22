import asyncio,json,urllib.request
from pathlib import Path

from fastcore.parallel import parallel_async
from fastcore.script import call_parse
from fastforest.datasets import amlb_slug,valid_parquet
from fastforest.tools import _read_csv,write_csv

OPENML_TASK_API = "https://www.openml.org/api/v1/json/task"

def _task_inputs(handle):
    return {item["name"]:item for item in json.load(handle)["task"]["input"]}

def _number(value):
    try: return int(float(value))
    except (TypeError,ValueError): return None

def _fetch(url, path):
    if path.suffix != ".pq" and path.exists() and path.stat().st_size: return
    part = path.with_suffix(path.suffix+".part")
    with urllib.request.urlopen(url, timeout=60) as response, open(part, "wb") as output:
        while chunk := response.read(1024*1024): output.write(chunk)
    part.replace(path)

def _download(item, output_dir, task_metadata):
    path = Path(output_dir)/amlb_slug(item["name"])
    path.mkdir(parents=True, exist_ok=True)
    dataset_id = int(float(item["openml_id"])) if item.get("openml_id") else None
    if task_metadata or dataset_id is None:
        task, url = path/"task.json", f"{OPENML_TASK_API}/{item['task_id']}"
        if task_metadata: _fetch(url, task)
        if dataset_id is None:
            with task.open() if task.exists() else urllib.request.urlopen(url, timeout=60) as handle:
                dataset_id = int(_task_inputs(handle)["source_data"]["data_set"]["data_set_id"])
    if not valid_parquet(path/"data.pq"):
        base = f"https://gitlab.com/data/d/openml/{dataset_id}/-/raw/master/dataset"
        for name in ("metadata.json","features.json","qualities.json"): _fetch(f"{base}/{name}", path/name)
        _fetch(f"{base}/tables/data.pq", path/"data.pq")
        if not valid_parquet(path/"data.pq"): raise ValueError("mirror file is not valid Parquet")
    print(f"ready {item['name']}", flush=True)
    return dataset_id

def _procedure(path):
    with path.open() as handle: procedure = _task_inputs(handle)["estimation_procedure"]["estimation_procedure"]
    params = {item["name"]:item.get("value") for item in procedure.get("parameter", [])}
    return dict(procedure=procedure["type"], repeats=_number(params.get("number_repeats")), folds=_number(params.get("number_folds")),
        percentage=params.get("percentage"), split_url=procedure.get("data_splits_url"))

def _write_procedures(rows, output_dir, path):
    summaries = []
    for row in rows:
        task_path = Path(output_dir)/amlb_slug(row["name"])/"task.json"
        if task_path.exists(): summaries.append(dict(task_id=row["task_id"], name=row["name"], **_procedure(task_path)))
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
    def pending_download(row):
        path = Path(output_dir)/amlb_slug(row["name"])
        return not row["openml_id"] or not valid_parquet(path/"data.pq") or task_metadata and not (path/"task.json").exists()
    pending = [row for row in rows if pending_download(row)]
    if limit is not None: pending = pending[:limit]
    results = asyncio.run(parallel_async(_download, pending, output_dir, task_metadata, n_workers=workers, timeout=timeout, return_exceptions=True))
    complete = failed = 0
    for row,result in zip(pending,results):
        if isinstance(result,Exception):
            failed += 1
            print(f"failed {row['name']}: {type(result).__name__}: {result}")
        else:
            row["openml_id"] = result
            complete += 1
    write_csv(manifest, rows)
    if task_metadata: _write_procedures(rows, output_dir, procedures_csv)
    print(f"{complete} complete · {failed} failed")
