import statistics,subprocess,tempfile,timeit
from pathlib import Path

import numpy as np
from fastcore.script import call_parse
from fastforest.datasets import Dataset,load_data,split_indices

def _run(*args): subprocess.run(args, check=True, stdout=subprocess.DEVNULL)

def _arrow(path, values, names):
    csv = path.with_suffix(".csv")
    np.savetxt(csv, values, delimiter=",", header=",".join(names), comments="")
    _run("fastforest", "convert", csv, "--output", path)
    return path

def _bench(command, repeats):
    _run(*command)
    return statistics.median(timeit.repeat(lambda: _run(*command), number=1, repeat=repeats))

@call_parse
def main(
    repeats:int=20, # Timed CLI invocations; the median is reported
    data_home:str=".data", # sklearn download/cache directory
):
    "Time Arrow CLI prediction on one row and on the full Concrete Strength validation set."
    _,X,y,_,_ = load_data(Dataset.concrete, data_home)
    train,valid,_ = split_indices(Dataset.concrete, X, None)
    names = [f"x{i}" for i in range(X.shape[1])]
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        model,output = directory/"concrete.ffm",directory/"prediction.arrow"
        train_arrow = _arrow(directory/"train.arrow", np.column_stack((X[train], y[train])), names+["strength"])
        _run("fastforest", "fit", train_arrow, "--target", "strength", "--task", "regression", "--output", model)
        def predict(rows):
            path = _arrow(directory/"valid.arrow", X[rows], names)
            return _bench(("fastforest", "predict", model, path, "--output", output), repeats)
        one,all_rows = predict(valid[:1]),predict(valid)
    print(f"Concrete Strength, Arrow IPC: 1 validation row {one*1e3:.1f} ms; all {len(valid)} rows {all_rows*1e3:.1f} ms")
