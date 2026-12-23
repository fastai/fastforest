"Benchmark dataset loading and canonical train/validation splits."
import io,json,re,urllib.request,zipfile
from functools import partial
from pathlib import Path

import numpy as np,pandas as pd
import pyarrow.parquet as pq
from fastcore.utils import str_enum
from sklearn.datasets import fetch_california_housing,fetch_covtype,fetch_openml
from sklearn.model_selection import train_test_split

Dataset = str_enum("Dataset", "california", "concrete", "sgemm", "diamonds", "allstate", "diabetes", "covertype",
    "adult", "bank", "click", "shuttle", "airlines", "higgs", "kddcup99", "sf_police",
    "bluebook", "bluebook_raw", "walmart", "walmart_raw", "ashrae", "rossmann")

def _openml(data_id, as_frame=True):
    return partial(fetch_openml, data_id=data_id, return_X_y=True, as_frame=as_frame)

_amlb = {
    Dataset.click:("click_prediction_small", "Click Prediction Small"),
    Dataset.shuttle:("shuttle", "Statlog Shuttle"),
    Dataset.airlines:("airlines", "Airlines Delay"),
    Dataset.higgs:("higgs", "HIGGS"),
    Dataset.kddcup99:("kddcup99", "KDD Cup 1999"),
}

_classification = frozenset((Dataset.covertype, Dataset.adult, Dataset.bank, Dataset.sf_police, *_amlb))
_raw_dates = {Dataset.bluebook_raw:Dataset.bluebook, Dataset.walmart_raw:Dataset.walmart}
_orders = {Dataset.bluebook:"saledate", Dataset.walmart:"Date",
    Dataset.rossmann:"Date", Dataset.ashrae:"timestamp", Dataset.sf_police:"Dates"}

def dataset_task(dataset):
    "Return the dataset's modelling task without loading it."
    return "classification" if Dataset(dataset) in _classification else "regression"

def order_column(dataset):
    "Return the chronological feature used by a canonical time split, or None."
    return _orders.get(Dataset(_raw_dates.get(dataset, dataset)))

_sgemm_url = "https://archive.ics.uci.edu/static/public/440/sgemm%2Bgpu%2Bkernel%2Bperformance.zip"
_diabetes_url = "https://archive.ics.uci.edu/static/public/296/diabetes%2B130-us%2Bhospitals%2Bfor%2Byears%2B1999-2008.zip"
_beyond_metadata = "https://raw.githubusercontent.com/autogluon/tabarena/main/packages/tabarena/src/tabarena/benchmark/task/metadata/sources/data/BeyondArena_tasks_metadata.csv"

def beyond_manifest(path, include_text=False):
    "Load one canonical split per BeyondArena dataset."
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(_beyond_metadata, path)
    tasks = pd.read_csv(path)
    tasks = tasks[(tasks.repeat == 0)&(tasks.fold == 0)].copy()
    if not include_text: tasks = tasks[~tasks.has_text]
    tasks["dataset"] = tasks.tabarena_task_name
    tasks["source_group"] = tasks.dataset_name
    tasks["task"] = np.where(tasks.is_classification, "classification", "regression")
    tasks["rows"],tasks["features"] = tasks.num_instances,tasks.num_features
    tasks["uuid"] = tasks.data_foundry_uri.str.rsplit("/", n=1).str[-1]
    tasks["collection"] = "beyondarena"
    return tasks.reset_index(drop=True)

def _cached_zip(url, data_home, name):
    "Download and cache a zip archive."
    path = Path(data_home)/name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path

def _zip_member(archive, suffix):
    "Find a zip member by its case-insensitive filename suffix."
    matches = [name for name in archive.namelist() if name.lower().endswith(suffix.lower())]
    if len(matches) != 1: raise ValueError(f"expected one {suffix!r} in archive, found {matches}")
    return matches[0]

def load_sgemm(data_home):
    "Load and cache the UCI SGEMM GPU kernel performance dataset."
    cache_dir = Path(data_home)/"sgemm_gpu"
    csv_path = cache_dir/"sgemm_product.csv"
    if not csv_path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        zip_path = cache_dir/"sgemm.zip"
        urllib.request.urlretrieve(_sgemm_url, zip_path)
        with zipfile.ZipFile(zip_path) as archive,archive.open("sgemm_product.csv") as src,open(csv_path, "wb") as dst:
            dst.write(src.read())
        zip_path.unlink()
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=np.float32)
    return data[:,:14],np.log1p(data[:,14:].mean(axis=1))

def load_diabetes(data_home):
    "Load the UCI Diabetes 130-US Hospitals data as mixed raw columns."
    with zipfile.ZipFile(_cached_zip(_diabetes_url, data_home, "diabetes-130.zip")) as archive:
        with archive.open(_zip_member(archive, "diabetic_data.csv")) as src: data = pd.read_csv(src, dtype=str, keep_default_na=False)
    y = data.pop("time_in_hospital").astype(np.float32).to_numpy()
    X = data.drop(columns=["encounter_id", "patient_nbr", "readmitted"])
    return X,y

def amlb_slug(name): return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")

def valid_parquet(path):
    try: pq.read_metadata(path); return True
    except (OSError,ValueError): return False

def load_amlb(dataset, data_home):
    "Load one locally cached AMLB table with its OpenML target metadata."
    folder = Path(data_home)/"meta_benchmark"/"amlb"/_amlb[dataset][0]
    frame = pd.read_parquet(folder/"data.pq")
    with open(folder/"metadata.json") as handle: target = json.load(handle)["data_set_description"]["default_target_attribute"]
    return frame.drop(columns=target),frame[target]

def load_ashrae(data_home):
    "Load the supplied meter, building, and weather tables without feature engineering."
    folder = Path(data_home)/"ashrae"
    paths = {name:folder/f"{name}.csv" for name in ("train", "building_metadata", "weather_train")}
    if not all(path.exists() for path in paths.values()): raise FileNotFoundError(f"download the ASHRAE competition files to {folder}")
    train = pd.read_csv(paths["train"], dtype={"building_id":"uint16", "meter":"uint8", "meter_reading":"float32"})
    buildings = pd.read_csv(paths["building_metadata"], dtype={"site_id":"uint8", "building_id":"uint16", "primary_use":"category",
        "square_feet":"float32", "year_built":"float32", "floor_count":"float32"})
    weather = pd.read_csv(paths["weather_train"], dtype={"site_id":"uint8", "air_temperature":"float32", "cloud_coverage":"float32",
        "dew_temperature":"float32", "precip_depth_1_hr":"float32", "sea_level_pressure":"float32", "wind_direction":"float32", "wind_speed":"float32"})
    y = np.log1p(train.pop("meter_reading").to_numpy(dtype=np.float32))
    X = train.merge(buildings, on="building_id", how="left", validate="many_to_one")
    X = X.merge(weather, on=["site_id", "timestamp"], how="left", validate="many_to_one")
    X["timestamp"] = pd.Categorical(X.timestamp, ordered=True)
    return X,y

def _load_bluebook(data_home):
    path = Path(data_home)/"bluebook"/"TrainAndValid.csv"
    if not path.exists(): raise FileNotFoundError(f"download the Kaggle Blue Book TrainAndValid.csv to {path}")
    X = pd.read_csv(path, low_memory=False, keep_default_na=False)
    y = np.log(X.pop("SalePrice").to_numpy(dtype=np.float32))
    return X,y

def _load_walmart(data_home):
    folder = Path(data_home)/"walmart"
    paths = [folder/name for name in ("train.csv", "features.csv", "stores.csv")]
    if not all(path.exists() for path in paths): raise FileNotFoundError(f"download the Walmart train, features, and stores CSVs to {folder}")
    train,features,stores = (pd.read_csv(path) for path in paths)
    X = train.merge(features, on=["Store", "Date", "IsHoliday"], validate="many_to_one").merge(stores, on="Store", validate="many_to_one")
    y = X.pop("Weekly_Sales").to_numpy(dtype=np.float32)
    return X,y

def _load_rossmann(data_home):
    folder = Path(data_home)/"rossmann"
    paths = [folder/name for name in ("train.csv", "store.csv")]
    if not all(path.exists() for path in paths): raise FileNotFoundError(f"download the Rossmann train and store CSVs to {folder}")
    train = pd.read_csv(paths[0], dtype={"StateHoliday":str})
    stores = pd.read_csv(paths[1])
    train = train[train.Sales > 0].drop(columns="Customers")
    y = np.log1p(train.pop("Sales").to_numpy(dtype=np.float32))
    X = train.merge(stores, on="Store", how="left", validate="many_to_one")
    return X,y

_rossmann_missing = ("CompetitionDistance", "CompetitionOpenSinceMonth", "CompetitionOpenSinceYear",
    "Promo2SinceWeek", "Promo2SinceYear", "PromoInterval")

def _load_sf_police(data_home):
    path = Path(data_home)/"sf_police"/"sf-crime.zip"
    if not path.exists(): raise FileNotFoundError(f"download the Kaggle sf-crime competition zip to {path}")
    with zipfile.ZipFile(path) as archive: X = pd.read_csv(io.BytesIO(archive.read("train.csv.zip")), compression="zip")
    y = X.pop("Category").to_numpy()
    X = X.drop(columns=["Descript", "Resolution"])
    return X,y

_loaders = {
    **{dataset:(name, partial(load_amlb, dataset)) for dataset,(_,name) in _amlb.items()},
    Dataset.concrete:("Concrete Compressive Strength", _openml(44959, as_frame=False)),
    Dataset.diamonds:("Diamonds", _openml(42225)),
    Dataset.allstate:("Allstate Claims Severity", _openml(42571)),
    Dataset.adult:("Adult Census Income", _openml(1590)),
    Dataset.bank:("Bank Marketing", _openml(1461)),
    Dataset.rossmann:("Rossmann Store Sales", _load_rossmann),
    Dataset.california:("California Housing", partial(fetch_california_housing, return_X_y=True)),
    Dataset.covertype:("Covertype", partial(fetch_covtype, return_X_y=True)),
    Dataset.sgemm:("SGEMM GPU Kernel Performance", load_sgemm),
    Dataset.diabetes:("Diabetes 130-US Hospitals", load_diabetes),
    Dataset.bluebook:("Blue Book for Bulldozers", _load_bluebook),
    Dataset.walmart:("Walmart Store Sales", _load_walmart),
    Dataset.ashrae:("ASHRAE Great Energy Predictor III", load_ashrae),
    Dataset.sf_police:("SF Crime", _load_sf_police),
}

def load_data(dataset, data_home):
    "Return the dataset name, features, target, missing-value rules and modelling task."
    source = _raw_dates.get(dataset, dataset)
    if source not in _loaders: raise ValueError(f"unknown dataset: {dataset}")
    name,loader = _loaders[source]
    if source != dataset: name += " (raw date)"
    X,y = loader(data_home=data_home)
    missing = dict.fromkeys(_rossmann_missing, np.nan) if dataset == Dataset.rossmann else None
    return name,X,y,missing,dataset_task(dataset)

def _rows(X, indexes): return X.iloc[indexes] if hasattr(X, "iloc") else X[indexes]

def split_indices(
    dataset, # `Dataset` member
    X, # Features, used by date-based splits
    y, # Classification labels for stratification; None for regression
    seed=42, # Random state for the default 80/20 split
):
    "Return the dataset's canonical training and validation row indexes."
    dataset = _raw_dates.get(dataset, dataset)
    idx = np.arange(len(X))
    if dataset == Dataset.bluebook: return idx[:-12_000],idx[-12_000:],"final 12,000 rows"
    if dataset == Dataset.walmart:
        dates = pd.to_datetime(X.Date)
        cutoff = np.sort(dates.unique())[-12]
        return idx[dates < cutoff],idx[dates >= cutoff],"final 12 weeks"
    if dataset == Dataset.rossmann:
        dates = pd.to_datetime(X.Date)
        cutoff = dates.max()-pd.Timedelta(weeks=6)
        return idx[dates < cutoff],idx[dates >= cutoff],"final 6 weeks"
    if dataset == Dataset.ashrae:
        test = np.asarray(X.timestamp >= "2016-12-01 00:00:00")
        return idx[~test],idx[test],"December 2016"
    if dataset == Dataset.sf_police:
        dates = pd.to_datetime(X.Dates)
        cutoff = dates.quantile(.9)
        return idx[dates < cutoff],idx[dates >= cutoff],"final 10%"
    train,test = train_test_split(idx, test_size=.2, random_state=seed, stratify=y)
    return train,test,"one 80/20 split"
