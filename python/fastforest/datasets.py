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
    "bluebook", "bluebook_raw", "walmart", "walmart_raw", "ashrae", "rossmann",
    "emotions", "foodtruck", "birds", "water_quality", "scene", "yeast", "yelp", "corel16k001", "mediamill",
    "nus_wide", "stackoverflow_2024", "diabetes_meds")

def _openml(data_id, as_frame=True):
    return partial(fetch_openml, data_id=data_id, return_X_y=True, as_frame=as_frame)

_amlb = {
    Dataset.click:("click_prediction_small", "Click Prediction Small", 42733),
    Dataset.shuttle:("shuttle", "Statlog Shuttle", 40685),
    Dataset.airlines:("airlines", "Airlines Delay", 41672),
    Dataset.higgs:("higgs", "HIGGS", 42769),
    Dataset.kddcup99:("kddcup99", "KDD Cup 1999", 42746),
}

_multilabel = {Dataset.emotions:("emotions", "Emotions"), Dataset.foodtruck:("foodtruck", "Foodtruck"),
    Dataset.birds:("birds", "Birds"), Dataset.water_quality:("water-quality", "Water Quality"),
    Dataset.scene:("scene", "Scene"), Dataset.yeast:("yeast", "Yeast"), Dataset.yelp:("yelp", "Yelp"),
    Dataset.corel16k001:("corel16k001", "Corel16k001"), Dataset.mediamill:("mediamill", "Mediamill"),
    Dataset.nus_wide:("nus-wide-cvladplus", "NUS-WIDE cVLAD+"),
    Dataset.stackoverflow_2024:("stackoverflow-2024", "Stack Overflow 2024"),
    Dataset.diabetes_meds:("diabetes-meds", "Diabetes 130 Medications")}
_multilabel_url = "https://huggingface.co/datasets/imodels/multitask-tabular-datasets/resolve/main"
_nus_wide_url = "https://media.githubusercontent.com/media/mrapp-ke/Boomer-Datasets/main/nus-wide-cvladplus.arff"
_so24_url = "https://huggingface.co/datasets/yeper/stack-overflow-developer-survey/resolve/main/survey_2024.parquet"
_SO24_FEATURES = ("MainBranch", "Age", "RemoteWork", "EdLevel", "YearsCode", "YearsCodePro", "DevType", "OrgSize",
    "PurchaseInfluence", "BuildvsBuy", "Country", "Currency", "SOVisitFreq", "SOAccount", "SOPartFreq", "SOComm",
    "AISelect", "AISent", "AIAcc", "AIComplex", "AIThreat", "TBranch", "ICorPM", "WorkExp",
    *(f"Knowledge_{i}" for i in range(1, 10)), *(f"Frequency_{i}" for i in range(1, 4)),
    "TimeSearching", "TimeAnswering", "ProfessionalCloud", "ProfessionalQuestion", "Industry", "JobSat",
    "ConvertedCompYearly", *(f"JobSatPoints_{i}" for i in (1, 4, 5, 6, 7, 8, 9, 10, 11)))
_DIABETES_MEDS_FEATURES = ("race", "gender", "age", "weight", "admission_type_id", "discharge_disposition_id",
    "admission_source_id", "time_in_hospital", "payer_code", "medical_specialty", "num_lab_procedures", "num_procedures",
    "number_outpatient", "number_emergency", "number_inpatient", "diag_1", "diag_2", "diag_3", "number_diagnoses",
    "max_glu_serum", "A1Cresult")
_DIABETES_MEDS_INT = ("time_in_hospital", "num_lab_procedures", "num_procedures", "number_outpatient",
    "number_emergency", "number_inpatient", "number_diagnoses")
_DIABETES_MEDS_TARGETS = ("insulin", "metformin", "glipizide", "glyburide", "pioglitazone", "rosiglitazone",
    "glimepiride", "repaglinide", "glyburide-metformin", "nateglinide", "acarbose")

_classification = frozenset((Dataset.covertype, Dataset.adult, Dataset.bank, Dataset.sf_police, *_amlb))
_raw_dates = {Dataset.bluebook_raw:Dataset.bluebook, Dataset.walmart_raw:Dataset.walmart}
_orders = {Dataset.bluebook:"saledate", Dataset.walmart:"Date",
    Dataset.rossmann:"Date", Dataset.ashrae:"timestamp", Dataset.sf_police:"Dates"}

def dataset_task(dataset):
    "Return the dataset's modelling task without loading it."
    dataset = Dataset(dataset)
    if dataset in _multilabel: return "multilabel"
    return "classification" if dataset in _classification else "regression"

def order_column(dataset):
    "Return the chronological feature used by a canonical time split, or None."
    return _orders.get(Dataset(_raw_dates.get(dataset, dataset)))

_sgemm_url = "https://archive.ics.uci.edu/static/public/440/sgemm%2Bgpu%2Bkernel%2Bperformance.zip"
_diabetes_url = "https://archive.ics.uci.edu/static/public/296/diabetes%2B130-us%2Bhospitals%2Bfor%2Byears%2B1999-2008.zip"
_beyond_metadata = "https://raw.githubusercontent.com/autogluon/tabarena/main/packages/tabarena/src/tabarena/benchmark/task/metadata/sources/data/BeyondArena_tasks_metadata.csv"

def _cached_file(url, path):
    "Download `url` to `path` on the first request and return the cached path."
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path

def beyond_manifest(path, include_text=False):
    "Load the canonical BeyondArena split (repeat 0, fold 0) for each dataset, excluding semantic text by default."
    tasks = pd.read_csv(_cached_file(_beyond_metadata, path))
    keep = (tasks.repeat == 0)&(tasks.fold == 0)
    if not include_text: keep &= ~tasks.has_text
    tasks = tasks[keep].reset_index(drop=True)
    tasks["dataset"] = tasks.tabarena_task_name
    tasks["source_group"] = tasks.dataset_name
    tasks["task"] = np.where(tasks.is_classification, "classification", "regression")
    tasks["rows"],tasks["features"] = tasks.num_instances,tasks.num_features
    tasks["uuid"] = tasks.data_foundry_uri.str.rsplit("/", n=1).str[-1]
    tasks["collection"] = "beyondarena"
    return tasks

def _select_tasks(tasks, spec):
    if not spec: return tasks
    names = {name for name in map(str.strip, spec.split(",")) if name}
    return tasks[tasks.dataset_name.isin(names) | tasks.dataset.isin(names)]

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
        with urllib.request.urlopen(_sgemm_url) as source, zipfile.ZipFile(io.BytesIO(source.read())) as archive:
            archive.extract(csv_path.name, cache_dir)
    data = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=np.float32)
    return data[:,:14],np.log1p(data[:,14:].mean(axis=1))

def load_diabetes(data_home):
    "Load the UCI Diabetes 130-US Hospitals data as mixed raw columns."
    with zipfile.ZipFile(_cached_file(_diabetes_url, Path(data_home)/"diabetes-130.zip")) as archive:
        with archive.open(_zip_member(archive, "diabetic_data.csv")) as src: data = pd.read_csv(src, dtype=str, keep_default_na=False)
    y = data.pop("time_in_hospital").astype(np.float32).to_numpy()
    X = data.drop(columns=["encounter_id", "patient_nbr", "readmitted"])
    return X,y

def amlb_slug(name): return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")

def valid_parquet(path):
    try: pq.read_metadata(path); return True
    except (OSError,ValueError): return False

class AmlbDataset:
    "An OpenML table in the local AMLB cache. Only fetch() accesses the network."
    def __init__(self, folder, openml_id=None):
        self.folder,self.openml_id = Path(folder),openml_id
        self.data = self.folder/"data.pq"
        self.task = self.folder/"task.json"

    def missing(self):
        "Mirror files needed to complete the cache, including feature and quality metadata."
        def absent(name):
            path = self.folder/name
            return not path.is_file() or not path.stat().st_size
        files = [name for name in ("metadata.json", "features.json", "qualities.json") if absent(name)]
        if not valid_parquet(self.data): files.append("tables/data.pq")
        return files

    def fetch(self):
        "Download missing files from the OpenML mirror, leaving valid cached Parquet in place."
        if self.openml_id is None: raise ValueError("an OpenML dataset ID is required to fetch")
        self.folder.mkdir(parents=True, exist_ok=True)
        base = f"https://gitlab.com/data/d/openml/{self.openml_id}/-/raw/master/dataset"
        for name in self.missing():
            path = self.folder/Path(name).name
            part = _download_stream(f"{base}/{name}", path, timeout=60)
            if path == self.data and not valid_parquet(part): raise ValueError("mirror file is not valid Parquet")
            part.replace(path)

    def _target(self, target):
        if isinstance(target, str) and target: return target
        with (self.folder/"metadata.json").open() as f: return json.load(f)["data_set_description"].get("default_target_attribute")

    def ready(self, target=None):
        "Can the cached table supply this target or the default column in metadata.json?"
        try: return self._target(target) in pq.read_schema(self.data).names
        except (OSError, ValueError, KeyError): return False

    def load(self, target=None):
        "Read local features and target. An explicit column overrides the metadata."
        target = self._target(target)
        frame = pd.read_parquet(self.data)
        if not target or target not in frame: raise ValueError(f"invalid target {target!r}")
        y = frame.pop(target)
        return frame,y

def amlb(dataset, data_home=".data"):
    "Return an AMLB cache handle for a named benchmark dataset."
    slug,_,openml_id = _amlb[dataset]
    return AmlbDataset(Path(data_home)/"meta_benchmark"/"amlb"/slug, openml_id)

def load_amlb(dataset, data_home):
    "Load one locally cached AMLB table with its OpenML target metadata."
    return amlb(dataset, data_home).load()

def _download_stream(url, path, timeout=180):
    part = Path(path).with_suffix(Path(path).suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent":"fastforest/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as src, open(part, "wb") as dst:
        while chunk := src.read(1024*1024): dst.write(chunk)
    return part

def _build_nus_wide(path):
    from scipy.io import arff
    part = _download_stream(_nus_wide_url, path)
    data,meta = arff.loadarff(part)
    part.unlink()
    names = meta.names()
    cols = {name:data[name].astype(np.float32) for name in names[:128]}
    cols.update({f"{name}__target":(data[name] == b"1").astype(np.uint8) for name in names[128:]})
    pd.DataFrame(cols).to_parquet(path, index=False)

def _build_stackoverflow_2024(path):
    part = _download_stream(_so24_url, path)
    raw = pd.read_parquet(part)
    part.unlink()
    raw = raw[raw["LanguageHaveWorkedWith"].notna()].reset_index(drop=True)
    out = raw[list(_SO24_FEATURES)].copy()
    for col in out.columns:
        if pd.api.types.is_numeric_dtype(out[col]): out[col] = out[col].astype(np.float32)
    dummies = raw["LanguageHaveWorkedWith"].str.get_dummies(sep=";").astype(np.uint8)
    dummies = dummies[dummies.sum().sort_values(ascending=False).index]
    dummies.columns = [f"{col}__target" for col in dummies.columns]
    pd.concat([out, dummies], axis=1).to_parquet(path, index=False)

def _build_diabetes_meds(path, data_home):
    with zipfile.ZipFile(_cached_file(_diabetes_url, Path(data_home)/"diabetes-130.zip")) as archive:
        with archive.open(_zip_member(archive, "diabetic_data.csv")) as src: raw = pd.read_csv(src, dtype=str, keep_default_na=False)
    out = raw[list(_DIABETES_MEDS_FEATURES)].replace("?", None)
    for col in _DIABETES_MEDS_INT: out[col] = out[col].astype(np.int32)
    for col in _DIABETES_MEDS_TARGETS: out[f"{col}__target"] = (raw[col] != "No").astype(np.uint8)
    out.to_parquet(path, index=False)

def load_multilabel(dataset, data_home):
    "Load one cached multi-label dataset as `(X, Y)` DataFrames, downloading Parquet on first use."
    ds = Dataset(dataset)
    slug = _multilabel[ds][0]
    path = Path(data_home)/"multilabel"/f"{slug}.pq"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        if ds == Dataset.nus_wide: _build_nus_wide(path)
        elif ds == Dataset.stackoverflow_2024: _build_stackoverflow_2024(path)
        elif ds == Dataset.diabetes_meds: _build_diabetes_meds(path, data_home)
        else:
            part = _download_stream(f"{_multilabel_url}/{slug}.csv", path, timeout=60)
            pd.read_csv(part, low_memory=False).to_parquet(path, index=False)
            part.unlink()
    df = pd.read_parquet(path)
    targets = [col for col in df.columns if col.endswith("__target")]
    features = [col for col in df.columns if not col.endswith("__target")]
    Y = df[targets].astype(np.uint8)
    Y.columns = [col[:-len("__target")] for col in targets]
    return df[features],Y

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
    **{dataset:(name, partial(load_amlb, dataset)) for dataset,(_,name,_) in _amlb.items()},
    **{dataset:(name, partial(load_multilabel, dataset)) for dataset,(_,name) in _multilabel.items()},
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

def split_indices(
    dataset, # `Dataset` member
    X, # Features, used by date-based splits
    y, # Classification labels for stratification; None for regression
    seed=42, # Random state for sampling and splitting
    *,
    max_rows=None, # Total row cap including validation
    split_seed=None, # Override the 80/20 split seed independently of sampling
):
    "Return the dataset's canonical training and validation row indexes."
    dataset = _raw_dates.get(dataset, dataset)
    n = len(X)
    if dataset == Dataset.bluebook:
        holdout = 12_000
        cut = n - holdout
        size = cut if max_rows is None else min(n, max_rows) - holdout
        if size < 1: raise ValueError(f"Blue Book needs more than {holdout:,} rows including validation")
        train = np.arange(cut) if size == cut else np.random.default_rng(seed).choice(cut, size, replace=False)
        return train,np.arange(cut, n),f"final {holdout:,} rows"
    idx = np.arange(n)
    if max_rows is not None and max_rows < n:
        if max_rows < 2: raise ValueError("max_rows must be at least 2")
        idx,_ = train_test_split(idx, train_size=max_rows, random_state=seed, stratify=y)
        if y is not None: y = np.asarray(y)[idx]
    if column := order_column(dataset):
        dates = X[column]
        if len(idx) < n: dates = dates.iloc[idx]
        if dataset == Dataset.ashrae:
            test = np.asarray(dates >= "2016-12-01 00:00:00")
            return idx[~test],idx[test],"December 2016"
        dates = pd.to_datetime(dates)
        if dataset == Dataset.walmart: cutoff,split = np.sort(dates.unique())[-12],"final 12 weeks"
        elif dataset == Dataset.rossmann: cutoff,split = dates.max()-pd.Timedelta(weeks=6),"final 6 weeks"
        else: cutoff,split = dates.quantile(.9),"final 10%"
        return idx[dates < cutoff],idx[dates >= cutoff],split
    train,test = train_test_split(idx, test_size=.2, random_state=seed if split_seed is None else split_seed, stratify=y)
    return train,test,"one 80/20 split"
