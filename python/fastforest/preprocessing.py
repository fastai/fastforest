from dataclasses import dataclass

import numpy as np
import pyarrow as pa

@dataclass(frozen=True)
class ColumnInfo:
    "Fitted interpretation and encoding metadata for one logical column."
    name: str
    kind: str
    cardinality: int
    all_int: bool
    had_missing: bool
    median: object
    encoded_features: tuple
    input_indices: tuple # Positions in the original input table
    marker: object
    members: tuple = ()

    def observed(self, raw):
        "Return the nonmissing mask and the corresponding values in their fitted type."
        present = ~_missing_mask(raw, self.marker)
        values = raw[present].astype(np.float32 if self.kind=="numeric" else str)
        if self.all_int and np.all((values==np.trunc(values)) & (values>=-2**63) & (values<2**63)): values = values.astype(np.int64)
        return present,values

def _arrow_column(column):
    try: return pa.array(column)
    except (pa.ArrowInvalid, pa.ArrowTypeError): return pa.array([None if v is None else str(v) for v in column])

def _single_batch(table):
    if not len(table): raise ValueError("X must contain at least one row")
    return table.combine_chunks().to_batches(max_chunksize=len(table))[0]

def _arrow_batch(X, expected_names=None):
    "Convert a supported table to the single native Arrow boundary."
    if isinstance(X, pa.RecordBatch): batch = X
    elif isinstance(X, pa.Table): batch = _single_batch(X)
    elif getattr(X, "columns", None) is not None: batch = _single_batch(pa.Table.from_pandas(X, preserve_index=False))
    else:
        values = np.asarray(X)
        if values.ndim != 2: raise ValueError("X must be a two-dimensional array")
        names = expected_names or tuple(f"x{i}" for i in range(values.shape[1]))
        batch = pa.RecordBatch.from_arrays([_arrow_column(column) for column in values.T], names=names)
    if not batch.num_rows: raise ValueError("X must contain at least one row")
    names = tuple(str(name) for name in batch.schema.names)
    if len(set(names)) != len(names): raise ValueError("feature names must be unique")
    if expected_names is not None:
        if batch.num_columns != len(expected_names): raise ValueError(f"expected {len(expected_names)} features, got {batch.num_columns}")
        if names != expected_names: raise ValueError("prediction columns must match training columns")
    return batch,names

def _values(batch):
    "Keep Arrow nulls as None, distinct from floating-point NaNs."
    return np.asarray([column.to_pylist() for column in batch.columns], dtype=object).T

def _take_rows(X, indices):
    if indices is None: return X
    if hasattr(X, "iloc"): return X.iloc[indices]
    if isinstance(X, (pa.Table, pa.RecordBatch, pa.Array, pa.ChunkedArray)): return X.take(pa.array(indices))
    if isinstance(X, (list, tuple)): return [X[i] for i in indices]
    return np.asarray(X)[indices]

def _take_xy(X, y, indices): return _take_rows(X, indices),_take_rows(y, indices)

def _is_nan(value):
    try: return bool(np.isscalar(value) and np.isnan(value))
    except TypeError: return False

def _missing_mask(values, marker):
    if _is_nan(marker): return np.fromiter((v is None or _is_nan(v) for v in values), bool, len(values))
    return (values == None) | (values == marker)

def _markers(spec, names):
    result = [""]*len(names)
    if spec is None: return result
    if isinstance(spec, dict):
        for key,value in spec.items():
            idx = names.index(key) if isinstance(key, str) else int(key)
            if idx < 0 or idx >= len(names): raise ValueError(f"missing-value column {key!r} is out of range")
            result[idx] = value
        return result
    if len(spec) != len(names): raise ValueError("missing_values must have one value per column")
    return list(spec)

def _date_columns(spec, names):
    if not isinstance(spec, dict): raise TypeError("date_columns must be a dict of columns to formats")
    dates,seen = [],set()
    for selector,format in spec.items():
        index = _column_index(selector, names, "date")
        if index in seen: raise ValueError(f"date column {names[index]!r} is already configured")
        if not isinstance(format, str) or not format: raise TypeError(f"date column {names[index]!r} must have a non-empty format")
        seen.add(index)
        dates.append((index, format))
    return dates

def _column_index(selector, names, kind):
    if selector is None: return None
    try: index = names.index(selector) if isinstance(selector, str) else int(selector)
    except (TypeError,ValueError) as error: raise ValueError(f"unknown {kind} column {selector!r}") from error
    if index < 0 or index >= len(names): raise ValueError(f"{kind} column {selector!r} is out of range")
    return index

class _Encoder:
    def __init__(self, missing_values=None, date_columns=None, allow_new_missing=False, seed=None, stats=None, order=None, agreement_sample_rows=None, detrend=False):
        self.missing_values,self.date_columns = missing_values,date_columns
        self.allow_new_missing,self.seed,self.stats,self.order = allow_new_missing,seed,stats,order
        self.agreement_sample_rows,self.detrend = agreement_sample_rows,detrend

    def _set_inputs(self, names):
        self.input_names = names
        self.markers = _markers(self.missing_values, names)

    def fit_transform(self, X, *, y=None, y_class=None, y_multilabel=None):
        from ._core import Encoder as _NativeEncoder
        batch,names = _arrow_batch(X)
        self._set_inputs(names)
        dates = None if self.date_columns is None else _date_columns(self.date_columns, self.input_names)
        order = _column_index(self.order, self.input_names, "order")
        agreement_sample_rows = len(X) if self.agreement_sample_rows is None else min(len(X), self.agreement_sample_rows)
        native,ranked,self.trend = _NativeEncoder.fit(batch, self.markers, self.allow_new_missing, dates,
            self.seed, y, y_class, y_multilabel, stats=self.stats, order_column=order, agreement_sample_rows=agreement_sample_rows, detrend=self.detrend)
        self._set_native(native)
        return np.asarray(ranked)

    def _set_native(self, native):
        "Index the fitted schema by logical feature and by original input."
        self._native = native
        dates = dict(native.date_columns)
        self.date_columns = {self.input_names[i]:fmt for i,fmt in dates.items()}
        self.direct,self.bundles,self.analysis_groups = {},{},{}
        columns,self.has_statistics = [],False
        for name,numeric,cardinality,all_int,had_missing,median,encoded,indices in native.columns:
            i = indices[0]
            members = tuple(self.input_names[k] for k in indices) if len(indices)>1 else ()
            marker = None if members else np.nan if i in dates else self.markers[i]
            kind = "discarded" if not cardinality else "numeric" if numeric else "lexical"
            if all_int and median is not None: median = int(median)
            features = tuple(name if k == "ordered" else f"{name}_{k}{part+1 if part else ''}" for k,part in encoded)
            self.has_statistics |= any(k == "stat" for k,_ in encoded)
            col = ColumnInfo(name, kind, cardinality, all_int, had_missing, median, features, tuple(indices), marker, members)
            columns.append(col)
            if members: self.bundles[name] = col
            elif i not in dates: self.direct[i] = col
            self.analysis_groups[name if members else self.input_names[i]] = col.input_indices
        self.column_info = tuple(columns)
        self.names = tuple(c.name for c in columns)
        self.encoded_names = tuple(name for c in columns for name in c.encoded_features)
        self.encoded_to_raw = np.repeat(np.arange(len(columns)), [len(c.encoded_features) for c in columns])

    @classmethod
    def from_native(cls, native):
        "Reconstruct the Python adapter around a loaded native schema."
        result = cls(native.markers)
        result._set_inputs(tuple(native.input_names))
        result._set_native(native)
        return result

    def transform(self, X):
        batch,_ = _arrow_batch(X, self.input_names)
        return np.asarray(self._native.transform(batch))

    def predict(self, model, X, proba=False):
        "Transform and predict in bounded native row blocks."
        batch,_ = _arrow_batch(X, self.input_names)
        method = model.predict_proba_encoded if proba else model.predict_encoded
        return np.asarray(method(self._native, batch))

    def display(self, X):
        batch,_ = _arrow_batch(X, self.input_names)
        source = _values(batch)
        bundles = iter(self._native.bundle_values(batch))
        dates = iter(self._native.date_values(batch).T)
        result = np.empty((len(source), len(self.column_info)), dtype=object)
        for j,col in enumerate(self.column_info):
            i = col.input_indices[0]
            if col.members: raw = np.asarray(next(bundles), dtype=object)
            elif i in self.direct: raw = source[:,i]
            else: raw = next(dates)
            result[:,j] = raw
            if col.cardinality:
                present,values = col.observed(raw)
                result[present,j] = values
        return result

    def aggregate(self, values):
        result = np.zeros(values.shape[:-1]+(len(self.names),), dtype=values.dtype)
        for encoded,original in enumerate(self.encoded_to_raw): result[...,original] += values[...,encoded]
        return result
