use std::{collections::{HashMap, HashSet}, sync::Arc};

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int32Type};
use arrow_array::{Array, RecordBatch};
use arrow_cast::cast;
use arrow_cast::display::{ArrayFormatter, FormatOptions, array_value_to_string};
use arrow_schema::DataType;
use chrono::{DateTime, Datelike, NaiveDate, NaiveDateTime, NaiveTime, Timelike};
use ndarray::{Array2, ArrayView2};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::projection::{Projection, TrainingData};
use crate::{ForestError, SavedValue};

const DATE_PARTS: [&str; 16] = [
    "Year", "Month", "Week", "Day", "Dayofweek", "Dayofyear", "Is_month_end", "Is_month_start", "Is_quarter_end", "Is_quarter_start", "Is_year_end",
    "Is_year_start", "Hour", "Minute", "Second", "Elapsed",
];
const MIN_STAT_CARDINALITY: usize = 6;
const BUNDLE_SAMPLE_ROWS: usize = 10_000;
const MAX_BUNDLE_CHANCE: f64 = 1e-6;
const MAX_RELIABILITY_SAMPLE: usize = 40_000;

fn date_formats() -> Vec<String> {
    const BASES: [&str; 15] = [
        "%Y-%m-%d", "%Y/%m/%d", "%m/%d/%Y", "%d/%m/%Y", "%m-%d-%Y", "%d-%m-%Y", "%m/%d/%y", "%d/%m/%y", "%m-%d-%y", "%d-%m-%y", "%d-%b-%Y", "%d %b %Y",
        "%b %d, %Y", "%B %d, %Y", "%d %B %Y",
    ];
    const TIMES: [&str; 5] = [" %H:%M:%S", " %H:%M:%S%.f", " %H:%M", " %I:%M:%S %p", " %I:%M %p"];
    let mut formats = Vec::new();
    for base in BASES {
        formats.extend(TIMES.iter().map(|time| format!("{base}{time}")));
        formats.push(base.to_owned());
    }
    formats.extend(TIMES[..3].iter().map(|time| format!("%Y-%m-%dT{}", time.trim())));
    formats.extend([
        "%Y-%m-%dT%H:%M:%S%.f%z", "%Y-%m-%dT%H:%M:%S%z", "%Y%m%d%H%M%S", "%Y%m%d%H%M", "%Y%m%d", "%H:%M:%S", "%H:%M:%S%.f", "%H:%M", "%I:%M:%S %p", "%I:%M %p",
    ].into_iter().map(str::to_owned));
    formats
}

#[derive(Clone, Debug)]
pub(crate) enum RawColumn {
    Numeric(Vec<Option<f32>>), Text(Vec<Option<String>>), Categorical { codes: Vec<i32>, categories: Arc<[Option<String>]> },
    Bundle { codes: Vec<Option<u32>>, categories: Arc<[String]> }
}

impl RawColumn {
    fn len(&self) -> usize {
        match self {
            Self::Numeric(values) => values.len(), Self::Text(values) => values.len(), Self::Categorical { codes, .. } => codes.len(),
            Self::Bundle { codes, .. } => codes.len()
        }
    }

    fn into_simple(self) -> Self {
        match self {
            Self::Categorical { codes, categories } => Self::Text(codes.into_iter().map(|code| category(&categories, code).cloned()).collect()),
            simple => simple,
        }
    }

    fn missing(&self) -> Vec<bool> {
        match self {
            Self::Numeric(values) => values.iter().map(Option::is_none).collect(), Self::Text(values) => values.iter().map(Option::is_none).collect(),
            Self::Categorical { codes, categories } => codes.iter().map(|&code| category(categories, code).is_none()).collect(),
            Self::Bundle { codes, .. } => codes.iter().map(Option::is_none).collect()
        }
    }
}

/// The label that `code` stands for, or None where it is missing. A null has the code -1.
fn category(categories: &[Option<String>], code: i32) -> Option<&String> { categories.get(usize::try_from(code).ok()?)?.as_ref() }

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum Encoding { Ordered, Statistic(u8), Counter }

#[derive(Clone, Debug, Serialize, Deserialize)]
enum Values { Numeric(Vec<f32>), Text(Vec<String>), Categorical(Vec<String>) }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Column {
    name: String, values: Values, cardinality: usize, all_int: bool, median_numeric: Option<f32>, median_text: Option<String>, had_missing: bool,
    encodings: Vec<Encoding>, stats: Option<LevelStats>
}

impl Column {
    pub fn cardinality(&self) -> usize { self.cardinality }

    pub fn name(&self) -> &str { &self.name }

    pub fn is_numeric(&self) -> bool { matches!(self.values, Values::Numeric(_)) }

    pub fn all_int(&self) -> bool { self.all_int }

    pub fn had_missing(&self) -> bool { self.had_missing }

    pub fn median_numeric(&self) -> Option<f32> { self.median_numeric }

    pub fn median_text(&self) -> Option<&str> { self.median_text.as_deref() }

    pub fn encodings(&self) -> &[Encoding] { &self.encodings }
}

#[derive(Debug)]
struct FittedColumn { column: Column, encodings: Vec<FittedEncoding> }

#[derive(Debug)]
struct FittedEncoding { kind: Encoding, bounds: Vec<f32>, codes: FitCodes }

#[derive(Debug)]
enum FitCodes { Materialized(Arc<[u32]>), Projected { base: Arc<[u32]>, table: Vec<u32> } }

impl FitCodes {
    fn len(&self) -> usize { match self { Self::Materialized(codes) => codes.len(), Self::Projected { base, .. } => base.len() } }

    fn at(&self, row: usize) -> u32 { match self { Self::Materialized(codes) => codes[row], Self::Projected { base, table } => table[base[row] as usize] } }

    fn projected(&self, table: Vec<u32>) -> Self {
        match self {
            Self::Materialized(base) => Self::Projected { base: base.clone(), table },
            Self::Projected { base, table: first } => Self::Projected { base: base.clone(), table: first.iter().map(|&code| table[code as usize]).collect() },
        }
    }

    fn base_and_table(&self) -> (&Arc<[u32]>, Option<&[u32]>) {
        match self { Self::Materialized(base) => (base, None), Self::Projected { base, table } => (base, Some(table)) }
    }
}

impl FittedColumn {
    /// Each row's level in the column's order. The base codes tell apart dates whose elapsed seconds round to the same number.
    fn order(&self) -> Result<&FitCodes, ForestError> {
        self.encodings.first().map(|encoding| &encoding.codes).ok_or_else(|| invalid("order column must contain at least two distinct values"))
    }
}

#[derive(Clone)]
struct DateBase { codes: Arc<[u32]>, distinct: Arc<[NaiveDateTime]> }

enum ArrangedColumn<T> { Raw(RawColumn), DatePart { date: T, part: u8 } }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Encoder {
    columns: Vec<Column>, input_names: Vec<String>, input_columns: Vec<InputColumn>, allow_new_missing: bool, natural_sort: bool,
    /// Only training reads these, so a loaded encoder has none.
    #[serde(skip)] projections: Vec<Projection>,
}

/// Where a logical column's values come from in the input.
#[derive(Clone, Debug, Serialize, Deserialize)]
enum InputColumn { Direct(usize), Bundle { indices: Vec<usize>, categories: Vec<String> }, DatePart { index: usize, format: String, part: u8 } }

impl InputColumn {
    fn indices(&self) -> &[usize] {
        match self { Self::Direct(index) | Self::DatePart { index, .. } => std::slice::from_ref(index), Self::Bundle { indices, .. } => indices }
    }
}

fn invalid(message: impl Into<String>) -> ForestError { ForestError::new(message) }

/// The number that `marker` stands for in a numeric column. An integer marker matches only where the number holds it exactly, and a text marker only a number that prints the same.
fn numeric_marker(marker: &SavedValue) -> Option<f64> {
    if marker.kind == 1 { return Some(f64::NAN); }
    let value = marker.value.parse::<f64>().ok()?;
    let matches = match marker.kind {
        3 => (value as i64).to_string() == marker.value, 5 => value.to_string() == marker.value, kind => kind == 4 && !value.is_nan()
    };
    matches.then_some(value)
}

pub(crate) fn marker_matches(value: &str, marker: &SavedValue) -> bool {
    match marker.kind {
        0 => value.is_empty(), 1 => value.parse::<f64>().is_ok_and(f64::is_nan), 2 => value == if marker.value == "1" { "true" } else { "false" },
        3 => value.parse::<i64>().ok().is_some_and(|parsed| parsed.to_string() == marker.value),
        4 => value.parse::<f64>().ok() == marker.value.parse::<f64>().ok(), 5 => value == marker.value, _ => false
    }
}

/// Whether a column holds text, or dates and times that are read as text.
pub(crate) fn is_text(data_type: &DataType) -> bool {
    data_type.is_string() || matches!(data_type, DataType::Date32 | DataType::Date64 | DataType::Timestamp(_, _) | DataType::Time32(_) | DataType::Time64(_))
}

fn is_number(data_type: &DataType) -> bool { data_type.is_integer() || data_type.is_floating() || *data_type == DataType::Boolean }

fn text_values(array: &dyn Array, marker: &SavedValue) -> Result<Vec<Option<String>>, ForestError> {
    let text = ArrayFormatter::try_new(array, &FormatOptions::default()).map_err(|error| invalid(format!("could not read Arrow value: {error}")))?;
    let value = |row| (!array.is_null(row)).then(|| text.value(row).to_string()).filter(|value| !marker_matches(value, marker));
    Ok((0..array.len()).map(value).collect())
}

fn arrow_column(array: &dyn Array, marker: &SavedValue, is_date: bool) -> Result<RawColumn, ForestError> {
    let cast = |array: &dyn Array, to: DataType| cast(array, &to).map_err(|error| invalid(format!("could not read Arrow column: {error}")));
    Ok(match array.data_type() {
        DataType::Dictionary(_, _) => {
            let array = array.as_any_dictionary();
            let codes = cast(array.keys(), DataType::Int32)?.as_primitive::<Int32Type>().iter().map(|code| code.unwrap_or(-1)).collect();
            RawColumn::Categorical { codes, categories: text_values(array.values(), marker)?.into() }
        }
        data_type if is_date || is_text(data_type) => RawColumn::Text(text_values(array, marker)?),
        DataType::Null => RawColumn::Numeric(vec![None; array.len()]),
        DataType::Boolean => {
            let missing = ["false", "true"].map(|value| marker_matches(value, marker));
            RawColumn::Numeric(array.as_boolean().iter().map(|value| value.filter(|&value| !missing[usize::from(value)]).map(f32::from)).collect())
        }
        data_type if is_number(data_type) => {
            let marker = numeric_marker(marker);
            let missing = |value: f64| marker.is_some_and(|marker| value == marker || value.is_nan() && marker.is_nan());
            let values = cast(array, DataType::Float64)?;
            RawColumn::Numeric(
                values.as_primitive::<Float64Type>().iter().map(|value| value.filter(|&value| !missing(value)).map(|value| value as f32)).collect())
        }
        data_type => return Err(invalid(format!("unsupported Arrow column type {data_type}"))),
    })
}

fn arrow_columns(batch: &RecordBatch, markers: &[SavedValue], date_indices: &[usize]) -> Result<Vec<RawColumn>, ForestError> {
    if batch.num_columns() != markers.len() { return Err(invalid("missing_values must have one value per column")); }
    batch.columns().par_iter().zip(markers).enumerate().map(|(index, (array, marker))| arrow_column(array.as_ref(), marker, date_indices.contains(&index)))
        .collect()
}

fn validate_rows(columns: &[RawColumn], names: &[String]) -> Result<usize, ForestError> {
    if columns.len() != names.len() { return Err(invalid("X must have one column name per column")); }
    let rows = columns.first().map_or(0, RawColumn::len);
    if rows == 0 { return Err(invalid("X must contain at least one row")); }
    if columns.iter().any(|column| column.len() != rows) { return Err(invalid("X columns must have the same number of rows")); }
    Ok(rows)
}

fn indicator_bit(value: f32) -> Option<bool> { if value == 0. { Some(false) } else if value == 1. { Some(true) } else { None } }

/// The sampled active bitset and active count of a complete 0/1 column (both 0 and 1 occur in the pool and in `sample`).
fn binary_sample_bits(column: &RawColumn, sample: &[usize]) -> Option<(Vec<u64>, usize)> {
    let text_bit = |value: &Option<String>| indicator_bit(value.as_ref()?.parse().ok()?);
    let check = |bit: &dyn Fn(usize) -> Option<bool>| {
        let mut bits = vec![0u64; sample.len().div_ceil(64)];
        let mut count = 0usize;
        for (pos, &row) in sample.iter().enumerate() {
            if bit(row)? {
                bits[pos / 64] |= 1u64 << (pos % 64);
                count += 1;
            }
        }
        if count == 0 || count == sample.len() { return None; }
        if sample.len() < column.len() { for row in 0..column.len() { bit(row)?; } }
        Some((bits, count))
    };
    match column {
        RawColumn::Numeric(values) => check(&|row| indicator_bit(values[row]?)),
        RawColumn::Text(values) => check(&|row| text_bit(&values[row])),
        RawColumn::Categorical { codes, categories } => {
            let bits = categories.iter().map(text_bit).collect::<Option<Vec<_>>>()?;
            check(&|row| bits.get(usize::try_from(codes[row]).ok()?).copied())
        }
        RawColumn::Bundle { .. } => None,
    }
}

fn bundle_prefix(names: &[String]) -> String {
    let mut prefix = names[0].clone();
    for name in &names[1..] {
        let bytes = prefix.chars().zip(name.chars()).take_while(|(left, right)| left == right).map(|(value, _)| value.len_utf8()).sum();
        prefix.truncate(bytes);
    }
    prefix.trim_end_matches(|value: char| value.is_ascii_digit() || matches!(value, '_' | '-' | '.' | ' ')).to_owned()
}

/// Combine binary columns with strong sampled evidence of mutual exclusivity. `reserved` columns stay as they are.
fn automatic_bundles<'a>(
    columns: &[RawColumn], names: &'a [String], reserved: &[usize], extra_names: impl IntoIterator<Item = &'a str>, seed: Option<u64>
) -> Vec<(InputColumn, String)> {
    let rows = columns[0].len();
    let sample = crate::forest::uniform_sample_indices(rows, rows.min(BUNDLE_SAMPLE_ROWS), seed, 0xb3e7_68d1);
    let sample_len = sample.len();
    let mut candidates: Vec<_> = (0..columns.len()).into_par_iter().filter(|index| !reserved.contains(index))
        .filter_map(|index| binary_sample_bits(&columns[index], &sample).map(|(bits, count)| (index, bits, count))).collect();
    if candidates.len() < 2 { return Vec::new(); }
    candidates.sort_unstable_by_key(|&(index, _, count)| (std::cmp::Reverse(count), index));
    let mut groups: Vec<(Vec<usize>, Vec<u64>, usize)> = Vec::new();
    for (candidate, (_, bits, count)) in candidates.iter().enumerate() {
        let mut best: Option<(usize, usize)> = None;
        for (group, (_, union, total)) in groups.iter().enumerate() {
            if total + count > sample_len || best.is_some_and(|(_, best_total)| *total <= best_total) { continue; }
            if union.iter().zip(bits).all(|(&u, &b)| u & b == 0) { best = Some((group, *total)); }
        }
        if let Some((group, _)) = best {
            let (members, union, total) = &mut groups[group];
            members.push(candidate);
            for (u, &b) in union.iter_mut().zip(bits) { *u |= b; }
            *total += *count;
        } else { groups.push((vec![candidate], bits.clone(), *count)); }
    }
    let log_threshold = MAX_BUNDLE_CHANCE.ln();
    let mut used: HashSet<_> = names.iter().map(String::as_str).chain(extra_names).map(str::to_owned).collect();
    let mut bundles = Vec::new();
    for (mut members, _, mut total) in groups {
        while members.len() >= 2 && total * 2 > sample_len {
            let prev = members.len();
            members.retain(|&i| {
                let count = candidates[i].2;
                (count as f64) * (-(((total - count) as f64) / sample_len as f64)).ln_1p() <= log_threshold
            });
            if members.len() == prev { break; }
            total = members.iter().map(|&i| candidates[i].2).sum();
        }
        if members.len() < 2 || total * 2 <= sample_len { continue; }
        members.sort_unstable_by_key(|&i| (candidates[i].2, candidates[i].0));
        let indices: Vec<_> = members.iter().map(|&i| candidates[i].0).collect();
        let categories: Vec<_> = indices.iter().map(|&index| names[index].clone()).collect();
        let mut possible = std::iter::once(bundle_prefix(&categories)).chain((1..).map(|index| format!("bundle_{index}")));
        let name = possible.find(|name| !name.is_empty() && used.insert(name.clone())).unwrap();
        bundles.push((InputColumn::Bundle { indices, categories }, name));
    }
    bundles.sort_unstable_by_key(|(source, _)| *source.indices().iter().min().unwrap());
    bundles
}

/// Replace grouped columns with their `bundles` and date `parts`, after the columns used directly.
fn input_layout(
    names: &[String], bundles: Vec<(InputColumn, String)>, parts: Vec<(InputColumn, String)>) -> Result<(Vec<InputColumn>, Vec<String>), ForestError> {
    let grouped: HashSet<_> = bundles.iter().chain(&parts).flat_map(|(source, _)| source.indices()).copied().collect();
    let direct = names.iter().cloned().enumerate().filter(|(index, _)| !grouped.contains(index)).map(|(index, name)| (InputColumn::Direct(index), name));
    let (input_columns, logical_names): (Vec<_>, Vec<_>) = direct.chain(bundles).chain(parts).unzip();
    if logical_names.iter().collect::<HashSet<_>>().len() != logical_names.len() { return Err(invalid("automatic bundle and feature names must be unique")); }
    Ok((input_columns, logical_names))
}

fn date_layout(names: &[String], date_columns: &[(usize, String)]) -> Result<Vec<(InputColumn, String)>, ForestError> {
    let mut result = Vec::with_capacity(date_columns.len() * DATE_PARTS.len());
    for (index, format) in date_columns {
        let name = names.get(*index).ok_or_else(|| invalid("date column is out of range"))?;
        if format.is_empty() { return Err(invalid(format!("date column {name:?} must have a non-empty format"))); }
        let prefix = name.strip_suffix("Date").or_else(|| name.strip_suffix("date")).unwrap_or(name);
        result.extend(
            (0..).zip(DATE_PARTS).map(|(part, suffix)| (InputColumn::DatePart { index: *index, format: format.clone(), part }, format!("{prefix}{suffix}"))));
    }
    Ok(result)
}

pub fn detect_dates(batch: &RecordBatch, markers: &[SavedValue], seed: Option<u64>) -> Result<Vec<(usize, String)>, ForestError> {
    if batch.num_columns() != markers.len() { return Err(invalid("missing_values must have one value per column")); }
    let sample = crate::forest::uniform_sample_indices(batch.num_rows(), batch.num_rows().min(200), seed, 0x2d4a_7f18);
    let formats = date_formats();
    let detected: Result<Vec<_>, ForestError> = batch.columns().par_iter().zip(markers).enumerate().map(|(column, (array, marker))| {
        let mut candidates = formats.clone();
        let mut observed = false;
        for &row in &sample {
            if array.is_null(row) { continue; }
            let value = array_value_to_string(array.as_ref(), row).map_err(|error| invalid(format!("could not inspect Arrow date value: {error}")))?;
            if marker_matches(&value, marker) { continue; }
            observed = true;
            candidates.retain(|format| parse_date(&value, format).is_some());
            if candidates.is_empty() { break; }
        }
        Ok((observed && !candidates.is_empty()).then(|| (column, candidates.remove(0))))
    }).collect();
    Ok(detected?.into_iter().flatten().collect())
}

fn parse_numeric(values: &[Option<String>], name: &str) -> Result<Option<Vec<Option<f32>>>, ForestError> {
    let mut parsed = Vec::with_capacity(values.len());
    for value in values {
        let Some(value) = value else { parsed.push(None); continue; };
        let Ok(value) = value.parse::<f32>() else { return Ok(None); };
        if !value.is_finite() { return Err(invalid(format!("column {name:?} contains a non-finite numeric value"))); }
        parsed.push(Some(value));
    }
    Ok(Some(parsed))
}

fn raw_numeric(raw: RawColumn, name: &str, non_numeric_err: impl FnOnce() -> ForestError) -> Result<Vec<Option<f32>>, ForestError> {
    let non_finite = || invalid(format!("column {name:?} contains a non-finite numeric value"));
    match raw {
        RawColumn::Numeric(values) => { if values.iter().flatten().any(|value| !value.is_finite()) { return Err(non_finite()); } Ok(values) }
        RawColumn::Text(values) => parse_numeric(&values, name)?.ok_or_else(non_numeric_err),
        RawColumn::Categorical { codes, categories } => {
            let parsed: Vec<_> = categories.iter().map(|v| v.as_deref().map(|s| s.parse::<f32>().ok())).collect();
            let mut err = Some(non_numeric_err);
            codes.into_iter().map(|code| match usize::try_from(code).ok().and_then(|i| parsed.get(i)).copied().flatten() {
                None => Ok(None), Some(None) => Err(err.take().unwrap()()), Some(Some(v)) if !v.is_finite() => Err(non_finite()), Some(Some(v)) => Ok(Some(v))
            }).collect()
        }
        RawColumn::Bundle { .. } => unreachable!(),
    }
}

fn collapse_bundle(columns: Vec<RawColumn>, categories: Vec<String>, name: &str) -> Result<RawColumn, ForestError> {
    let indicators: Result<Vec<_>, _> = columns.into_iter()
        .map(|column| raw_numeric(column, name, || invalid(format!("bundle {name:?} must contain only numeric indicator columns")))).collect();
    let indicators = indicators?;
    let rows = indicators.first().map_or(0, Vec::len);
    let codes: Result<Vec<_>, _> = (0..rows).into_par_iter().map(|row| {
        let mut active = None;
        let mut missing = false;
        for (member, values) in indicators.iter().enumerate() {
            match values[row] {
                None => missing = true, Some(0.) => {} Some(1.) if active.is_none() => active = Some(member as u32 + 1), Some(1.) => {}
                Some(_) => return Err(invalid(format!("bundle {name:?} has a value other than 0 or 1 at row {row}")))
            }
        }
        Ok(active.or((!missing).then_some(0)))
    }).collect();
    let mut values = Vec::with_capacity(categories.len() + 1);
    values.push("(none)".to_owned());
    values.extend(categories);
    Ok(RawColumn::Bundle { codes: codes?, categories: values.into() })
}

fn parse_date(value: &str, format: &str) -> Option<NaiveDateTime> {
    let parsed = DateTime::parse_from_str(value, format).map(|value| value.naive_utc()).ok().or_else(|| NaiveDateTime::parse_from_str(value, format).ok())
        .or_else(|| NaiveDate::parse_from_str(value, format).ok().and_then(|date| date.and_hms_opt(0, 0, 0)))
        .or_else(|| NaiveTime::parse_from_str(value, format).ok().map(|time| NaiveDate::from_ymd_opt(1900, 1, 1).unwrap().and_time(time)))?;
    (!(format.contains("%Y") || format.contains("%y")) || (1900..=2100).contains(&parsed.year())).then_some(parsed)
}

fn parse_dates(raw: &RawColumn, format: &str, name: &str) -> Result<Vec<Option<NaiveDateTime>>, ForestError> {
    match raw {
        RawColumn::Text(values) => Ok(values.par_iter().map(|value| value.as_deref().and_then(|value| parse_date(value, format))).collect()),
        RawColumn::Categorical { codes, categories } => {
            let parsed: Vec<_> = categories.iter().map(|value| parse_date(value.as_deref()?, format)).collect();
            Ok(codes.par_iter().map(|&code| *parsed.get(usize::try_from(code).ok()?)?).collect())
        }
        RawColumn::Numeric(_) | RawColumn::Bundle { .. } => Err(invalid(format!("date column {name:?} must contain strings"))),
    }
}

fn date_value(value: NaiveDateTime, part: u8) -> f32 {
    let date = value.date();
    let month_start = date.day() == 1;
    let month_end = date.succ_opt().is_none_or(|next| next.month() != date.month());
    match part {
        0 => date.year() as f32, 1 => date.month() as f32, 2 => date.iso_week().week() as f32, 3 => date.day() as f32,
        4 => date.weekday().num_days_from_monday() as f32, 5 => date.ordinal() as f32, 6 => f32::from(month_end), 7 => f32::from(month_start),
        8 => f32::from(month_end && date.month().is_multiple_of(3)), 9 => f32::from(month_start && date.month() % 3 == 1),
        10 => f32::from(month_end && date.month() == 12), 11 => f32::from(month_start && date.month() == 1), 12 => value.hour() as f32,
        13 => value.minute() as f32, 14 => value.second() as f32, 15 => value.and_utc().timestamp() as f32, _ => unreachable!()
    }
}

fn arrange_columns<T: Clone>(
    columns: Vec<RawColumn>, input_columns: &[InputColumn], logical_names: &[String],
    mut prepare_date: impl FnMut(&RawColumn, &str, &str) -> Result<T, ForestError>) -> Result<Vec<ArrangedColumn<T>>, ForestError> {
    let mut dates = HashMap::new();
    for (position, source) in input_columns.iter().enumerate() {
        if let InputColumn::DatePart { index, format, .. } = source {
            if !dates.contains_key(index) { dates.insert(*index, prepare_date(&columns[*index], format, &logical_names[position])?); }
        }
    }
    let mut columns: Vec<_> = columns.into_iter().map(Some).collect();
    let arranged: Result<Vec<_>, _> = input_columns.iter().zip(logical_names).map(|(source, name)| match source {
        InputColumn::Direct(index) => Ok(ArrangedColumn::Raw(columns[*index].take().unwrap())),
        InputColumn::Bundle { indices, categories } => {
            collapse_bundle(indices.iter().map(|index| columns[*index].take().unwrap()).collect(), categories.clone(), name).map(ArrangedColumn::Raw)
        }
        InputColumn::DatePart { index, part, .. } => Ok(ArrangedColumn::DatePart { date: dates[index].clone(), part: *part }),
    }).collect();
    arranged
}

fn arrange_training_columns(
    columns: Vec<RawColumn>, input_columns: &[InputColumn], logical_names: &[String]) -> Result<Vec<ArrangedColumn<DateBase>>, ForestError> {
    arrange_columns(columns, input_columns, logical_names, |raw, format, name| {
        let (codes, distinct) = date_base_codes(&parse_dates(raw, format, name)?);
        Ok(DateBase { codes: codes.into(), distinct: distinct.into() })
    })
}

fn arrange_inference_columns(columns: Vec<RawColumn>, input_columns: &[InputColumn], logical_names: &[String]) -> Result<Vec<RawColumn>, ForestError> {
    arrange_columns(columns, input_columns, logical_names, parse_dates).map(|columns| {
        columns.into_iter().map(|column| match column {
            ArrangedColumn::Raw(raw) => raw,
            ArrangedColumn::DatePart { date, part } => {
                RawColumn::Numeric(date.into_iter().map(|value| value.map(|value| date_value(value, part))).collect())
            }
        }).collect()
    })
}

fn date_base_codes(values: &[Option<NaiveDateTime>]) -> (Vec<u32>, Vec<NaiveDateTime>) {
    let mut distinct: Vec<NaiveDateTime> = values.iter().flatten().copied().collect();
    distinct.sort_unstable();
    distinct.dedup();
    let missing = distinct.len() as u32;
    let codes = values.iter().map(|value| value.map_or(missing, |value| distinct.binary_search(&value).unwrap() as u32)).collect();
    (codes, distinct)
}

/// Sorts values and drops repeats.
fn distinct_floats(mut values: Vec<f32>) -> Vec<f32> {
    values.sort_unstable_by(f32::total_cmp);
    values.dedup_by(|left, right| left.total_cmp(right).is_eq());
    values
}

/// Each row's level, or `levels` where the value is missing, and the number of rows at each level.
fn level_codes<T>(values: impl Iterator<Item = Option<T>>, levels: usize, level: impl Fn(T) -> usize) -> (FitCodes, Vec<usize>) {
    let mut counts = vec![0; levels];
    let codes: Vec<_> = values.map(|value| {
        let level = value.map_or(levels, &level);
        if let Some(count) = counts.get_mut(level) { *count += 1; }
        level as u32
    }).collect();
    (FitCodes::Materialized(codes.into()), counts)
}

/// The level of the middle row in level order.
fn median_level(counts: &[usize]) -> Option<usize> {
    let (middle, mut seen) = (counts.iter().sum::<usize>() / 2, 0);
    counts.iter().position(|count| { seen += count; seen > middle })
}

fn digit_run(bytes: &[u8]) -> usize { bytes.iter().take_while(|byte| byte.is_ascii_digit()).count() }

pub(crate) fn common_prefix_len(left: &[u8], right: &[u8]) -> usize {
    let limit = left.len().min(right.len());
    let mut shared = 0;
    while shared + 8 <= limit && left[shared..shared + 8] == right[shared..shared + 8] { shared += 8; }
    while shared < limit && left[shared] == right[shared] { shared += 1; }
    shared
}

pub(crate) fn natural_cmp(left: &str, right: &str) -> std::cmp::Ordering {
    let (left, right) = (left.as_bytes(), right.as_bytes());
    let shared = common_prefix_len(left, right);
    if shared == left.len() && shared == right.len() { return std::cmp::Ordering::Equal; }
    let start = left[..shared].iter().rposition(|byte| !byte.is_ascii_digit()).map_or(0, |position| position + 1);
    natural_cmp_suffix(&left[start..], &right[start..])
}

fn natural_cmp_suffix(mut l: &[u8], mut r: &[u8]) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    loop {
        match (l.first(), r.first()) {
            (None, None) => return Ordering::Equal,
            (None, Some(_)) => return Ordering::Less,
            (Some(_), None) => return Ordering::Greater,
            (Some(&a), Some(&b)) => {
                if a.is_ascii_digit() && b.is_ascii_digit() {
                    let (run_l, run_r) = (digit_run(l), digit_run(r));
                    let (digits_l, rest_l) = l.split_at(run_l);
                    let (digits_r, rest_r) = r.split_at(run_r);
                    let trimmed_l = &digits_l[digits_l.iter().take_while(|byte| **byte == b'0').count()..];
                    let trimmed_r = &digits_r[digits_r.iter().take_while(|byte| **byte == b'0').count()..];
                    let ordering = trimmed_l.len().cmp(&trimmed_r.len()).then_with(|| trimmed_l.cmp(trimmed_r)).then(run_l.cmp(&run_r));
                    if ordering != Ordering::Equal { return ordering; }
                    (l, r) = (rest_l, rest_r);
                } else {
                    let ordering = a.cmp(&b);
                    if ordering != Ordering::Equal { return ordering; }
                    (l, r) = (&l[1..], &r[1..]);
                }
            }
        }
    }
}

pub(crate) fn level_cmp(natural: bool, left: &str, right: &str) -> std::cmp::Ordering { if natural { natural_cmp(left, right) } else { left.cmp(right) } }

fn level_code(levels: &[String], value: &str, natural: bool) -> Result<usize, usize> {
    levels.binary_search_by(|candidate| level_cmp(natural, candidate, value))
}

/// Hashing finds the distinct labels, so only those are copied and sorted.
fn fit_text(labels: &[Option<&String>], name: String, natural: bool) -> FittedColumn {
    let distinct: HashSet<_> = labels.iter().flatten().copied().collect();
    if distinct.is_empty() { return empty_fitted_column(name); }
    let mut unique: Vec<_> = distinct.into_iter().cloned().collect();
    unique.sort_unstable_by(|left, right| level_cmp(natural, left, right));
    let levels: HashMap<_, _> = unique.iter().enumerate().map(|(level, label)| (label, level)).collect();
    let (codes, counts) = level_codes(labels.iter().copied(), unique.len(), |label| levels[label]);
    finish_column(name, Values::Text(unique), codes, counts, false)
}

fn empty_fitted_column(name: String) -> FittedColumn {
    FittedColumn { column: Column { name, values: Values::Text(Vec::new()), cardinality: 0, all_int: false, median_numeric: None, median_text: None,
            had_missing: true, encodings: Vec::new(), stats: None }, encodings: Vec::new() }
}

/// `codes` holds each row's level in `values`, or one more than the last level for a missing value, and `counts` the rows at each level.
fn finish_column(name: String, values: Values, codes: FitCodes, counts: Vec<usize>, all_int: bool) -> FittedColumn {
    let had_missing = counts.iter().sum::<usize>() < codes.len();
    let median = median_level(&counts);
    let cardinality = match &values { Values::Numeric(unique) => unique.len(), Values::Text(unique) | Values::Categorical(unique) => unique.len() };
    let (median_numeric, median_text, mut bounds) = match &values {
        Values::Numeric(unique) => (median.map(|level| unique[level]), None, rank_bounds(unique)),
        Values::Text(unique) | Values::Categorical(unique) => {
            (None, median.map(|level| unique[level].clone()), (0..unique.len()).map(|level| level.saturating_sub(1) as f32).collect())
        }
    };
    if had_missing { bounds.push(f32::MAX); }
    let encodings = if bounds.len() > 1 { vec![FittedEncoding { kind: Encoding::Ordered, bounds, codes }] } else { Vec::new() };
    FittedColumn { column: Column { name, values, cardinality, all_int, median_numeric, median_text, had_missing, encodings: Vec::new(), stats: None },
        encodings }
}

#[derive(Clone, Copy, Debug)]
pub struct EncoderOptions {
    pub target_statistics: bool, pub min_rows_per_level: usize, pub min_stat_agreement: f32, pub stat_components: usize, pub frequency: bool,
    pub natural_sort: bool
}

impl Default for EncoderOptions {
    fn default() -> Self {
        Self { target_statistics: true, min_rows_per_level: 20, min_stat_agreement: 0.75, stat_components: 1, frequency: false, natural_sort: true }
    }
}

impl EncoderOptions {
    fn validate(&self) -> Result<(), ForestError> {
        if self.min_rows_per_level == 0 { return Err(invalid("min_rows_per_level must be positive")); }
        if !self.min_stat_agreement.is_finite() || !(0.0..=1.0).contains(&self.min_stat_agreement) {
            return Err(invalid("min_stat_agreement must be between zero and one"));
        }
        if self.stat_components == 0 { return Err(invalid("stat_components must be positive")); }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub enum StatTarget<'a> { Regression(&'a [f32]), Classes { codes: &'a [u32], k: usize }, MultiLabel { labels: &'a [u8], m: usize, weights: Option<&'a [f32]> } }

#[derive(Default)]
pub struct StatContext<'a> { pub target: Option<StatTarget<'a>>, pub order_column: Option<usize>, pub agreement_sample_rows: usize, pub detrend: bool }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct LevelStats { counts: Vec<u32>, values: Vec<Vec<f32>>, priors: Vec<f32> }

impl LevelStats {
    fn statistic(&self, code: Option<usize>, component: usize) -> f32 { code.map_or(self.priors[component], |code| self.values[component][code]) }

    fn count(&self, code: Option<usize>) -> f32 { code.map_or(0.0, |code| self.counts[code] as f32) }
}

fn rank_bounds(distinct: &[f32]) -> Vec<f32> {
    distinct.iter().enumerate().map(|(index, value)| if index == 0 { *value } else { distinct[index - 1] }).collect()
}

fn fit_float_ranks(values: &[f32]) -> (Vec<u32>, Vec<f32>) {
    let distinct = distinct_floats(values.to_vec());
    let table = values.iter().map(|value| distinct.binary_search_by(|candidate| candidate.total_cmp(value)).unwrap() as u32).collect();
    (table, distinct)
}

/// The rows in the order of their `codes`, and where each code's rows start.
fn grouped_order(codes: &[u32]) -> (Vec<usize>, Vec<usize>) {
    let mut counts = vec![0usize; codes.iter().copied().max().unwrap_or(0) as usize + 1];
    for &code in codes { counts[code as usize] += 1; }
    let mut starts = vec![0usize; counts.len() + 1];
    for index in 0..counts.len() { starts[index + 1] = starts[index] + counts[index]; }
    let mut next = starts[..counts.len()].to_vec();
    let mut rows = vec![0usize; codes.len()];
    for (row, &code) in codes.iter().enumerate() {
        rows[next[code as usize]] = row;
        next[code as usize] += 1;
    }
    (rows, starts)
}

fn stat_agrees(codes: &FitCodes, y: &[f32], levels: usize, floor: u32, early: &[usize], later: &[usize], minimum: f32) -> bool {
    if minimum == 0.0 { return true; }
    if early.is_empty() || later.is_empty() { return false; }
    let level_totals = |rows: &[usize]| {
        let (mut counts, mut sums) = (vec![0u32; levels], vec![0f64; levels]);
        for &row in rows {
            let code = codes.at(row) as usize;
            counts[code] += 1;
            sums[code] += y[row] as f64;
        }
        (counts, sums)
    };
    let prior = early.iter().map(|&row| y[row] as f64).sum::<f64>() / early.len() as f64;
    let (early_counts, early_sums) = level_totals(early);
    let (late_counts, late_sums) = level_totals(later);
    let mut predicted = Vec::new();
    let mut observed = Vec::new();
    let mut weights = Vec::new();
    for code in 0..levels {
        let n_late = late_counts[code];
        if n_late == 0 { continue; }
        let n_early = early_counts[code];
        let value = if n_early >= floor { early_sums[code] / n_early as f64 } else { prior };
        predicted.push(value as f32);
        observed.push((late_sums[code] / n_late as f64) as f32);
        weights.push(n_late as f64);
    }
    rank_agreement(&predicted, &observed, &weights, minimum)
}

fn rank_agreement(predicted: &[f32], observed: &[f32], weights: &[f64], minimum: f32) -> bool {
    let (predicted, predicted_distinct) = fit_float_ranks(predicted);
    let (observed, observed_distinct) = fit_float_ranks(observed);
    if predicted_distinct.len() < 2 || observed_distinct.len() < 2 { return false; }
    let weight = weights.iter().sum::<f64>();
    let mean_predicted = predicted.iter().zip(weights).map(|(&rank, &weight)| rank as f64 * weight).sum::<f64>() / weight;
    let mean_observed = observed.iter().zip(weights).map(|(&rank, &weight)| rank as f64 * weight).sum::<f64>() / weight;
    let mut covariance = 0.0;
    let mut predicted_variance = 0.0;
    let mut observed_variance = 0.0;
    for ((&predicted, &observed), &weight) in predicted.iter().zip(&observed).zip(weights) {
        let predicted = predicted as f64 - mean_predicted;
        let observed = observed as f64 - mean_observed;
        covariance += weight * predicted * observed;
        predicted_variance += weight * predicted * predicted;
        observed_variance += weight * observed * observed;
    }
    let scale = (predicted_variance * observed_variance).sqrt();
    scale > 0.0 && covariance >= minimum as f64 * scale
}

struct ClassProfiles { cells: Vec<u32>, totals: Vec<u32>, pooled: Vec<f64>, scales: Vec<f64>, k: usize }

impl ClassProfiles {
    fn fit(codes: &FitCodes, target: StatTarget<'_>, levels: usize, rows: impl Iterator<Item = usize>) -> Self {
        let k = match target { StatTarget::Classes { k, .. } => k, StatTarget::MultiLabel { m, .. } => m, StatTarget::Regression(_) => unreachable!() };
        let mut cells = vec![0u32; levels * k];
        let mut totals = vec![0u32; levels];
        for row in rows {
            let level = codes.at(row) as usize;
            totals[level] += 1;
            match target {
                StatTarget::Classes { codes: classes, .. } => cells[level * k + classes[row] as usize] += 1,
                StatTarget::MultiLabel { labels, .. } => {
                    let row_y = &labels[row * k..(row + 1) * k];
                    for (cell, &value) in cells[level * k..(level + 1) * k].iter_mut().zip(row_y) { *cell += value as u32; }
                }
                StatTarget::Regression(_) => unreachable!(),
            }
        }
        let mut pooled = vec![0f64; k];
        for level in 0..levels { for class in 0..k { pooled[class] += cells[level * k + class] as f64; } }
        let total: f64 = totals.iter().map(|&count| count as f64).sum();
        if total > 0.0 { for rate in &mut pooled { *rate /= total; } }
        let scales = match target {
            StatTarget::MultiLabel { weights: Some(weights), .. } => weights.iter().map(|&w| (w as f64).sqrt()).collect(), _ => vec![1.0; k]
        };
        Self { cells, totals, pooled, scales, k }
    }

    fn profile(&self, row: &[u32], inv_total: f64, class: usize) -> f64 { (row[class] as f64 * inv_total - self.pooled[class]) * self.scales[class] }

    fn dot(&self, level: usize, axis: &[f64]) -> f64 {
        let (row, inv_total) = (&self.cells[level * self.k..(level + 1) * self.k], 1.0 / self.totals[level] as f64);
        (0..self.k).map(|class| self.profile(row, inv_total, class) * axis[class]).sum()
    }

    fn project(&self, floor: u32, axis: &[f64]) -> Vec<f32> {
        (0..self.totals.len()).map(|level| if self.totals[level] < floor { 0.0 } else { self.dot(level, axis) as f32 }).collect()
    }

    fn reliability(&self, codes: &FitCodes, target: StatTarget<'_>, floor: u32, axis: &[f64], sample: Option<&[usize]>) -> f32 {
        let levels = self.totals.len();
        match target {
            StatTarget::Classes { .. } => {
                let (mut sums, mut sumsqs) = (vec![0f64; levels], vec![0f64; levels]);
                for level in 0..levels {
                    if self.totals[level] < floor { continue; }
                    for class in 0..self.k {
                        let count = self.cells[level * self.k + class] as f64;
                        sums[level] += count * axis[class];
                        sumsqs[level] += count * axis[class] * axis[class];
                    }
                }
                signal_reliability(&self.totals, &sums, &sumsqs, floor)
            }
            StatTarget::MultiLabel { labels, .. } => {
                let scaled: Vec<f64> = self.scales.iter().zip(axis).map(|(&s, &a)| s * a).collect();
                let mut means = vec![0f64; levels];
                let mut supported = Vec::new();
                for level in 0..levels {
                    let n = self.totals[level];
                    if n < floor { continue; }
                    let mean = (0..self.k).map(|j| self.cells[level * self.k + j] as f64 * scaled[j]).sum::<f64>() / n as f64;
                    means[level] = mean;
                    supported.push((n as f64, mean));
                }
                let (mut ss_within, mut dof) = (0.0f64, 0.0f64);
                let mut visit = |row: usize| {
                    let level = codes.at(row) as usize;
                    let n = self.totals[level];
                    if n < floor { return; }
                    let row_y = &labels[row * self.k..(row + 1) * self.k];
                    let value: f64 = row_y.iter().zip(&scaled).filter_map(|(&active, &weight)| (active != 0).then_some(weight)).sum();
                    let diff = value - means[level];
                    ss_within += diff * diff;
                    dof += (n - 1) as f64 / n as f64;
                };
                match sample { Some(rows) => { for &row in rows { visit(row); } } None => { for row in 0..codes.len() { visit(row); } } }
                reliability_from_noise(&supported, ss_within, Some(dof))
            }
            StatTarget::Regression(_) => unreachable!(),
        }
    }

    fn axes(&self, components: usize) -> Vec<Vec<f64>> {
        let k = self.k;
        let mut diag = vec![0f64; k];
        for level in 0..self.totals.len() {
            if self.totals[level] == 0 { continue; }
            let weight = self.totals[level] as f64;
            let (row, inv_total) = (&self.cells[level * k..(level + 1) * k], 1.0 / weight);
            for (class, slot) in diag.iter_mut().enumerate() {
                let rate = self.profile(row, inv_total, class);
                *slot += weight * rate * rate;
            }
        }
        let trace: f64 = diag.iter().sum();
        if trace == 0.0 { return Vec::new(); }
        let floor = 1e-12 * trace;
        let mut starts: Vec<usize> = (0..k).collect();
        starts.sort_by(|&a, &b| diag[b].total_cmp(&diag[a]).then(a.cmp(&b)));
        let (mut axes, mut next) = (Vec::new(), vec![0f64; k]);
        'starts: for &start in &starts {
            if axes.len() == components || diag[start] == 0.0 { break; }
            let mut axis = vec![0f64; k];
            axis[start] = 1.0;
            let start_norm = deflate(&mut axis, &axes);
            if start_norm <= 1e-12 { continue; }
            for value in &mut axis { *value /= start_norm; }
            for _ in 0..3 {
                next.fill(0.0);
                for level in 0..self.totals.len() {
                    if self.totals[level] == 0 { continue; }
                    let weight = self.totals[level] as f64;
                    let (row, inv_total) = (&self.cells[level * k..(level + 1) * k], 1.0 / weight);
                    let score = weight * (0..k).map(|class| self.profile(row, inv_total, class) * axis[class]).sum::<f64>();
                    for (class, slot) in next.iter_mut().enumerate() { *slot += score * self.profile(row, inv_total, class); }
                }
                let raw_norm = next.iter().map(|value| value * value).sum::<f64>().sqrt();
                let norm = deflate(&mut next, &axes);
                if norm <= (1e-12 * raw_norm).max(floor) { continue 'starts; }
                for value in &mut next { *value /= norm; }
                std::mem::swap(&mut axis, &mut next);
            }
            // Orient by the highest-index nonzero coordinate, not the largest: magnitude ties resolve by
            // rounding noise, and the k=2 axis must come out increasing in the positive rate.
            let orient = axis.iter().rposition(|&value| value.abs() > 1e-12).unwrap_or(0);
            if axis[orient] < 0.0 { for value in &mut axis { *value = -*value; } }
            axes.push(axis);
        }
        axes
    }
}

fn deflate(vec: &mut [f64], basis: &[Vec<f64>]) -> f64 {
    for _ in 0..2 {
        for axis in basis {
            let overlap: f64 = vec.iter().zip(axis).map(|(v, a)| v * a).sum();
            for (v, &a) in vec.iter_mut().zip(axis) { *v -= overlap * a; }
        }
    }
    vec.iter().map(|v| v * v).sum::<f64>().sqrt()
}

fn class_agrees(
    codes: &FitCodes, target: StatTarget<'_>, levels: usize, floor: u32, early: &[usize], later: &[usize], components: usize, minimum: f32) -> Vec<bool> {
    if early.is_empty() || later.is_empty() { return vec![false; components]; }
    let union = ClassProfiles::fit(codes, target, levels, early.iter().chain(later).copied());
    let axes = union.axes(components);
    let early = ClassProfiles::fit(codes, target, levels, early.iter().copied());
    let late = ClassProfiles::fit(codes, target, levels, later.iter().copied());
    (0..components).map(|component| {
        let Some(axis) = axes.get(component) else { return false };
        let mut predicted = Vec::new();
        let mut observed = Vec::new();
        let mut weights = Vec::new();
        for level in 0..levels {
            if late.totals[level] == 0 { continue; }
            let value = if early.totals[level] >= floor { early.dot(level, axis) as f32 } else { 0.0 };
            predicted.push(value);
            observed.push(late.dot(level, axis) as f32);
            weights.push(late.totals[level] as f64);
        }
        rank_agreement(&predicted, &observed, &weights, minimum)
    }).collect()
}

fn regression_stats(
    codes: &FitCodes, counts: &[u32], y: &[f32], floor: u32, agreement: Option<(&[usize], &[usize], u32)>, options: &EncoderOptions
) -> (Vec<Vec<f32>>, Vec<f32>, Vec<bool>) {
    let prior = y.iter().sum::<f32>() / y.len().max(1) as f32;
    let levels = counts.len();
    let mut sums = vec![0f64; levels];
    let mut sumsqs = vec![0f64; levels];
    for row in 0..codes.len() {
        let value = y[row] as f64;
        let code = codes.at(row) as usize;
        sums[code] += value;
        sumsqs[code] += value * value;
    }
    let means: Vec<f32> = counts.iter().zip(&sums).map(|(&count, &sum)| if count >= floor { (sum / count as f64) as f32 } else { prior }).collect();
    let agreeing = match agreement {
        None => signal_reliability(counts, &sums, &sumsqs, floor) >= options.min_stat_agreement,
        Some((early, later, gate_floor)) => stat_agrees(codes, y, levels, gate_floor, early, later, options.min_stat_agreement),
    };
    (vec![means], vec![prior], vec![agreeing])
}

fn reliability_from_noise(supported: &[(f64, f64)], ss_within: f64, dof: Option<f64>) -> f32 {
    let levels = supported.len() as f64;
    let total: f64 = supported.iter().map(|(n, _)| n).sum();
    let dof = dof.unwrap_or(total - levels);
    if levels < 2.0 || total <= levels || dof <= 0.0 { return 0.0; }
    let noise = ss_within / dof;
    let grand = supported.iter().map(|(n, mean)| n * mean).sum::<f64>() / total;
    let between: f64 = supported.iter().map(|(n, mean)| n * (mean - grand) * (mean - grand)).sum();
    let scale = total - supported.iter().map(|(n, _)| n * n).sum::<f64>() / total;
    let signal = (between - noise * (levels - 1.0)) / scale;
    let typical = scale / (levels - 1.0);
    if signal > 0.0 { (signal / (signal + noise / typical)) as f32 } else { 0.0 }
}

/// The share of the variation between levels that isn't noise, counting levels with at least `floor` rows.
fn signal_reliability(counts: &[u32], sums: &[f64], sumsqs: &[f64], floor: u32) -> f32 {
    let (mut supported, mut within) = (Vec::new(), 0.0);
    for ((&count, &sum), &sumsq) in counts.iter().zip(sums).zip(sumsqs) {
        if count < floor { continue; }
        let (n, mean) = (count as f64, sum / count as f64);
        within += (sumsq - n * mean * mean).max(0.0);
        supported.push((n, mean));
    }
    reliability_from_noise(&supported, within, None)
}

/// A straight line through the targets in order.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Trend {
    /// The encoded feature that holds the order.
    pub feature: usize, pub intercept: f64, pub slope: f64,
    /// The mean target, for a row with no order value.
    pub mean: f32,
}

impl Trend {
    pub(crate) fn at(&self, value: f64) -> f32 { if value.is_nan() { self.mean } else { (self.intercept + self.slope * value) as f32 } }
}

/// The trend, with its value at each training row.
fn trend_fit(column: &Column, codes: &FitCodes, feature: usize, y: &[f32]) -> Option<(Trend, Vec<f32>)> {
    let cardinality = column.cardinality();
    let axis = (0..codes.len()).map(|row| {
        let code = codes.at(row) as usize;
        if code >= cardinality { return f64::NAN; }
        match &column.values { Values::Numeric(unique) => unique[code] as f64, _ => code as f64 }
    });
    let (mut n, mut sum_t, mut sum_y, mut sum_tt, mut sum_ty) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for (value, &target) in axis.clone().zip(y) {
        if value.is_nan() { continue; }
        n += 1.0;
        sum_t += value;
        sum_y += target as f64;
        sum_tt += value * value;
        sum_ty += value * target as f64;
    }
    if n < 2.0 { return None; }
    let variance = sum_tt - sum_t * sum_t / n;
    if variance <= 0.0 { return None; }
    let slope = (sum_ty - sum_t * sum_y / n) / variance;
    let trend = Trend { feature, intercept: (sum_y - slope * sum_t) / n, slope, mean: (sum_y / n) as f32 };
    let values = axis.map(|value| trend.at(value)).collect();
    Some((trend, values))
}

fn class_stats(
    codes: &FitCodes, counts: &[u32], target: StatTarget<'_>, floor: u32, agreement: Option<(&[usize], &[usize], u32)>, reliability_sample: Option<&[usize]>,
    options: &EncoderOptions) -> (Vec<Vec<f32>>, Vec<f32>, Vec<bool>) {
    let max_components = match target {
        StatTarget::Classes { k, .. } => k.saturating_sub(1),
        StatTarget::MultiLabel { m, weights, .. } => weights.map_or(m, |w| w.iter().filter(|&&v| v > 0.0).count()), StatTarget::Regression(_) => unreachable!()
    };
    let components = options.stat_components.min(max_components);
    if components == 0 { return (Vec::new(), Vec::new(), Vec::new()); }
    let profiles = ClassProfiles::fit(codes, target, counts.len(), 0..codes.len());
    let axes = profiles.axes(components);
    let values: Vec<Vec<f32>> = axes.iter().map(|axis| profiles.project(floor, axis)).collect();
    let passing = if options.min_stat_agreement == 0.0 { vec![true; axes.len()] } else {
        match agreement {
            None => axes.iter().map(|axis| profiles.reliability(codes, target, floor, axis, reliability_sample) >= options.min_stat_agreement).collect(),
            Some((early, later, gate_floor)) => class_agrees(codes, target, counts.len(), gate_floor, early, later, axes.len(), options.min_stat_agreement),
        }
    };
    let priors = vec![0.0; axes.len()];
    (values, priors, passing)
}

fn derived_features(
    fitted: &mut FittedColumn, target: Option<&StatTarget<'_>>, eras: Option<&(Vec<usize>, Vec<usize>)>, reliability_sample: Option<&[usize]>,
    options: &EncoderOptions) {
    let levels = fitted.column.cardinality() + usize::from(fitted.column.had_missing);
    let Some(FittedEncoding { codes, .. }) = fitted.encodings.first() else { return };
    if levels < MIN_STAT_CARDINALITY { return; }
    let mut counts = vec![0u32; levels];
    for row in 0..codes.len() { counts[codes.at(row) as usize] += 1; }
    let floor = options.min_rows_per_level as u32;
    if counts.iter().filter(|&&count| count >= floor).count() < MIN_STAT_CARDINALITY { return; }
    let agreement = eras.map(|(early, later)| {
        let sampled = early.len() + later.len();
        (early.as_slice(), later.as_slice(), (floor as usize * sampled).div_ceil(codes.len()).max(1) as u32)
    });
    let (values, priors, passing) = match target {
        Some(StatTarget::Regression(y)) => regression_stats(codes, &counts, y, floor, agreement, options),
        Some(&target @ (StatTarget::Classes { .. } | StatTarget::MultiLabel { .. })) => {
            class_stats(codes, &counts, target, floor, agreement, reliability_sample, options)
        }
        None => (Vec::new(), Vec::new(), Vec::new()),
    };
    let mut encodings = Vec::new();
    for (component, (component_values, &pass)) in values.iter().zip(&passing).enumerate() {
        if !pass { continue; }
        let (table, distinct) = fit_float_ranks(component_values);
        if distinct.len() > 1 {
            encodings.push(FittedEncoding { kind: Encoding::Statistic(component as u8), bounds: rank_bounds(&distinct), codes: codes.projected(table) });
        }
    }
    if options.frequency {
        let floats: Vec<f32> = counts.iter().map(|&count| count as f32).collect();
        let (table, distinct) = fit_float_ranks(&floats);
        encodings.push(FittedEncoding { kind: Encoding::Counter, bounds: rank_bounds(&distinct), codes: codes.projected(table) });
    }
    if !encodings.is_empty() {
        fitted.encodings.extend(encodings);
        fitted.column.stats = Some(LevelStats { counts, values, priors });
    }
}

fn fit_date_part(base: DateBase, part: u8, name: String) -> FittedColumn {
    if base.distinct.is_empty() { return empty_fitted_column(name); }
    let values: Vec<f32> = base.distinct.iter().map(|&value| date_value(value, part)).collect();
    let (mut table, unique) = fit_float_ranks(&values);
    let mut counts = vec![0; unique.len()];
    for &code in base.codes.iter() { if let Some(&rank) = table.get(code as usize) { counts[rank as usize] += 1; } }
    if counts.iter().sum::<usize>() < base.codes.len() { table.push(unique.len() as u32); }
    finish_column(name, Values::Numeric(unique), FitCodes::Projected { base: base.codes, table }, counts, true)
}

fn fit_arranged(column: ArrangedColumn<DateBase>, name: String, natural: bool) -> Result<FittedColumn, ForestError> {
    match column { ArrangedColumn::Raw(raw) => fit_column(raw, name, natural), ArrangedColumn::DatePart { date, part } => Ok(fit_date_part(date, part, name)) }
}

fn fit_column(raw: RawColumn, name: String, natural: bool) -> Result<FittedColumn, ForestError> {
    let values = match raw {
        RawColumn::Bundle { codes, categories } => {
            let (codes, counts) = level_codes(codes.into_iter(), categories.len(), |code| code as usize);
            return Ok(finish_column(name, Values::Categorical(categories.to_vec()), codes, counts, false));
        }
        RawColumn::Categorical { codes, categories } => {
            return Ok(fit_text(&codes.iter().map(|&code| category(&categories, code)).collect::<Vec<_>>(), name, natural));
        }
        RawColumn::Text(values) => match parse_numeric(&values, &name)? {
            Some(parsed) => parsed, None => return Ok(fit_text(&values.iter().map(Option::as_ref).collect::<Vec<_>>(), name, natural))
        },
        RawColumn::Numeric(values) => values,
    };
    let observed: Vec<_> = values.iter().flatten().copied().collect();
    if observed.is_empty() { return Ok(empty_fitted_column(name)); }
    if observed.iter().any(|value| !value.is_finite()) { return Err(invalid(format!("column {name:?} contains a non-finite numeric value"))); }
    let all_int = observed.iter().all(|value| value.fract() == 0.0);
    let unique = distinct_floats(observed);
    let (codes, counts) = level_codes(values.into_iter(), unique.len(), |value| unique.binary_search_by(|candidate| candidate.total_cmp(&value)).unwrap());
    Ok(finish_column(name, Values::Numeric(unique), codes, counts, all_int))
}

/// Turn columns into one row-major matrix.
fn assemble<T: Copy + Default + Send + Sync>(features: &[impl AsRef<[T]> + Sync], rows: usize) -> Array2<T> {
    let mut data = vec![T::default(); rows * features.len()];
    data.par_chunks_mut(features.len().max(1)).enumerate().for_each(|(row, output)| {
        for (value, feature) in output.iter_mut().zip(features) { *value = feature.as_ref()[row]; }
    });
    Array2::from_shape_vec((rows, features.len()), data).unwrap()
}

const ORDER_GAP: f64 = 0.02;

/// Rows sampled from before and after the middle of the order that `codes` gives.
fn ordered_eras(codes: &[u32], sample_rows: usize, seed: Option<u64>) -> (Vec<usize>, Vec<usize>) {
    let (order, starts) = grouped_order(codes);
    let rows = order.len();
    let early_limit = (rows as f64 * (0.5 - ORDER_GAP)) as usize;
    let late_limit = rows - early_limit;
    // Eras hold whole order-value groups only: rows sharing an order value must never sit in both
    // eras, and the dropped band between them makes the gate test persistence across a horizon.
    let early_end = starts[starts.partition_point(|&start| start <= early_limit) - 1];
    let late_start = starts[starts.partition_point(|&start| start < late_limit)];
    let total = sample_rows.min(rows);
    let n_early = total / 2;
    let n_late = total - n_early;
    let early = crate::forest::uniform_sample_indices(early_end, n_early.min(early_end), seed, 0x51a7_0001).into_iter().map(|row| order[row]).collect();
    let late_rows = rows - late_start;
    let later =
        crate::forest::uniform_sample_indices(late_rows, n_late.min(late_rows), seed, 0x51a7_0002).into_iter().map(|row| order[late_start + row]).collect();
    (early, later)
}

impl Encoder {
    pub fn fit_arrow(
        batch: &RecordBatch, markers: &[SavedValue], allow_new_missing: bool, date_columns: Vec<(usize, String)>, seed: Option<u64>, stats: &EncoderOptions,
        context: StatContext<'_>) -> Result<(Self, Array2<u32>, Option<(Trend, Vec<f32>)>), ForestError> {
        let StatContext { target, order_column, agreement_sample_rows, detrend } = context;
        stats.validate()?;
        let detrend_y = if detrend {
            let Some(StatTarget::Regression(y)) = target else { return Err(invalid("detrend requires a regression target")); };
            if order_column.is_none() { return Err(invalid("detrend requires an order column")); }
            Some(y)
        } else { None };
        let names: Vec<_> = batch.schema().fields().iter().map(|field| field.name().clone()).collect();
        let rows = batch.num_rows();
        if rows == 0 || names.is_empty() { return Err(invalid("X must contain at least one row")); }
        if batch.num_columns() != markers.len() { return Err(invalid("missing_values must have one value per column")); }
        if order_column.is_some_and(|index| index >= names.len()) { return Err(invalid("order column is out of range")); }
        let date_parts = date_layout(&names, &date_columns)?;
        if let Some(target) = &target {
            match target {
                StatTarget::Regression(y) => { if y.len() != rows { return Err(invalid("target length must match the training rows")); } }
                StatTarget::Classes { codes, k } => {
                    if codes.len() != rows { return Err(invalid("target length must match the training rows")); }
                    if *k == 0 || codes.iter().any(|&c| c as usize >= *k) { return Err(invalid("targets contain a class outside 0..n_classes")); }
                }
                StatTarget::MultiLabel { labels, m, weights } => {
                    if *m == 0 || rows.checked_mul(*m) != Some(labels.len()) { return Err(invalid("target length must match the training rows")); }
                    if let Some(weights) = weights { crate::classification::validate_label_weights(weights, *m)?; }
                }
            }
        }
        let date_indices: Vec<_> = date_columns.iter().map(|(index, _)| *index).collect();
        let columns = arrow_columns(batch, markers, &date_indices)?;
        let reserved: Vec<_> = date_indices.into_iter().chain(order_column).collect();
        let bundles = automatic_bundles(&columns, &names, &reserved, date_parts.iter().map(|(_, name)| name.as_str()), seed);
        let (input_columns, logical_names) = input_layout(&names, bundles, date_parts)?;
        // A date's last part is its elapsed seconds.
        let order = order_column.map(|index| input_columns.iter().rposition(|source| source.indices() == [index]).unwrap());
        let columns = arrange_training_columns(columns, &input_columns, &logical_names)?;
        let natural_sort = stats.natural_sort;
        let mut fitted =
            columns.into_par_iter().zip(logical_names).map(|(column, name)| fit_arranged(column, name, natural_sort)).collect::<Result<Vec<_>, _>>()?;
        let stat_target = target.as_ref().filter(|_| stats.target_statistics);
        let order_codes = order.filter(|_| stat_target.is_some() || detrend).map(|position| fitted[position].order()).transpose()?;
        let era_rows = if agreement_sample_rows > 0 { agreement_sample_rows } else { rows };
        let eras = order_codes.filter(|_| stat_target.is_some()).map(|codes| ordered_eras(codes.base_and_table().0, era_rows, seed));
        let mut trend = detrend_y.and_then(|y| trend_fit(&fitted[order.unwrap()].column, order_codes.unwrap(), 0, y));
        if stat_target.is_some() || stats.frequency {
            let sample_limit = era_rows.min(MAX_RELIABILITY_SAMPLE);
            let reliability_sample = (eras.is_none() && rows > sample_limit && matches!(stat_target, Some(StatTarget::MultiLabel { .. })))
                .then(|| crate::forest::uniform_sample_indices(rows, sample_limit, seed, 0x51a7_0003));
            fitted.par_iter_mut().for_each(|fitted| derived_features(fitted, stat_target, eras.as_ref(), reliability_sample.as_deref(), stats));
        }
        if let Some((trend, _)) = &mut trend { trend.feature = fitted[..order.unwrap()].iter().map(|column| column.encodings.len()).sum(); }
        let mut physical: Vec<&Arc<[u32]>> = Vec::new();
        let mut projections = Vec::new();
        for column in &fitted {
            for encoding in &column.encodings {
                let (base, table) = encoding.codes.base_and_table();
                // Encodings that share a base come together: one column's, or one date's parts.
                if physical.last().is_none_or(|last| !Arc::ptr_eq(last, base)) { physical.push(base); }
                let missing =
                    if column.column.had_missing && matches!(encoding.kind, Encoding::Ordered) { column.column.cardinality() as u32 } else { u32::MAX };
                projections.push(Projection { column: physical.len() - 1, table: table.unwrap_or_default().to_vec(), missing, cutoffs: encoding.bounds.clone()
                });
            }
        }
        let matrix = assemble(&physical, rows);
        let encoder = Self { columns: fitted.into_iter().map(|mut fitted| {
            fitted.column.encodings = fitted.encodings.into_iter().map(|encoding| encoding.kind).collect();
            if fitted.column.stats.is_none() && let Values::Numeric(values) = &mut fitted.column.values { *values = Vec::new(); }
            fitted.column
        }).collect(), input_names: names, input_columns, allow_new_missing, natural_sort, projections };
        Ok((encoder, matrix, trend))
    }

    pub fn transform_arrow(&self, batch: &RecordBatch, markers: &[SavedValue]) -> Result<Array2<f32>, ForestError> {
        let schema = batch.schema();
        if schema.fields().len() != self.input_names.len() || schema.fields().iter().zip(&self.input_names).any(|(field, name)| field.name() != name) {
            return Err(invalid("prediction columns must match training columns"));
        }
        if batch.num_columns() != markers.len() { return Err(invalid("missing_values must have one value per column")); }
        if batch.num_rows() == 0 { return Err(invalid("X must contain at least one row")); }
        let direct_numeric = self.input_columns.len() == batch.num_columns() && markers.iter().all(|marker| marker.kind == 5 && marker.value.is_empty())
            && self.input_columns.iter().enumerate().all(|(i, source)| matches!(source, InputColumn::Direct(idx) if *idx == i))
            && self.columns.iter().all(Column::is_numeric) && batch.columns().iter().all(|array| is_number(array.data_type()));
        if direct_numeric {
            let encoded_cols = self.n_features();
            if encoded_cols == 0 { return Ok(Array2::zeros((batch.num_rows(), 0))); }
            let arrays = batch.columns().iter().map(|array| cast(array, &DataType::Float32)).collect::<Result<Vec<_>, _>>()
                .map_err(|error| invalid(format!("could not read Arrow column: {error}")))?;
            let arrays: Vec<_> = arrays.iter().map(|array| array.as_primitive::<Float32Type>()).collect();
            let mut data = vec![0.0; batch.num_rows() * encoded_cols];
            data.par_chunks_mut(encoded_cols).enumerate().try_for_each(|(row, output)| {
                let mut encoded = 0;
                for (array, column) in arrays.iter().zip(&self.columns) {
                    if column.encodings.is_empty() { continue; }
                    let (value, code) = match (!array.is_null(row)).then(|| array.value(row)) {
                        Some(value) if !value.is_finite() => { return Err(invalid(format!("column {:?} contains a non-finite numeric value", column.name))); }
                        Some(value) => {
                            let Values::Numeric(unique) = &column.values else { unreachable!() };
                            let code = column.stats.is_some().then(|| unique.binary_search_by(|candidate| candidate.total_cmp(&value)).ok()).flatten();
                            (value, code)
                        }
                        None if column.had_missing || self.allow_new_missing => (f32::NAN, column.had_missing.then_some(column.cardinality())),
                        None => {
                            return Err(invalid(format!("column {:?} has a missing value at row {row}, but had none during training", column.name)));
                        }
                    };
                    for encoding in &column.encodings {
                        output[encoded] = match encoding {
                            Encoding::Ordered => value, Encoding::Statistic(component) => column.stats.as_ref().unwrap().statistic(code, *component as usize),
                            Encoding::Counter => column.stats.as_ref().unwrap().count(code)
                        };
                        encoded += 1;
                    }
                }
                Ok::<_, ForestError>(())
            })?;
            return Ok(Array2::from_shape_vec((batch.num_rows(), encoded_cols), data).unwrap());
        }
        let date_indices: Vec<_> = self.date_columns().into_iter().map(|(index, _)| index).collect();
        self.transform(arrow_columns(batch, markers, &date_indices)?)
    }

    pub(crate) fn validate_loaded(&self) -> Result<(), ForestError> {
        if self.input_names.is_empty() || self.input_columns.len() != self.columns.len() {
            return Err(invalid("saved preprocessing schema dimensions are invalid"));
        }
        for source in &self.input_columns {
            match source {
                InputColumn::Direct(index) | InputColumn::DatePart { index, .. } if *index >= self.input_names.len() => {
                    return Err(invalid("saved input column index is out of range"));
                }
                InputColumn::DatePart { part, .. } if *part as usize >= DATE_PARTS.len() => { return Err(invalid("saved date part index is out of range")); }
                InputColumn::Bundle { indices, categories }
                    if indices.len() < 2 || indices.len() != categories.len() || indices.iter().any(|&index| index >= self.input_names.len()) =>
                { return Err(invalid("saved automatic bundle is invalid")); }
                _ => {}
            }
        }
        for column in &self.columns {
            let values_ok = match &column.values {
                Values::Numeric(unique) => {
                    if column.stats.is_some() { unique.len() == column.cardinality } else { unique.is_empty() || unique.len() == column.cardinality }
                }
                Values::Text(unique) | Values::Categorical(unique) => unique.len() == column.cardinality,
            };
            if !values_ok { return Err(invalid("saved column values do not match cardinality")); }
            let statistic_components = column.encodings.iter().filter_map(|encoding| match encoding {
                Encoding::Statistic(component) => Some(*component as usize + 1), _ => None
            }).max().unwrap_or(0);
            let needs_stats = statistic_components > 0 || column.encodings.iter().any(|encoding| matches!(encoding, Encoding::Counter));
            match &column.stats {
                None if needs_stats => return Err(invalid("saved statistic encoding has no level table")), Some(stats)
                    if stats.counts.len() != column.cardinality() + usize::from(column.had_missing) || stats.values.len() != stats.priors.len()
                        || stats.values.iter().any(|values| values.len() != stats.counts.len()) || stats.values.len() < statistic_components =>
                { return Err(invalid("saved level table is invalid")); } _ => {}
            }
        }
        Ok(())
    }

    fn transform(&self, columns: Vec<RawColumn>) -> Result<Array2<f32>, ForestError> {
        let rows = validate_rows(&columns, &self.input_names)?;
        let names: Vec<_> = self.columns.iter().map(|column| column.name.clone()).collect();
        let columns = arrange_inference_columns(columns, &self.input_columns, &names)?;
        let encoded: Result<Vec<_>, _> = columns.into_par_iter().zip(&self.columns).zip(&self.input_columns).map(|((raw, fitted), source)| {
            transform_column(raw, fitted, self.allow_new_missing || matches!(source, InputColumn::DatePart { .. }), self.natural_sort)
        }).collect();
        Ok(assemble(&encoded?.into_iter().flatten().collect::<Vec<_>>(), rows))
    }

    pub fn columns(&self) -> &[Column] { &self.columns }

    pub fn input_names(&self) -> &[String] { &self.input_names }

    /// The position and format of each date column.
    pub fn date_columns(&self) -> Vec<(usize, String)> {
        self.input_columns.iter().filter_map(|source| match source {
            InputColumn::DatePart { index, format, part: 0 } => Some((*index, format.clone())), _ => None
        }).collect()
    }

    pub fn bundle_layout(&self) -> Vec<(String, Vec<usize>, Vec<String>)> {
        self.input_columns.iter().zip(&self.columns).filter_map(|(source, column)| match source {
            InputColumn::Bundle { indices, categories } => Some((column.name.clone(), indices.clone(), categories.clone())), _ => None
        }).collect()
    }

    pub fn date_values_arrow(&self, batch: &RecordBatch, markers: &[SavedValue]) -> Result<Array2<f32>, ForestError> {
        let dates = self.date_columns();
        if dates.is_empty() { return Ok(Array2::zeros((batch.num_rows(), 0))); }
        let date_indices: Vec<_> = dates.iter().map(|(index, _)| *index).collect();
        let raw = arrow_columns(batch, markers, &date_indices)?;
        let parsed: Result<Vec<_>, _> = dates.iter().map(|(index, format)| parse_dates(&raw[*index], format, &self.input_names[*index])).collect();
        let parsed = parsed?;
        let mut data = Vec::with_capacity(batch.num_rows() * dates.len() * DATE_PARTS.len());
        for row in 0..batch.num_rows() {
            for values in &parsed { for part in 0..DATE_PARTS.len() { data.push(values[row].map_or(f32::NAN, |value| date_value(value, part as u8))); } }
        }
        Ok(Array2::from_shape_vec((batch.num_rows(), dates.len() * DATE_PARTS.len()), data).unwrap())
    }

    /// The contiguous matrix `x` with what its ranks stand for, after checking that this encoder could have produced it.
    pub(crate) fn training_data<'a>(&'a self, x: ArrayView2<'a, u32>, y_len: usize) -> Result<TrainingData<'a>, ForestError> {
        if x.nrows() == 0 { return Err(invalid("training data must contain at least one row")); }
        if x.nrows() > u32::MAX as usize { return Err(invalid("training data cannot exceed 2^32-1 rows")); }
        if x.nrows() != y_len { return Err(invalid(format!("X has {} rows but y has {y_len} values", x.nrows()))); }
        if self.projections.len() != self.n_features() { return Err(invalid("an encoder loaded from a file cannot train a new forest")); }
        let columns = self.projections.iter().map(|feature| feature.column + 1).max().unwrap_or(0);
        if x.ncols() != columns { return Err(invalid(format!("the encoder produced {columns} training columns, got {}", x.ncols()))); }
        for (feature, source) in self.projections.iter().enumerate() {
            let ranks = if source.table.is_empty() { source.cutoffs.len() } else { source.table.len() };
            if x.column(source.column).iter().any(|&rank| rank as usize >= ranks) {
                return Err(invalid(format!("encoded feature {feature} contains a rank outside its cutoffs")));
            }
        }
        Ok(TrainingData { data: x.to_slice().unwrap(), n_rows: x.nrows(), n_columns: columns, features: &self.projections })
    }

    /// The training matrix column that each encoded feature reads directly, or `u32::MAX` for one that reads a column through a lookup table.
    pub fn direct_columns(&self) -> Vec<u32> {
        self.projections.iter().map(|feature| if feature.table.is_empty() { feature.column as u32 } else { u32::MAX }).collect()
    }

    /// The number of encoded features.
    pub fn n_features(&self) -> usize { self.columns.iter().map(|column| column.encodings.len()).sum() }
}

fn text_input(raw: RawColumn) -> Vec<Option<String>> {
    match raw.into_simple() {
        RawColumn::Text(values) => values,
        RawColumn::Numeric(values) => {
            values.into_iter().map(|value| value.map(|value| if value.fract() == 0.0 { format!("{value:.1}") } else { value.to_string() })).collect()
        }
        RawColumn::Categorical { .. } | RawColumn::Bundle { .. } => unreachable!(),
    }
}

fn transform_column(raw: RawColumn, fitted: &Column, allow_new_missing: bool, natural: bool) -> Result<Vec<Vec<f32>>, ForestError> {
    if fitted.encodings.is_empty() { return Ok(Vec::new()); }
    if !fitted.had_missing && !allow_new_missing && let Some(row) = raw.missing().iter().position(|missing| *missing) {
        return Err(invalid(format!("column {:?} has a missing value at row {row}, but had none during training", fitted.name)));
    }
    let missing_code = fitted.had_missing.then(|| fitted.cardinality());
    let (ordered, codes): (Vec<f32>, Vec<Option<usize>>) = match &fitted.values {
        Values::Numeric(unique) => {
            let values = raw_numeric(raw, &fitted.name, || invalid(format!("column {:?} was numeric during training", fitted.name)))?;
            // Only statistics read a number's code, which takes a search to find.
            let codes = if fitted.stats.is_none() { Vec::new() } else {
                values.iter().map(|value| value.map_or(missing_code, |value| unique.binary_search_by(|candidate| candidate.total_cmp(&value)).ok())).collect()
            };
            (values.into_iter().map(|value| value.unwrap_or(f32::NAN)).collect(), codes)
        }
        Values::Text(unique) => text_input(raw).iter().map(|value| match value.as_ref().map(|value| level_code(unique, value, natural)) {
            None => (f32::NAN, missing_code), Some(Ok(index)) => (index as f32, Some(index)), Some(Err(index)) => (index as f32 - 0.5, None)
        }).unzip(),
        Values::Categorical(_) => {
            let RawColumn::Bundle { codes, .. } = raw else { return Err(invalid(format!("column {:?} expected bundled input", fitted.name))); };
            codes.into_iter().map(|code| code.map_or((f32::NAN, missing_code), |code| (code as f32, Some(code as usize)))).unzip()
        }
    };
    let stats = || fitted.stats.as_ref().unwrap();
    Ok(fitted.encodings.iter().map(|encoding| match encoding {
        Encoding::Ordered => ordered.clone(),
        Encoding::Statistic(component) => codes.iter().map(|&code| stats().statistic(code, *component as usize)).collect(),
        Encoding::Counter => codes.iter().map(|&code| stats().count(code)).collect(),
    }).collect())
}
