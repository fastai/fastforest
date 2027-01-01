use std::{collections::{HashMap, HashSet}, sync::Arc};

use arrow_array::cast::AsArray;
use arrow_array::types::{Float32Type, Float64Type, Int32Type};
use arrow_array::{Array, ArrayRef, Float32Array, Int32Array, LargeStringArray, RecordBatch, StringArray, StringViewArray};
use arrow_cast::cast;
use arrow_cast::display::array_value_to_string;
use arrow_schema::DataType;
use chrono::{DateTime, Datelike, NaiveDate, NaiveDateTime, NaiveTime, Timelike};
use ndarray::Array2;
use rand::{RngExt, SeedableRng, rngs::StdRng};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::projection::{EncodedData, Projection};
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

enum StrData<'a> { Utf8(&'a StringArray), Large(LargeStringArray), View(&'a StringViewArray) }

pub(crate) struct StrCol<'a> { data: StrData<'a>, marker: Option<&'a SavedValue> }

impl<'a> StrCol<'a> {
    pub(crate) fn new(array: &'a ArrayRef, marker: Option<&'a SavedValue>) -> Result<Self, ForestError> {
        let data = match array.data_type() {
            DataType::Utf8 => StrData::Utf8(array.as_string::<i32>()), DataType::LargeUtf8 => StrData::Large(array.as_string::<i64>().clone()),
            DataType::Utf8View => StrData::View(array.as_string_view()),
            _ => StrData::Large(cast_array(array.as_ref(), DataType::LargeUtf8)?.as_string::<i64>().clone())
        };
        Ok(Self { data, marker })
    }

    fn len(&self) -> usize { match &self.data { StrData::Utf8(a) => a.len(), StrData::Large(a) => a.len(), StrData::View(a) => a.len() } }

    #[inline]
    pub(crate) fn get(&self, r: usize) -> Option<&str> {
        match &self.data {
            StrData::Utf8(a) => (!a.is_null(r)).then(|| a.value(r)), StrData::Large(a) => (!a.is_null(r)).then(|| a.value(r)),
            StrData::View(a) => (!a.is_null(r)).then(|| a.value(r))
        }.filter(|v| self.marker.is_none_or(|m| !marker_matches(v, m)))
    }

    fn iter(&self) -> impl Iterator<Item = Option<&str>> + '_ { (0..self.len()).map(|r| self.get(r)) }
}

#[inline]
fn f32_at(a: &Float32Array, mk: Option<f64>, r: usize) -> Option<f32> { (!a.is_null(r)).then(|| a.value(r)).filter(|&v| !numeric_missing(v as f64, mk)) }

fn f32_iter(a: &Float32Array, mk: Option<f64>) -> impl Iterator<Item = Option<f32>> + Clone + '_ { (0..a.len()).map(move |r| f32_at(a, mk, r)) }

#[inline]
fn dict_at<'a, T>(keys: &Int32Array, values: &'a [Option<T>], row: usize) -> Option<&'a T> {
    (!keys.is_null(row)).then(|| keys.value(row)).and_then(|k| values.get(usize::try_from(k).ok()?)?.as_ref())
}

enum ArrowCol<'a> { F32(Float32Array, Option<f64>), Str(StrCol<'a>), Dict { keys: Int32Array, values: StrCol<'a> } }

impl ArrowCol<'_> {
    fn len(&self) -> usize { match self { Self::F32(a, _) => a.len(), Self::Str(s) => s.len(), Self::Dict { keys, .. } => keys.len() } }

    fn to_numeric(&self, name: &str, non_numeric_err: impl FnOnce() -> ForestError) -> Result<Vec<Option<f32>>, ForestError> {
        let non_finite = || ForestError::new(format!("column {name:?} contains a non-finite numeric value"));
        match self {
            Self::F32(a, mk) => f32_iter(a, *mk).map(|v| match v {
                None => Ok(None), Some(v) if !v.is_finite() => Err(non_finite()), Some(v) => Ok(Some(v))
            }).collect(),
            Self::Str(s) => try_parse_numeric(s, name)?.ok_or_else(non_numeric_err),
            Self::Dict { keys, values } => {
                let parsed: Vec<_> = values.iter().map(|v| v.map(|s| s.parse::<f32>().ok())).collect();
                let mut err = Some(non_numeric_err);
                (0..keys.len()).map(|r| match dict_at(keys, &parsed, r).copied() {
                    None => Ok(None), Some(None) => Err(err.take().unwrap()()), Some(Some(v)) if !v.is_finite() => Err(non_finite()),
                    Some(Some(v)) => Ok(Some(v))
                }).collect()
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub enum Encoding { Ordered, Statistic(u8), Counter }

#[derive(Clone, Debug, Serialize, Deserialize)]
enum Values { Numeric(Vec<f32>), Text(Vec<String>), Categorical(Vec<String>) }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Column {
    name: String, source: InputColumn, values: Values, cardinality: usize, all_int: bool, median_numeric: Option<f32>, median_text: Option<String>,
    had_missing: bool, encodings: Vec<Encoding>, stats: Option<LevelStats>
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
struct FittedColumn { column: Column, encodings: Vec<FittedEncoding>, counts: Vec<u32> }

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
        self.encodings.first().map(|encoding| &encoding.codes).ok_or_else(|| ForestError::new("order column must contain at least two distinct values"))
    }
}

#[derive(Clone)]
struct DateBase { codes: Arc<[u32]>, distinct: Arc<[NaiveDateTime]> }

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Encoder {
    columns: Vec<Column>, input_names: Vec<String>, markers: Vec<SavedValue>, date_columns: Vec<(usize, String)>, allow_new_missing: bool, natural_sort: bool,
    auto_dates: bool
}

/// Where a logical column's values come from in the input.
#[derive(Clone, Debug, Serialize, Deserialize)]
enum InputColumn { Direct(usize), Bundle(Vec<usize>), DatePart { date: usize, part: u8 } }

impl InputColumn {
    fn indices<'a>(&'a self, dates: &'a [(usize, String)]) -> &'a [usize] {
        match self {
            Self::Direct(index) => std::slice::from_ref(index), Self::Bundle(indices) => indices,
            Self::DatePart { date, .. } => std::slice::from_ref(&dates[*date].0)
        }
    }
}

/// The number that `marker` stands for in a numeric column. An integer marker matches only where the number holds it exactly, and a text marker only a number that prints the same.
fn numeric_marker(marker: &SavedValue) -> Option<f64> {
    match marker {
        SavedValue::Int(i) => { let f = *i as f64; (f < (1u128 << 127) as f64 && f as i128 == *i).then_some(f) } SavedValue::Float(f) => Some(*f),
        SavedValue::Text(s) => s.parse::<f64>().ok().filter(|f| f.to_string() == *s), SavedValue::Null | SavedValue::Bool(_) => None
    }
}

pub(crate) fn marker_matches(value: &str, marker: &SavedValue) -> bool {
    match marker {
        SavedValue::Null => value.is_empty(), SavedValue::Bool(b) => value == if *b { "true" } else { "false" },
        SavedValue::Int(i) => value.parse::<i128>().ok() == Some(*i),
        SavedValue::Float(f) => value.parse::<f64>().is_ok_and(|v| if f.is_nan() { v.is_nan() } else { v == *f }), SavedValue::Text(s) => value == s
    }
}

/// Whether a column holds text, or dates and times that are read as text.
pub(crate) fn is_text(data_type: &DataType) -> bool {
    data_type.is_string()
        || matches!(data_type, DataType::Utf8View | DataType::Date32 | DataType::Date64 | DataType::Timestamp(_, _) | DataType::Time32(_) | DataType::Time64(_))
}

#[inline]
fn numeric_missing(value: f64, marker: Option<f64>) -> bool { marker.is_some_and(|mk| value == mk || value.is_nan() && mk.is_nan()) }

fn cast_array(array: &dyn Array, to: DataType) -> Result<ArrayRef, ForestError> {
    cast(array, &to).map_err(|error| ForestError::new(format!("could not read Arrow column: {error}")))
}

fn arrow_col<'a>(array: &'a ArrayRef, marker: &'a SavedValue, as_text: bool) -> Result<ArrowCol<'a>, ForestError> {
    Ok(match array.data_type() {
        DataType::Dictionary(_, _) => {
            let dict = array.as_any_dictionary();
            ArrowCol::Dict { keys: cast_array(dict.keys(), DataType::Int32)?.as_primitive::<Int32Type>().clone(),
                values: StrCol::new(dict.values(), Some(marker))? }
        }
        dt if as_text || is_text(dt) => ArrowCol::Str(StrCol::new(array, Some(marker))?),
        DataType::Null => ArrowCol::F32(Float32Array::new_null(array.len()), None),
        DataType::Boolean => {
            let missing = ["false", "true"].map(|v| marker_matches(v, marker));
            let vals = array.as_boolean().iter().map(|v| v.filter(|&b| !missing[usize::from(b)]).map(f32::from));
            ArrowCol::F32(Float32Array::from_iter(vals), None)
        }
        DataType::Float32 => ArrowCol::F32(array.as_primitive::<Float32Type>().clone(), numeric_marker(marker)),
        dt if dt.is_integer() || dt.is_floating() => match numeric_marker(marker) {
            Some(mk) => {
                let f64s = cast_array(array.as_ref(), DataType::Float64)?;
                let vals = f64s.as_primitive::<Float64Type>().iter().map(|v| v.filter(|&v| !numeric_missing(v, Some(mk))).map(|v| v as f32));
                ArrowCol::F32(Float32Array::from_iter(vals), None)
            }
            None => ArrowCol::F32(cast_array(array.as_ref(), DataType::Float32)?.as_primitive::<Float32Type>().clone(), None),
        },
        dt => return Err(ForestError::new(format!("unsupported Arrow column type {dt}"))),
    })
}

fn indicator_bit(value: f32) -> Option<bool> { if value == 0. { Some(false) } else if value == 1. { Some(true) } else { None } }

fn with_bits<R>(column: &ArrowCol<'_>, f: impl FnOnce(&dyn Fn(usize) -> Option<bool>) -> R) -> R {
    let text_bit = |v: Option<&str>| indicator_bit(v?.parse().ok()?);
    match column {
        ArrowCol::F32(a, mk) => f(&|r| f32_at(a, *mk, r).and_then(indicator_bit)), ArrowCol::Str(s) => f(&|r| text_bit(s.get(r))),
        ArrowCol::Dict { keys, values } => { let bits: Vec<_> = values.iter().map(text_bit).collect(); f(&|r| dict_at(keys, &bits, r).copied()) }
    }
}

fn disjoint_bits(a: &[u64], b: &[u64]) -> bool { a.iter().zip(b).all(|(&x, &y)| x & y == 0) }

/// The sampled active bitset and active count of a column that is complete 0/1 on `sample` (both 0 and 1 occur).
fn binary_sample_bits(column: &ArrowCol<'_>, sample: &[usize]) -> Option<(Vec<u64>, usize)> {
    if matches!(column, ArrowCol::F32(a, _) if a.null_count() > 0) || matches!(column, ArrowCol::Dict { keys, .. } if keys.null_count() > 0) { return None; }
    with_bits(column, |bit| {
        let (mut bits, mut count) = (vec![0u64; sample.len().div_ceil(64)], 0usize);
        for (pos, &row) in sample.iter().enumerate() {
            if bit(row)? {
                bits[pos / 64] |= 1u64 << (pos % 64);
                count += 1;
            }
        }
        (count > 0 && count < sample.len()).then_some((bits, count))
    })
}

fn bundle_prefix(names: &[String]) -> String {
    let mut prefix = names[0].clone();
    for name in &names[1..] {
        let bytes = prefix.chars().zip(name.chars()).take_while(|(left, right)| left == right).map(|(value, _)| value.len_utf8()).sum();
        prefix.truncate(bytes);
    }
    prefix.trim_end_matches(|value: char| value.is_ascii_digit() || matches!(value, '_' | '-' | '.' | ' ')).to_owned()
}

/// Detect mutually exclusive binary column groups. `reserved` columns stay as they are.
fn detect_bundles(columns: &[ArrowCol<'_>], reserved: &[usize], seed: Option<u64>) -> Vec<Vec<usize>> {
    let rows = columns[0].len();
    let sample = crate::forest::uniform_sample_indices(rows, rows.min(BUNDLE_SAMPLE_ROWS), seed, 0xb3e7_68d1);
    let sample_len = sample.len();
    let raw: Vec<_> = (0..columns.len()).into_par_iter().filter(|index| !reserved.contains(index))
        .filter_map(|col| binary_sample_bits(&columns[col], &sample).map(|(bits, count)| (col, bits, count))).collect();
    if raw.len() < 2 { return Vec::new(); }
    let has_partner: Vec<_> = (0..raw.len()).map(|i| raw.iter().enumerate().any(|(j, o)| j != i && disjoint_bits(&raw[i].1, &o.1))).collect();
    let mut candidates: Vec<_> = raw.into_par_iter().zip(has_partner)
        .filter_map(|(c, ok)| (ok && (sample_len == rows || with_bits(&columns[c.0], |bit| (0..rows).all(|r| bit(r).is_some())))).then_some(c)).collect();
    if candidates.len() < 2 { return Vec::new(); }
    candidates.sort_unstable_by_key(|&(col, _, count)| (std::cmp::Reverse(count), col));
    let mut groups: Vec<(Vec<_>, Vec<u64>, _)> = Vec::new();
    for (col, bits, count) in candidates {
        let best = groups.iter().enumerate().filter(|(_, (_, union, total))| total + count <= sample_len && disjoint_bits(union, &bits))
            .max_by_key(|&(i, (_, _, total))| (*total, std::cmp::Reverse(i))).map(|(i, _)| i);
        if let Some(i) = best {
            let (members, union, total) = &mut groups[i];
            members.push((col, count));
            for (u, b) in union.iter_mut().zip(bits) { *u |= b; }
            *total += count;
        } else { groups.push((vec![(col, count)], bits, count)); }
    }
    let log_threshold = MAX_BUNDLE_CHANCE.ln();
    let mut bundles: Vec<Vec<usize>> = groups.into_iter().filter_map(|(mut members, _, mut total)| {
        while members.len() >= 2 && total * 2 > sample_len {
            let prev = members.len();
            members.retain(|&(_, c)| (c as f64) * (-(((total - c) as f64) / sample_len as f64)).ln_1p() <= log_threshold);
            if members.len() == prev { break; }
            total = members.iter().map(|&(_, c)| c).sum();
        }
        if members.len() < 2 || total * 2 <= sample_len { return None; }
        members.sort_unstable_by_key(|&(col, c)| (c, col));
        Some(members.into_iter().map(|(col, _)| col).collect())
    }).collect();
    bundles.sort_unstable_by_key(|indices| *indices.iter().min().unwrap());
    bundles
}

fn unique_name(used: &mut HashSet<String>, candidates: impl IntoIterator<Item = String>) -> String {
    candidates.into_iter().find(|name| !name.is_empty() && used.insert(name.clone())).unwrap()
}

fn logical_layout(names: &[String], date_columns: &[(usize, String)], bundles: Vec<Vec<usize>>) -> Vec<(InputColumn, String)> {
    let grouped: HashSet<_> = bundles.iter().flatten().copied().chain(date_columns.iter().map(|&(i, _)| i)).collect();
    let direct = names.iter().cloned().enumerate().filter(|(i, _)| !grouped.contains(i)).map(|(i, name)| (InputColumn::Direct(i), name));
    let mut used: HashSet<String> = names.iter().cloned().collect();
    let mut date_parts = Vec::with_capacity(date_columns.len() * DATE_PARTS.len());
    for (date, (index, _)) in date_columns.iter().enumerate() {
        let name = &names[*index];
        let prefix = name.strip_suffix("Date").or_else(|| name.strip_suffix("date")).unwrap_or(name);
        for (part, suffix) in (0..).zip(DATE_PARTS) {
            let base = format!("{prefix}{suffix}");
            let part_name = unique_name(&mut used, [base.clone(), format!("{name}_{suffix}")].into_iter().chain((1..).map(|k| format!("{base}_{k}"))));
            date_parts.push((InputColumn::DatePart { date, part }, part_name));
        }
    }
    let bundle_cols: Vec<_> = bundles.into_iter().map(|indices| {
        let members: Vec<_> = indices.iter().map(|&i| names[i].clone()).collect();
        let name = unique_name(&mut used, std::iter::once(bundle_prefix(&members)).chain((1..).map(|k| format!("bundle_{k}"))));
        (InputColumn::Bundle(indices), name)
    }).collect();
    direct.chain(bundle_cols).chain(date_parts).collect()
}

fn detect_dates(batch: &RecordBatch, markers: &[SavedValue], seed: Option<u64>) -> Result<Vec<(usize, String)>, ForestError> {
    let sample = crate::forest::uniform_sample_indices(batch.num_rows(), batch.num_rows().min(200), seed, 0x2d4a_7f18);
    let formats = date_formats();
    let detected: Result<Vec<_>, ForestError> = batch.columns().par_iter().zip(markers).enumerate().map(|(column, (array, marker))| {
        let mut candidates = formats.clone();
        let mut observed = false;
        for &row in &sample {
            if array.is_null(row) { continue; }
            let value =
                array_value_to_string(array.as_ref(), row).map_err(|error| ForestError::new(format!("could not inspect Arrow date value: {error}")))?;
            if marker_matches(&value, marker) { continue; }
            observed = true;
            candidates.retain(|format| parse_date(&value, format).is_some());
            if candidates.is_empty() { break; }
        }
        Ok((observed && !candidates.is_empty()).then(|| (column, candidates.remove(0))))
    }).collect();
    Ok(detected?.into_iter().flatten().collect())
}

fn try_parse_numeric(values: &StrCol<'_>, name: &str) -> Result<Option<Vec<Option<f32>>>, ForestError> {
    let mut parsed = Vec::with_capacity(values.len());
    for value in values.iter() {
        let Some(value) = value else { parsed.push(None); continue; };
        let Ok(value) = value.parse::<f32>() else { return Ok(None); };
        if !value.is_finite() { return Err(ForestError::new(format!("column {name:?} contains a non-finite numeric value"))); }
        parsed.push(Some(value));
    }
    Ok(Some(parsed))
}

fn collapse_bundle(columns: &[&ArrowCol<'_>], name: &str) -> Result<Vec<Option<u32>>, ForestError> {
    let indicators: Vec<_> = columns.iter()
        .map(|column| column.to_numeric(name, || ForestError::new(format!("bundle {name:?} must contain only numeric indicator columns"))))
        .collect::<Result<_, _>>()?;
    let rows = indicators.first().map_or(0, Vec::len);
    (0..rows).into_par_iter().map(|row| {
        let (mut active, mut missing) = (None, false);
        for (member, values) in indicators.iter().enumerate() {
            match values[row] {
                None => missing = true, Some(0.) => {} Some(1.) => { active.get_or_insert(member as u32 + 1); }
                Some(_) => return Err(ForestError::new(format!("bundle {name:?} has a value other than 0 or 1 at row {row}")))
            }
        }
        Ok(active.or((!missing).then_some(0)))
    }).collect()
}

fn parse_date(value: &str, format: &str) -> Option<NaiveDateTime> {
    let parsed = DateTime::parse_from_str(value, format).map(|value| value.naive_utc()).ok().or_else(|| NaiveDateTime::parse_from_str(value, format).ok())
        .or_else(|| NaiveDate::parse_from_str(value, format).ok().and_then(|date| date.and_hms_opt(0, 0, 0)))
        .or_else(|| NaiveTime::parse_from_str(value, format).ok().map(|time| NaiveDate::from_ymd_opt(1900, 1, 1).unwrap().and_time(time)))?;
    (!(format.contains("%Y") || format.contains("%y")) || (1900..=2100).contains(&parsed.year())).then_some(parsed)
}

fn parse_dates(raw: &ArrowCol<'_>, format: &str) -> Vec<Option<NaiveDateTime>> {
    match raw {
        ArrowCol::Str(s) => (0..s.len()).into_par_iter().map(|r| s.get(r).and_then(|v| parse_date(v, format))).collect(),
        ArrowCol::Dict { keys, values } => {
            let parsed: Vec<_> = values.iter().map(|v| parse_date(v?, format)).collect();
            (0..keys.len()).into_par_iter().map(|r| dict_at(keys, &parsed, r).copied()).collect()
        }
        ArrowCol::F32(_, _) => unreachable!(),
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

/// Each row's level, or `levels` where the value is missing, and the number of rows at each level (plus missing at the end if any).
fn level_codes<T>(values: impl Iterator<Item = Option<T>>, levels: usize, level: impl Fn(T) -> usize) -> (FitCodes, Vec<u32>) {
    let mut counts = vec![0u32; levels + 1];
    let codes: Vec<_> = values.map(|value| {
        let slot = value.map_or(levels, &level);
        counts[slot] += 1;
        slot as u32
    }).collect();
    if counts[levels] == 0 { counts.pop(); }
    (FitCodes::Materialized(codes.into()), counts)
}

/// The level of the middle row in level order.
fn median_level(counts: &[u32]) -> Option<usize> {
    let (middle, mut seen) = (counts.iter().map(|&c| c as usize).sum::<usize>() / 2, 0usize);
    counts.iter().position(|&count| { seen += count as usize; seen > middle })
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

fn empty_fitted_column(name: String, source: InputColumn) -> FittedColumn {
    FittedColumn { column: Column { name, source, values: Values::Text(Vec::new()), cardinality: 0, all_int: false, median_numeric: None, median_text: None,
            had_missing: true, encodings: Vec::new(), stats: None }, encodings: Vec::new(), counts: Vec::new() }
}

/// `codes` holds each row's level in `values`, or one more than the last level for a missing value, and `counts` the rows at each level (plus missing if any).
fn finish_column(name: String, source: InputColumn, values: Values, codes: FitCodes, counts: Vec<u32>, all_int: bool) -> FittedColumn {
    let cardinality = match &values { Values::Numeric(unique) => unique.len(), Values::Text(unique) | Values::Categorical(unique) => unique.len() };
    let had_missing = counts.len() > cardinality;
    let median = median_level(&counts[..cardinality]);
    let (median_numeric, median_text, mut bounds) = match &values {
        Values::Numeric(unique) => (median.map(|level| unique[level]), None, rank_bounds(unique)),
        Values::Text(unique) | Values::Categorical(unique) => {
            (None, median.map(|level| unique[level].clone()), (0..unique.len()).map(|level| level.saturating_sub(1) as f32).collect())
        }
    };
    if had_missing { bounds.push(f32::MAX); }
    let encodings = if bounds.len() > 1 { vec![FittedEncoding { kind: Encoding::Ordered, bounds, codes }] } else { Vec::new() };
    FittedColumn { column: Column { name, source, values, cardinality, all_int, median_numeric, median_text, had_missing, encodings: Vec::new(), stats: None },
        encodings, counts }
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
    pub fn validate(&self) -> Result<(), ForestError> {
        if self.min_rows_per_level == 0 { return Err(ForestError::new("min_rows_per_level must be positive")); }
        if !self.min_stat_agreement.is_finite() || !(0.0..=1.0).contains(&self.min_stat_agreement) {
            return Err(ForestError::new("min_stat_agreement must be between zero and one"));
        }
        if self.stat_components == 0 || self.stat_components > 256 { return Err(ForestError::new("stat_components must be between 1 and 256")); }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FitOptions<'a> {
    pub markers: Option<&'a [SavedValue]>, pub allow_new_missing: bool, pub date_columns: Option<&'a [(usize, String)]>, pub order_column: Option<usize>,
    pub agreement_sample_rows: Option<usize>, pub seed: Option<u64>, pub stats: EncoderOptions
}

impl FitOptions<'_> {
    pub fn validate(&self) -> Result<(), ForestError> {
        self.stats.validate()?;
        if self.agreement_sample_rows == Some(0) { return Err(ForestError::new("agreement_sample_rows must be positive")); }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub enum StatTarget<'a> { Regression(&'a [f32]), Classes { codes: &'a [u32], k: usize }, MultiLabel { labels: &'a [u8], m: usize, weights: Option<&'a [f32]> } }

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

fn era_agreement(levels: usize, minimum: f32, prior: f32, early: impl Fn(usize) -> Option<f32>, late: impl Fn(usize) -> Option<(u32, f32)>) -> bool {
    let (mut predicted, mut observed, mut weights) = (Vec::new(), Vec::new(), Vec::new());
    for level in 0..levels {
        let Some((n_late, obs)) = late(level) else { continue; };
        predicted.push(early(level).unwrap_or(prior));
        observed.push(obs);
        weights.push(n_late as f64);
    }
    rank_agreement(&predicted, &observed, &weights, minimum)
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
    let prior = (early.iter().map(|&row| y[row] as f64).sum::<f64>() / early.len() as f64) as f32;
    let (early_counts, early_sums) = level_totals(early);
    let (late_counts, late_sums) = level_totals(later);
    era_agreement(
        levels, minimum, prior, |c| (early_counts[c] >= floor).then(|| (early_sums[c] / early_counts[c] as f64) as f32),
        |c| (late_counts[c] > 0).then(|| (late_counts[c], (late_sums[c] / late_counts[c] as f64) as f32)))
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

enum StatGate { Off, Eras { early: Vec<usize>, later: Vec<usize>, floor: u32, minimum: f32 }, Reliability { sample: Option<Vec<usize>>, minimum: f32 } }

impl StatGate {
    fn new(target: Option<&StatTarget<'_>>, order_codes: Option<&FitCodes>, era_rows: usize, rows: usize, seed: Option<u64>, stats: &EncoderOptions) -> Self {
        if target.is_none() || stats.min_stat_agreement == 0.0 { return Self::Off; }
        if let Some(codes) = order_codes {
            let (early, later) = ordered_eras(codes.base_and_table().0, era_rows, seed);
            let floor = (stats.min_rows_per_level * (early.len() + later.len())).div_ceil(rows).max(1) as u32;
            return Self::Eras { early, later, floor, minimum: stats.min_stat_agreement };
        }
        let limit = era_rows.min(MAX_RELIABILITY_SAMPLE);
        let sample = (rows > limit && matches!(target, Some(StatTarget::MultiLabel { .. })))
            .then(|| crate::forest::uniform_sample_indices(rows, limit, seed, 0x51a7_0003));
        Self::Reliability { sample, minimum: stats.min_stat_agreement }
    }
}

struct ClassProfiles<'a> { codes: &'a FitCodes, target: StatTarget<'a>, cells: Vec<u32>, totals: Vec<u32>, pooled: Vec<f64>, scales: Vec<f64>, k: usize }

impl<'a> ClassProfiles<'a> {
    fn fit(codes: &'a FitCodes, target: StatTarget<'a>, levels: usize, rows: impl Iterator<Item = usize>) -> Self {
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
        Self { codes, target, cells, totals, pooled, scales, k }
    }

    fn profile(&self, row: &[u32], inv_total: f64, class: usize) -> f64 { (row[class] as f64 * inv_total - self.pooled[class]) * self.scales[class] }

    fn dot(&self, level: usize, axis: &[f64]) -> f64 {
        let (row, inv_total) = (&self.cells[level * self.k..(level + 1) * self.k], 1.0 / self.totals[level] as f64);
        (0..self.k).map(|class| self.profile(row, inv_total, class) * axis[class]).sum()
    }

    fn project(&self, floor: u32, axis: &[f64]) -> Vec<f32> {
        (0..self.totals.len()).map(|level| if self.totals[level] < floor { 0.0 } else { self.dot(level, axis) as f32 }).collect()
    }

    fn reliability(&self, floor: u32, axis: &[f64], sample: Option<&[usize]>) -> f32 {
        let weights: Vec<f64> = self.scales.iter().zip(axis).map(|(&s, &a)| s * a).collect();
        let is_classes = matches!(self.target, StatTarget::Classes { .. });
        let (mut means, mut supported, mut ss_within) = (if is_classes { Vec::new() } else { vec![0f64; self.totals.len()] }, Vec::new(), 0.0f64);
        for (level, &n) in self.totals.iter().enumerate() {
            if n < floor { continue; }
            let row = &self.cells[level * self.k..(level + 1) * self.k];
            let mean = row.iter().zip(&weights).map(|(&c, &w)| c as f64 * w).sum::<f64>() / n as f64;
            supported.push((n as f64, mean));
            if is_classes { ss_within += row.iter().zip(&weights).map(|(&c, &w)| c as f64 * (w - mean) * (w - mean)).sum::<f64>(); }
            else { means[level] = mean; }
        }
        match self.target {
            StatTarget::Classes { .. } => reliability_from_noise(&supported, ss_within, None),
            StatTarget::MultiLabel { labels, .. } => {
                let mut dof = 0.0f64;
                let mut visit = |row: usize| {
                    let level = self.codes.at(row) as usize;
                    let n = self.totals[level];
                    if n < floor { return; }
                    let row_y = &labels[row * self.k..(row + 1) * self.k];
                    let value: f64 = row_y.iter().zip(&weights).filter_map(|(&active, &w)| (active != 0).then_some(w)).sum();
                    let diff = value - means[level];
                    ss_within += diff * diff;
                    dof += (n - 1) as f64 / n as f64;
                };
                match sample { Some(rows) => { for &row in rows { visit(row); } } None => { for row in 0..self.codes.len() { visit(row); } } }
                reliability_from_noise(&supported, ss_within, Some(dof))
            }
            StatTarget::Regression(_) => unreachable!(),
        }
    }

    fn axes(&self, components: usize) -> Vec<Vec<f64>> {
        let (k, mut rows, mut diag) = (self.k, Vec::new(), vec![0f64; self.k]);
        for (level, &n) in self.totals.iter().enumerate() {
            if n == 0 { continue; }
            let (row, inv, scale) = (&self.cells[level * k..(level + 1) * k], 1.0 / n as f64, (n as f64).sqrt());
            for (c, slot) in diag.iter_mut().enumerate() {
                let val = scale * self.profile(row, inv, c);
                rows.push(val);
                *slot += val * val;
            }
        }
        let trace: f64 = diag.iter().sum();
        if trace == 0.0 { return Vec::new(); }
        let (floor, mut remaining, mut axes, mut next) = (1e-12 * trace, trace, Vec::new(), vec![0f64; k]);
        for comp in 0..components {
            if remaining <= floor { break; }
            let mut try_start = |mut axis: Vec<f64>| -> Option<Vec<f64>> {
                if !orthonormalize(&mut axis, &axes, 1e-12) { return None; }
                for _ in 0..64 {
                    next.fill(0.0);
                    for row in rows.chunks_exact(k) {
                        let s: f64 = row.iter().zip(&axis).map(|(a, b)| a * b).sum();
                        for (slot, &a) in next.iter_mut().zip(row) { *slot += s * a; }
                    }
                    let raw = next.iter().map(|v| v * v).sum::<f64>().sqrt();
                    if !orthonormalize(&mut next, &axes, (1e-12 * raw).max(floor)) { return None; }
                    let sign = if axis.iter().zip(&next).map(|(a, b)| a * b).sum::<f64>() < 0.0 { -1.0 } else { 1.0 };
                    let diff_sq: f64 = axis.iter().zip(&next).map(|(a, b)| (b - sign * a).powi(2)).sum();
                    std::mem::swap(&mut axis, &mut next);
                    if diff_sq <= 1e-24 { break; }
                }
                // Orient by the highest-index nonzero coordinate, not the largest: magnitude ties resolve by
                // rounding noise, and the k=2 axis must come out increasing in the positive rate.
                let orient = axis.iter().rposition(|&v| v.abs() > 1e-6).or_else(|| axis.iter().rposition(|&v| v.abs() > 1e-12)).unwrap_or(0);
                if axis[orient] < 0.0 { for v in &mut axis { *v = -*v; } }
                Some(axis)
            };
            let mut rng = StdRng::seed_from_u64(0x51a7_a4e5 ^ (comp as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            let dense: Vec<f64> = diag.iter().map(|&d| d.sqrt() * rng.random_range(0.5..1.0) * if rng.random::<bool>() { 1.0 } else { -1.0 }).collect();
            let found = try_start(dense).or_else(|| {
                (0..k).filter(|&s| diag[s] > 0.0).find_map(|s| {
                    let mut v = vec![0.0; k];
                    v[s] = 1.0;
                    try_start(v)
                })
            });
            let Some(axis) = found else { break; };
            if comp + 1 < components {
                let energy: f64 = rows.chunks_exact(k).map(|row| row.iter().zip(&axis).map(|(a, b)| a * b).sum::<f64>().powi(2)).sum();
                remaining = (remaining - energy).max(0.0);
            }
            axes.extend_from_slice(&axis);
        }
        axes.chunks_exact(k).map(<[f64]>::to_vec).collect()
    }
}

/// Two-pass modified Gram-Schmidt against `basis` (flat row-major vectors of length `vec.len()`), normalizing in place.
pub(crate) fn orthonormalize(vec: &mut [f64], basis: &[f64], min_norm: f64) -> bool {
    let dim = vec.len();
    for _ in 0..2 {
        for axis in basis.chunks_exact(dim) {
            let overlap: f64 = vec.iter().zip(axis).map(|(v, a)| v * a).sum();
            for (v, &a) in vec.iter_mut().zip(axis) { *v -= overlap * a; }
        }
    }
    let norm = vec.iter().map(|v| v * v).sum::<f64>().sqrt();
    if norm <= min_norm { return false; }
    for v in vec { *v /= norm; }
    true
}

fn regression_stats(codes: &FitCodes, counts: &[u32], y: &[f32], floor: u32, gate: &StatGate) -> Vec<(Vec<f32>, f32)> {
    let levels = counts.len();
    if let StatGate::Eras { early, later, floor: gate_floor, minimum } = gate && !stat_agrees(codes, y, levels, *gate_floor, early, later, *minimum) {
        return Vec::new();
    }
    let (mut sums, mut sumsqs) = (vec![0f64; levels], if matches!(gate, StatGate::Reliability { .. }) { vec![0f64; levels] } else { Vec::new() });
    for (row, &val) in y.iter().enumerate() {
        let (value, code) = (val as f64, codes.at(row) as usize);
        sums[code] += value;
        if !sumsqs.is_empty() { sumsqs[code] += value * value; }
    }
    if let StatGate::Reliability { minimum, .. } = gate && signal_reliability(counts, &sums, &sumsqs, floor) < *minimum { return Vec::new(); }
    let prior = y.iter().sum::<f32>() / y.len().max(1) as f32;
    let means = counts.iter().zip(&sums).map(|(&count, &sum)| if count >= floor { (sum / count as f64) as f32 } else { prior }).collect();
    vec![(means, prior)]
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

fn class_stats(codes: &FitCodes, counts: &[u32], target: StatTarget<'_>, floor: u32, gate: &StatGate, stat_components: usize) -> Vec<(Vec<f32>, f32)> {
    let max_components = match target {
        StatTarget::Classes { k, .. } => k.saturating_sub(1),
        StatTarget::MultiLabel { m, weights, .. } => weights.map_or(m, |w| w.iter().filter(|&&v| v > 0.0).count()), StatTarget::Regression(_) => unreachable!()
    };
    let components = stat_components.min(max_components);
    if components == 0 || matches!(gate, StatGate::Eras { early, later, .. } if early.is_empty() || later.is_empty()) { return Vec::new(); }
    let profiles = ClassProfiles::fit(codes, target, counts.len(), 0..codes.len());
    let axes = profiles.axes(components);
    if axes.is_empty() { return Vec::new(); }
    let kept: Vec<_> = match gate {
        StatGate::Off => axes,
        StatGate::Reliability { sample, minimum } => axes.into_iter().filter(|axis| profiles.reliability(floor, axis, sample.as_deref()) >= *minimum).collect(),
        StatGate::Eras { early, later, floor: gate_floor, minimum } => {
            let early_p = ClassProfiles::fit(codes, target, counts.len(), early.iter().copied());
            let late_p = ClassProfiles::fit(codes, target, counts.len(), later.iter().copied());
            axes.into_iter().filter(|axis| {
                era_agreement(
                    counts.len(), *minimum, 0.0, |l| (early_p.totals[l] >= *gate_floor).then(|| early_p.dot(l, axis) as f32),
                    |l| (late_p.totals[l] > 0).then(|| (late_p.totals[l], late_p.dot(l, axis) as f32)))
            }).collect()
        }
    };
    kept.into_iter().map(|axis| (profiles.project(floor, &axis), 0.0)).collect()
}

fn derived_features(fitted: &mut FittedColumn, target: Option<&StatTarget<'_>>, gate: &StatGate, options: &EncoderOptions) {
    let Some(FittedEncoding { codes, .. }) = fitted.encodings.first() else { return };
    if fitted.counts.len() < MIN_STAT_CARDINALITY { return; }
    let floor = options.min_rows_per_level as u32;
    if fitted.counts.iter().filter(|&&count| count >= floor).count() < MIN_STAT_CARDINALITY { return; }
    let stats = match target {
        Some(StatTarget::Regression(y)) => regression_stats(codes, &fitted.counts, y, floor, gate),
        Some(&target @ (StatTarget::Classes { .. } | StatTarget::MultiLabel { .. })) => {
            class_stats(codes, &fitted.counts, target, floor, gate, options.stat_components)
        }
        None => Vec::new(),
    };
    let mut encodings = Vec::new();
    let mut push_derived = |kind, values: &[f32]| {
        let (table, distinct) = fit_float_ranks(values);
        if distinct.len() <= 1 { return false; }
        encodings.push(FittedEncoding { kind, bounds: rank_bounds(&distinct), codes: codes.projected(table) });
        true
    };
    let (mut kept_values, mut kept_priors) = (Vec::new(), Vec::new());
    for (component_values, prior) in stats {
        if push_derived(Encoding::Statistic(kept_values.len() as u8), &component_values) {
            kept_values.push(component_values);
            kept_priors.push(prior);
        }
    }
    let has_counter = options.frequency && push_derived(Encoding::Counter, &fitted.counts.iter().map(|&c| c as f32).collect::<Vec<_>>());
    if !encodings.is_empty() {
        fitted.encodings.extend(encodings);
        let counts = if has_counter { std::mem::take(&mut fitted.counts) } else { Vec::new() };
        fitted.column.stats = Some(LevelStats { counts, values: kept_values, priors: kept_priors });
    }
}

fn fit_date_part(base: DateBase, part: u8, name: String, source: InputColumn) -> FittedColumn {
    let values: Vec<f32> = base.distinct.iter().map(|&value| date_value(value, part)).collect();
    let (mut table, unique) = fit_float_ranks(&values);
    let mut counts = vec![0u32; unique.len() + 1];
    for &code in base.codes.iter() {
        let rank = table.get(code as usize).copied().unwrap_or(unique.len() as u32);
        counts[rank as usize] += 1;
    }
    if counts[unique.len()] > 0 { table.push(unique.len() as u32); }
    else { counts.pop(); }
    finish_column(name, source, Values::Numeric(unique), FitCodes::Projected { base: base.codes, table }, counts, true)
}

fn fit_numeric(values: impl Iterator<Item = Option<f32>> + Clone, name: String, source: InputColumn) -> Result<FittedColumn, ForestError> {
    let (mut observed, mut all_int) = (Vec::new(), true);
    for v in values.clone().flatten() {
        if !v.is_finite() { return Err(ForestError::new(format!("column {name:?} contains a non-finite numeric value"))); }
        all_int &= v.fract() == 0.0;
        observed.push(v);
    }
    if observed.is_empty() { return Ok(empty_fitted_column(name, source)); }
    let unique = distinct_floats(observed);
    let (codes, counts) = level_codes(values, unique.len(), |v| unique.binary_search_by(|c| c.total_cmp(&v)).unwrap());
    Ok(finish_column(name, source, Values::Numeric(unique), codes, counts, all_int))
}

fn fit_text(
    distinct: HashSet<&str>, name: String, source: InputColumn, natural: bool, encode: impl FnOnce(&HashMap<&str, usize>) -> (FitCodes, Vec<u32>)
) -> FittedColumn {
    if distinct.is_empty() { return empty_fitted_column(name, source); }
    let mut unique: Vec<String> = distinct.into_iter().map(str::to_owned).collect();
    unique.sort_unstable_by(|left, right| level_cmp(natural, left, right));
    let levels: HashMap<&str, usize> = unique.iter().enumerate().map(|(i, l)| (l.as_str(), i)).collect();
    let (codes, counts) = encode(&levels);
    finish_column(name, source, Values::Text(unique), codes, counts, false)
}

fn fit_column(col: &ArrowCol<'_>, name: String, source: InputColumn, natural: bool) -> Result<FittedColumn, ForestError> {
    match col {
        ArrowCol::F32(a, mk) => fit_numeric(f32_iter(a, *mk), name, source),
        ArrowCol::Str(s) => {
            if let Some(parsed) = try_parse_numeric(s, &name)? { return fit_numeric(parsed.iter().copied(), name, source); }
            let distinct = s.iter().flatten().collect();
            Ok(fit_text(distinct, name, source, natural, |levels| level_codes(s.iter(), levels.len(), |l| levels[l])))
        }
        ArrowCol::Dict { keys, values } => {
            let mut seen = vec![false; values.len()];
            for r in 0..keys.len() { if !keys.is_null(r) && let Ok(k) = usize::try_from(keys.value(r)) && k < seen.len() { seen[k] = true; } }
            let distinct = values.iter().zip(&seen).filter_map(|(v, &used)| used.then_some(v).flatten()).collect();
            Ok(fit_text(distinct, name, source, natural, |levels| {
                let map: Vec<_> = values.iter().map(|v| v.and_then(|s| levels.get(s).copied())).collect();
                level_codes((0..keys.len()).map(|r| dict_at(keys, &map, r).copied()), levels.len(), |i| i)
            }))
        }
    }
}

fn validate_target(target: &StatTarget<'_>, rows: usize) -> Result<(), ForestError> {
    match target {
        StatTarget::Regression(y) if y.len() != rows => Err(ForestError::new("target length must match the training rows")),
        StatTarget::Regression(y) if y.iter().any(|v| !v.is_finite()) => Err(ForestError::new("targets must all be finite")),
        StatTarget::Classes { codes, .. } if codes.len() != rows => Err(ForestError::new("target length must match the training rows")),
        StatTarget::Classes { codes, k } if *k == 0 || codes.iter().any(|&c| c as usize >= *k) => {
            Err(ForestError::new("targets contain a class outside 0..n_classes"))
        }
        StatTarget::MultiLabel { labels, m, .. } if *m == 0 || rows.checked_mul(*m) != Some(labels.len()) => {
            Err(ForestError::new("target length must match the training rows"))
        }
        StatTarget::MultiLabel { labels, .. } if labels.iter().any(|&v| v > 1) => Err(ForestError::new("multi-label targets must be 0 or 1")),
        StatTarget::MultiLabel { m, weights: Some(weights), .. } => crate::classification::validate_label_weights(weights, *m),
        _ => Ok(()),
    }
}

/// Turn columns into one flat row-major matrix.
fn assemble<T: Copy + Default + Send + Sync>(features: &[impl AsRef<[T]> + Sync], rows: usize) -> Vec<T> {
    let mut data = vec![T::default(); rows * features.len()];
    data.par_chunks_mut(features.len().max(1)).enumerate().for_each(|(row, output)| {
        for (value, feature) in output.iter_mut().zip(features) { *value = feature.as_ref()[row]; }
    });
    data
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
    pub fn fit_arrow(batch: &RecordBatch, target: Option<StatTarget<'_>>, options: &FitOptions<'_>) -> Result<(Self, EncodedData), ForestError> {
        options.validate()?;
        let names: Vec<_> = batch.schema().fields().iter().map(|field| field.name().clone()).collect();
        let rows = batch.num_rows();
        if rows == 0 || names.is_empty() { return Err(ForestError::new("X must contain at least one row")); }
        if rows > u32::MAX as usize { return Err(ForestError::new("training data cannot exceed 2^32-1 rows")); }
        if names.iter().collect::<HashSet<_>>().len() != names.len() { return Err(ForestError::new("feature names must be unique")); }
        let markers: Vec<SavedValue> = match options.markers {
            Some(markers) if markers.len() != names.len() => return Err(ForestError::new("missing_values must have one value per column")),
            Some(markers) => markers.to_vec(), None => vec![SavedValue::Text(String::new()); names.len()]
        };
        if options.order_column.is_some_and(|index| index >= names.len()) { return Err(ForestError::new("order column is out of range")); }
        let auto_dates = options.date_columns.is_none();
        let date_columns = match options.date_columns { Some(dates) => dates.to_vec(), None => detect_dates(batch, &markers, options.seed)? };
        let mut seen_dates = HashSet::with_capacity(date_columns.len());
        for (index, format) in &date_columns {
            let name = names.get(*index).ok_or_else(|| ForestError::new("date column is out of range"))?;
            if !seen_dates.insert(*index) { return Err(ForestError::new(format!("date column {name:?} is already configured"))); }
            if format.is_empty() { return Err(ForestError::new(format!("date column {name:?} must have a non-empty format"))); }
        }
        if let Some(target) = &target { validate_target(target, rows)?; }
        let date_indices: Vec<_> = date_columns.iter().map(|(index, _)| *index).collect();
        let columns: Vec<ArrowCol<'_>> = batch.columns().par_iter().zip(&markers).enumerate()
            .map(|(index, (array, marker))| arrow_col(array, marker, date_indices.contains(&index))).collect::<Result<_, _>>()?;
        let reserved: Vec<_> = date_indices.iter().copied().chain(options.order_column).collect();
        let bundles = detect_bundles(&columns, &reserved, options.seed);
        let layout = logical_layout(&names, &date_columns, bundles);
        // A date's last part is its elapsed seconds.
        let order = options.order_column.map(|index| layout.iter().rposition(|(source, _)| source.indices(&date_columns) == [index]).unwrap());
        let dates: Vec<DateBase> = date_columns.iter().map(|(index, format)| {
            let (codes, distinct) = date_base_codes(&parse_dates(&columns[*index], format));
            DateBase { codes: codes.into(), distinct: distinct.into() }
        }).collect();
        let natural_sort = options.stats.natural_sort;
        let mut fitted: Vec<FittedColumn> = layout.into_par_iter().map(|(source, name)| match &source {
            InputColumn::Direct(index) => fit_column(&columns[*index], name, source, natural_sort),
            InputColumn::Bundle(indices) => {
                let members: Vec<_> = indices.iter().map(|&i| &columns[i]).collect();
                let codes = collapse_bundle(&members, &name)?;
                let labels: Vec<_> = std::iter::once("(none)".to_owned()).chain(indices.iter().map(|&i| names[i].clone())).collect();
                let (codes, counts) = level_codes(codes.into_iter(), labels.len(), |code| code as usize);
                Ok(finish_column(name, source, Values::Categorical(labels), codes, counts, false))
            }
            InputColumn::DatePart { date, part } => Ok(fit_date_part(dates[*date].clone(), *part, name, source)),
        }).collect::<Result<_, _>>()?;
        let stat_target = target.as_ref().filter(|_| options.stats.target_statistics);
        let order_codes = order.filter(|_| stat_target.is_some()).map(|position| fitted[position].order()).transpose()?;
        if stat_target.is_some() || options.stats.frequency {
            let gate = StatGate::new(stat_target, order_codes, options.agreement_sample_rows.unwrap_or(rows), rows, options.seed, &options.stats);
            fitted.par_iter_mut().for_each(|fitted| derived_features(fitted, stat_target, &gate, &options.stats));
        }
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
        let encoded = EncodedData::new(assemble(&physical, rows), rows, physical.len(), projections);
        let encoder = Self { columns: fitted.into_iter().map(|mut fitted| {
            fitted.column.encodings = fitted.encodings.into_iter().map(|encoding| encoding.kind).collect();
            if fitted.column.stats.is_none() && let Values::Numeric(values) = &mut fitted.column.values { *values = Vec::new(); }
            fitted.column
        }).collect(), input_names: names, markers, date_columns, allow_new_missing: options.allow_new_missing, natural_sort, auto_dates };
        Ok((encoder, encoded))
    }

    pub(crate) fn validate_batch(&self, batch: &RecordBatch) -> Result<(), ForestError> {
        let schema = batch.schema();
        if schema.fields().len() != self.input_names.len() || schema.fields().iter().zip(&self.input_names).any(|(field, name)| field.name() != name) {
            return Err(ForestError::new("prediction columns must match training columns"));
        }
        if batch.num_rows() == 0 { return Err(ForestError::new("X must contain at least one row")); }
        Ok(())
    }

    pub fn transform_arrow(&self, batch: &RecordBatch) -> Result<Array2<f32>, ForestError> {
        self.validate_batch(batch)?;
        let (rows, encoded_cols) = (batch.num_rows(), self.n_features());
        if encoded_cols == 0 { return Ok(Array2::zeros((rows, 0))); }
        let (mut used_dates, mut tasks, mut offset, mut heavy) = (vec![false; self.date_columns.len()], Vec::with_capacity(self.columns.len()), 0, 0usize);
        for (i, column) in self.columns.iter().enumerate() {
            if column.encodings.is_empty() { continue; }
            match &column.source {
                InputColumn::DatePart { date, .. } => used_dates[*date] = true,
                InputColumn::Direct(idx)
                    if matches!(
                        (&column.values, batch.column(*idx).data_type()),
                        (Values::Numeric(_), DataType::Float32) | (Values::Text(_), DataType::Utf8 | DataType::LargeUtf8 | DataType::Utf8View)
                    ) => {}
                _ => heavy += 1,
            }
            tasks.push((offset, i));
            offset += column.encodings.len();
        }
        let parallel = rows * encoded_cols >= 4_096;
        let dates = self.parse_date_columns(batch, &used_dates)?;
        let prep = |&(offset, i): &(usize, usize)| -> Result<ActiveColumn<'_>, ForestError> {
            let column = &self.columns[i];
            let allow_missing = column.had_missing || self.allow_new_missing || matches!(column.source, InputColumn::DatePart { .. });
            let src = match &column.source {
                InputColumn::Direct(idx) => prepare_direct(batch.column(*idx), &self.markers[*idx], column, self.natural_sort)?,
                InputColumn::Bundle(indices) => Prepared::Bundle(self.collapse_bundle_arrow(batch, indices, &column.name)?),
                InputColumn::DatePart { date, part } => Prepared::DatePart(&dates[*date], *part),
            };
            Ok(ActiveColumn { offset, column, allow_missing, natural: self.natural_sort, src })
        };
        let active: Vec<_> =
            if parallel && heavy > 1 { tasks.par_iter().map(prep).collect::<Result<_, _>>()? } else { tasks.iter().map(prep).collect::<Result<_, _>>()? };
        let mut data = vec![0.0_f32; rows * encoded_cols];
        let block_rows = (16_384 / encoded_cols.max(1)).clamp(64, 1_024);
        let fill = |start: usize, tile: &mut [f32]| -> Result<(), ForestError> {
            let end = start + tile.len() / encoded_cols;
            for column in &active { column.write(tile, encoded_cols, start, end)?; }
            Ok(())
        };
        if !parallel { fill(0, &mut data)?; } else {
            data.par_chunks_mut(block_rows * encoded_cols).enumerate().try_for_each(|(chunk, tile)| fill(chunk * block_rows, tile))?;
        }
        Ok(Array2::from_shape_vec((rows, encoded_cols), data).unwrap())
    }

    pub(crate) fn validate_loaded(&self) -> Result<(), ForestError> {
        if self.input_names.is_empty() || self.markers.len() != self.input_names.len() {
            return Err(ForestError::new("saved preprocessing schema dimensions are invalid"));
        }
        let mut seen_dates = HashSet::with_capacity(self.date_columns.len());
        for (index, format) in &self.date_columns {
            if *index >= self.input_names.len() || format.is_empty() || !seen_dates.insert(*index) {
                return Err(ForestError::new("saved date column configuration is invalid"));
            }
        }
        for column in &self.columns {
            match &column.source {
                InputColumn::Direct(index) if *index >= self.input_names.len() => { return Err(ForestError::new("saved input column index is out of range")); }
                InputColumn::DatePart { date, part } if *date >= self.date_columns.len() || *part as usize >= DATE_PARTS.len() => {
                    return Err(ForestError::new("saved date part index is out of range"));
                }
                InputColumn::DatePart { .. } if !matches!(column.values, Values::Numeric(_)) => {
                    return Err(ForestError::new("saved date part column must be numeric"));
                }
                InputColumn::Bundle(indices)
                    if indices.len() < 2 || indices.iter().any(|&index| index >= self.input_names.len()) || !matches!(column.values, Values::Categorical(_))
                        || column.cardinality != indices.len() + 1 =>
                { return Err(ForestError::new("saved automatic bundle is invalid")); }
                _ => {}
            }
            let values_ok = match &column.values {
                Values::Numeric(unique) => {
                    if column.stats.is_some() { unique.len() == column.cardinality } else { unique.is_empty() || unique.len() == column.cardinality }
                }
                Values::Text(unique) | Values::Categorical(unique) => unique.len() == column.cardinality,
            };
            if !values_ok { return Err(ForestError::new("saved column values do not match cardinality")); }
            let statistic_components = column.encodings.iter().filter_map(|encoding| match encoding {
                Encoding::Statistic(component) => Some(*component as usize + 1), _ => None
            }).max().unwrap_or(0);
            let has_counter = column.encodings.iter().any(|encoding| matches!(encoding, Encoding::Counter));
            let expected_levels =
                column.cardinality().checked_add(usize::from(column.had_missing)).ok_or_else(|| ForestError::new("saved level table is invalid"))?;
            match &column.stats {
                None if statistic_components > 0 || has_counter => return Err(ForestError::new("saved statistic encoding has no level table")), Some(stats)
                    if stats.counts.len() != if has_counter { expected_levels } else { 0 } || stats.values.len() != stats.priors.len()
                        || stats.values.iter().any(|values| values.len() != expected_levels) || stats.values.len() < statistic_components =>
                { return Err(ForestError::new("saved level table is invalid")); } _ => {}
            }
        }
        Ok(())
    }

    pub fn columns(&self) -> &[Column] { &self.columns }

    /// Each fitted logical column and the original input positions it draws from.
    pub fn columns_with_inputs(&self) -> impl Iterator<Item = (&Column, &[usize])> {
        self.columns.iter().map(|column| (column, column.source.indices(&self.date_columns)))
    }

    pub fn input_names(&self) -> &[String] { &self.input_names }

    pub fn markers(&self) -> &[SavedValue] { &self.markers }

    pub fn auto_dates(&self) -> bool { self.auto_dates }

    /// The position and format of each date column.
    pub fn date_columns(&self) -> &[(usize, String)] { &self.date_columns }

    pub fn bundle_layout(&self) -> Vec<(String, Vec<usize>, Vec<String>)> {
        self.columns.iter().filter_map(|column| match (&column.source, &column.values) {
            (InputColumn::Bundle(indices), Values::Categorical(labels)) => Some((column.name.clone(), indices.clone(), labels[1..].to_vec())), _ => None
        }).collect()
    }

    fn parse_date_columns(&self, batch: &RecordBatch, used: &[bool]) -> Result<Vec<Vec<Option<NaiveDateTime>>>, ForestError> {
        if self.date_columns.is_empty() { return Ok(Vec::new()); }
        self.date_columns.par_iter().enumerate().map(|(date, (index, format))| {
            if !used[date] { return Ok(Vec::new()); }
            let raw = arrow_col(batch.column(*index), &self.markers[*index], true)?;
            Ok(parse_dates(&raw, format))
        }).collect()
    }

    fn collapse_bundle_arrow(&self, batch: &RecordBatch, indices: &[usize], name: &str) -> Result<Vec<Option<u32>>, ForestError> {
        let members: Vec<_> = indices.par_iter().map(|&i| arrow_col(batch.column(i), &self.markers[i], false)).collect::<Result<_, _>>()?;
        let refs: Vec<_> = members.iter().collect();
        collapse_bundle(&refs, name)
    }

    /// Display values for the selected logical columns (or all when `columns` is `None`), with missing values as `SavedValue::Null`.
    pub fn display_arrow(&self, batch: &RecordBatch, columns: Option<&[usize]>) -> Result<Vec<Vec<SavedValue>>, ForestError> {
        self.validate_batch(batch)?;
        let rows = batch.num_rows();
        let indices: Vec<usize> = match columns {
            Some(cols) => {
                if cols.iter().any(|&c| c >= self.columns.len()) { return Err(ForestError::new("display column index is out of range")); }
                cols.to_vec()
            }
            None => (0..self.columns.len()).collect(),
        };
        let mut used_dates = vec![false; self.date_columns.len()];
        for &i in &indices { if let InputColumn::DatePart { date, .. } = self.columns[i].source { used_dates[date] = true; } }
        let parsed = self.parse_date_columns(batch, &used_dates)?;
        indices.par_iter().map(|&i| {
            let column = &self.columns[i];
            match &column.source {
                InputColumn::Bundle(indices) => {
                    let Values::Categorical(labels) = &column.values else { unreachable!() };
                    let codes = self.collapse_bundle_arrow(batch, indices, &column.name)?;
                    Ok(codes.into_iter().map(|c| c.map_or(SavedValue::Null, |c| SavedValue::Text(labels[c as usize].clone()))).collect())
                }
                InputColumn::DatePart { date, part } => {
                    Ok(parsed[*date].iter().map(|v| v.map_or(SavedValue::Null, |d| saved_float(date_value(d, *part), column.all_int))).collect())
                }
                InputColumn::Direct(idx) => {
                    let col = arrow_col(batch.column(*idx), &self.markers[*idx], !column.is_numeric())?;
                    if column.is_numeric() {
                        let nums = col.to_numeric(&column.name, || ForestError::new(format!("column {:?} was numeric during training", column.name)))?;
                        return Ok(nums.into_iter().map(|v| v.map_or(SavedValue::Null, |v| saved_float(v, column.all_int))).collect());
                    }
                    Ok(match col {
                        ArrowCol::Str(s) => s.iter().map(|v| v.map_or(SavedValue::Null, |v| SavedValue::Text(v.to_owned()))).collect(),
                        ArrowCol::Dict { keys, values } => {
                            let vals: Vec<_> = values.iter().map(|v| v.map(|s| SavedValue::Text(s.to_owned()))).collect();
                            (0..rows).map(|r| dict_at(&keys, &vals, r).cloned().unwrap_or(SavedValue::Null)).collect()
                        }
                        ArrowCol::F32(_, _) => unreachable!(),
                    })
                }
            }
        }).collect()
    }

    /// The number of encoded features.
    pub fn n_features(&self) -> usize { self.columns.iter().map(|column| column.encodings.len()).sum() }
}

fn saved_float(value: f32, all_int: bool) -> SavedValue {
    if all_int && value.fract() == 0.0 && value >= i64::MIN as f32 && value < -(i64::MIN as f32) { SavedValue::Int(value as i128) }
    else { SavedValue::Float(value as f64) }
}

enum Prepared<'a> {
    F32(Float32Array, Option<f64>), Str(StrCol<'a>), Dict { keys: Int32Array, lookup: Vec<Option<(f32, Option<usize>)>> }, Bundle(Vec<Option<u32>>),
    DatePart(&'a [Option<NaiveDateTime>], u8)
}

fn prepare_direct<'a>(array: &'a ArrayRef, marker: &'a SavedValue, column: &Column, natural: bool) -> Result<Prepared<'a>, ForestError> {
    let col = arrow_col(array, marker, matches!(column.values, Values::Text(_)))?;
    match &column.values {
        Values::Numeric(_) => match col {
            ArrowCol::F32(a, mk) => Ok(Prepared::F32(a, mk)),
            ArrowCol::Str(_) | ArrowCol::Dict { .. } => {
                let raw = col.to_numeric(&column.name, || ForestError::new(format!("column {:?} was numeric during training", column.name)))?;
                Ok(Prepared::F32(Float32Array::from(raw), None))
            }
        },
        Values::Text(unique) => match col {
            ArrowCol::Str(s) => Ok(Prepared::Str(s)),
            ArrowCol::Dict { keys, values } => Ok(Prepared::Dict { keys, lookup: values.iter().map(|v| v.map(|s| text_pair(unique, s, natural))).collect() }),
            ArrowCol::F32(_, _) => unreachable!(),
        },
        Values::Categorical(_) => Err(ForestError::new(format!("column {:?} expected bundled input", column.name))),
    }
}

#[inline]
fn text_pair(unique: &[String], value: &str, natural: bool) -> (f32, Option<usize>) {
    match level_code(unique, value, natural) { Ok(i) => (i as f32, Some(i)), Err(i) => (i as f32 - 0.5, None) }
}

#[inline]
fn num_pair(name: &str, unique: Option<&[f32]>, opt: Option<f32>) -> Result<Option<(f32, Option<usize>)>, ForestError> {
    let Some(v) = opt else { return Ok(None); };
    if !v.is_finite() { return Err(ForestError::new(format!("column {name:?} contains a non-finite numeric value"))); }
    Ok(Some((v, unique.and_then(|u| u.binary_search_by(|c| c.total_cmp(&v)).ok()))))
}

fn numeric_unique(column: &Column) -> Option<&[f32]> {
    column.stats.as_ref().map(|_| match &column.values { Values::Numeric(u) => u.as_slice(), _ => unreachable!() })
}

struct ActiveColumn<'a> { offset: usize, column: &'a Column, allow_missing: bool, natural: bool, src: Prepared<'a> }

impl ActiveColumn<'_> {
    #[inline]
    fn write_rows(
        &self, tile: &mut [f32], stride: usize, start: usize, end: usize, mut at: impl FnMut(usize) -> Result<Option<(f32, Option<usize>)>, ForestError>
    ) -> Result<(), ForestError> {
        let (missing_code, stats) = (self.column.had_missing.then_some(self.column.cardinality()), self.column.stats.as_ref());
        for (i, row) in (start..end).enumerate() {
            let (value, code) = match at(row)? {
                Some(pair) => pair, None if self.allow_missing => (f32::NAN, missing_code),
                None => return Err(ForestError::new(format!("column {:?} has a missing value at row {row}, but had none during training", self.column.name)))
            };
            for (slot, encoding) in tile[i * stride + self.offset..].iter_mut().zip(&self.column.encodings) {
                *slot = match encoding {
                    Encoding::Ordered => value, Encoding::Statistic(c) => stats.unwrap().statistic(code, *c as usize),
                    Encoding::Counter => stats.unwrap().count(code)
                };
            }
        }
        Ok(())
    }

    fn write(&self, tile: &mut [f32], stride: usize, start: usize, end: usize) -> Result<(), ForestError> {
        match &self.src {
            Prepared::F32(arr, marker) => {
                if marker.is_none() && arr.null_count() == 0 && matches!(self.column.encodings.as_slice(), [Encoding::Ordered]) {
                    for (i, &v) in arr.values()[start..end].iter().enumerate() {
                        if !v.is_finite() { return Err(ForestError::new(format!("column {:?} contains a non-finite numeric value", self.column.name))); }
                        tile[i * stride + self.offset] = v;
                    }
                    return Ok(());
                }
                let unique = numeric_unique(self.column);
                self.write_rows(tile, stride, start, end, |row| num_pair(&self.column.name, unique, f32_at(arr, *marker, row)))
            }
            Prepared::Str(arr) => {
                let Values::Text(unique) = &self.column.values else { unreachable!() };
                self.write_rows(tile, stride, start, end, |row| Ok(arr.get(row).map(|s| text_pair(unique, s, self.natural))))
            }
            Prepared::Dict { keys, lookup } => self.write_rows(tile, stride, start, end, |row| Ok(dict_at(keys, lookup, row).copied())),
            Prepared::Bundle(codes) => self.write_rows(tile, stride, start, end, |row| Ok(codes[row].map(|c| (c as f32, Some(c as usize))))),
            Prepared::DatePart(values, part) => {
                let unique = numeric_unique(self.column);
                self.write_rows(tile, stride, start, end, |row| num_pair(&self.column.name, unique, values[row].map(|d| date_value(d, *part))))
            }
        }
    }
}
