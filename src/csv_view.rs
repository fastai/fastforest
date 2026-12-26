use std::fmt::Write;
use std::path::Path;
use std::str::FromStr;

use csv::StringRecord;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use crate::ForestError;
use crate::file::{csv_reader, file_error};

#[derive(Clone, Copy, Debug)]
pub enum CsvSample { Rows(usize), Fraction(f64) }

impl FromStr for CsvSample {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        if let Some(percent) = value.strip_suffix('%') {
            let percent = percent.parse::<f64>().map_err(|_| "sample must be a row count or percentage")?;
            if !percent.is_finite() || percent <= 0.0 || percent > 100.0 { return Err("sample percentage must be in (0, 100]".to_owned()); }
            Ok(Self::Fraction(percent / 100.0))
        } else {
            let rows = value.parse::<usize>().map_err(|_| "sample must be a row count or percentage")?;
            if rows == 0 { return Err("sample row count must be positive".to_owned()); }
            Ok(Self::Rows(rows))
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct CsvViewOptions {
    pub columns: Vec<String>, pub rows: Option<usize>, pub start: usize, pub end: Option<usize>, pub sample: Option<CsvSample>, pub seed: u64
}

#[derive(Clone, Copy)]
pub(crate) enum Kind { Integer, Float, Text }

impl Kind {
    pub(crate) fn include(&mut self, value: &str) {
        if value.is_empty() || matches!(self, Kind::Text) || value.parse::<i64>().is_ok() { return; }
        *self = if value.parse::<f64>().is_ok_and(f64::is_finite) { Kind::Float } else { Kind::Text };
    }
}

fn significant(value: f64, digits: usize) -> String {
    if value == 0.0 { return "0".to_owned(); }
    let exponent = value.abs().log10().floor() as isize;
    if exponent >= digits as isize || exponent < -3 { return format!("{value:.precision$e}", precision = digits.saturating_sub(1)); }
    let decimals = (digits as isize - 1 - exponent).max(0) as usize;
    let mut result = format!("{value:.decimals$}");
    if result.contains('.') { result.truncate(result.trim_end_matches('0').trim_end_matches('.').len()); }
    result
}

fn formatted(value: &str, kind: Kind, digits: usize) -> String {
    match kind {
        Kind::Integer => value.parse::<i64>().map_or_else(|_| value.to_owned(), |value| value.to_string()),
        Kind::Float => value.parse::<f64>().map_or_else(|_| value.to_owned(), |value| significant(value, digits)), Kind::Text => value.to_owned()
    }
}

/// Where a uniform sample of `limit` rows puts the row at `index`, or None to skip it.
pub(crate) fn sample_slot(index: usize, limit: usize, rng: &mut StdRng) -> Option<usize> {
    let slot = if index < limit { index } else { rng.random_range(0..=index) };
    (slot < limit).then_some(slot)
}

/// Show the chosen rows as CSV, then the columns that never vary.
pub fn view_csv(input: impl AsRef<Path>, options: &CsvViewOptions) -> Result<String, ForestError> {
    let range = options.start..options.end.unwrap_or(usize::MAX).min(options.start.saturating_add(options.rows.unwrap_or(usize::MAX)));
    if range.is_empty() { return Err(ForestError::new("rows must be positive and end must be greater than start")); }
    if options.sample.is_some() && (options.rows.is_some() || options.start > 0 || options.end.is_some()) {
        return Err(ForestError::new("sample cannot be used with rows, start or end"));
    }
    let mut reader = csv_reader(input.as_ref())?;
    let headers = reader.headers().map_err(|error| file_error("could not read CSV headers", error))?.clone();
    let selected: Vec<_> = if options.columns.is_empty() { (0..headers.len()).collect() } else {
        options.columns.iter().map(|name| headers.iter().position(|header| header == name).ok_or_else(|| ForestError::new(format!("unknown column {name:?}"))))
            .collect::<Result<_, _>>()?
    };
    let mut rng = StdRng::seed_from_u64(options.seed);
    let mut rows = Vec::new();
    let mut total = 0;
    let mut record = StringRecord::new();
    while reader.read_record(&mut record).map_err(|error| file_error("could not read CSV", error))? {
        let slot = match options.sample {
            Some(CsvSample::Rows(limit)) => sample_slot(total, limit, &mut rng),
            Some(CsvSample::Fraction(fraction)) => (rng.random::<f64>() < fraction).then_some(rows.len()), None => range.contains(&total).then_some(rows.len())
        };
        if let Some(slot) = slot { if slot == rows.len() { rows.push((total, record.clone())); } else { rows[slot] = (total, record.clone()); } }
        total += 1;
    }
    if total == 0 { return Err(ForestError::new("CSV contains no data rows")); }
    rows.sort_unstable_by_key(|(index, _)| *index);
    let mut specs: Vec<_> = selected.into_iter().map(|column| {
        let lower = headers[column].to_lowercase();
        let digits = if ["second", "time", "fit", "predict", "proba"].iter().any(|part| lower.contains(part)) { 3 } else { 4 };
        (column, Kind::Integer, digits)
    }).collect();
    for (_, row) in &rows { for (column, kind, _) in &mut specs { kind.include(&row[*column]); } }
    let text = |row: &StringRecord, (column, kind, digits): (usize, Kind, usize)| formatted(&row[column], kind, digits);
    let varies = |&(column, _, _): &(usize, Kind, usize)| rows.is_empty() || rows.iter().any(|(_, row)| row[column] != rows[0].1[column]);
    let (varying, constants): (Vec<_>, Vec<_>) = specs.into_iter().partition(varies);
    let mut output = String::new();
    match options.sample {
        Some(CsvSample::Rows(_)) => writeln!(output, "{} randomly sampled rows from {total}", rows.len()).unwrap(),
        Some(CsvSample::Fraction(fraction)) => writeln!(output, "{} rows sampled at {}% from {total}", rows.len(), significant(fraction * 100.0, 4)).unwrap(),
        None if options.start > 0 || options.end.is_some() => writeln!(output, "rows {}..{} from {total}", options.start, options.start + rows.len()).unwrap(),
        None if options.rows.is_some() => writeln!(output, "first {} rows from {total}", rows.len()).unwrap(), None => {}
    }
    if varying.is_empty() { output.push_str("No varying columns\n"); } else {
        let mut writer = csv::Writer::from_writer(Vec::new());
        writer.write_record(varying.iter().map(|&(column, _, _)| &headers[column])).unwrap();
        for (_, row) in &rows { writer.write_record(varying.iter().map(|&spec| text(row, spec))).unwrap(); }
        output.push_str(&String::from_utf8(writer.into_inner().unwrap()).unwrap());
    }
    if !constants.is_empty() { output.push_str("Constants:\n"); }
    for spec in constants { writeln!(output, "{}={}", &headers[spec.0], text(&rows[0].1, spec)).unwrap(); }
    Ok(output)
}
