//! Compact, typed CSV inspector (`viewcsv`) with significant-figure formatting and separated constants.
//! Intentionally bundled in `fastforest` so Python wheels and releases ship `viewcsv` alongside `fastforest`,
//! while staying internal to the Rust library (`cli::run_view` / `cli::format_view`).

use std::fmt::Write;
use std::path::Path;
use std::str::FromStr;

use csv::StringRecord;
use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

use crate::ForestError;
use crate::file::{Kind, csv_reader, file_error, sample_slot};

#[derive(Clone, Copy, Debug)]
pub(crate) enum CsvSample { Rows(usize), Fraction(f64) }

impl FromStr for CsvSample {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        if let Some(p) = value.strip_suffix('%') {
            let f = p.parse::<f64>().ok().ok_or("sample must be a row count or percentage")? / 100.0;
            (f.is_finite() && f > 0.0 && f <= 1.0).then_some(Self::Fraction(f)).ok_or_else(|| "sample percentage must be in (0, 100]".into())
        } else {
            let n = value.parse::<usize>().ok().ok_or("sample must be a row count or percentage")?;
            (n > 0).then_some(Self::Rows(n)).ok_or_else(|| "sample row count must be positive".into())
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct CsvViewOptions {
    pub columns: Vec<String>, pub rows: Option<usize>, pub start: usize, pub end: Option<usize>, pub sample: Option<CsvSample>, pub seed: u64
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

/// Show the chosen rows as CSV, then the columns that never vary.
pub(crate) fn view_csv(input: impl AsRef<Path>, options: &CsvViewOptions) -> Result<String, ForestError> {
    if options.sample.is_some() && (options.rows.is_some() || options.start > 0 || options.end.is_some()) {
        return Err(ForestError::new("sample cannot be used with rows, start or end"));
    }
    let end = options.end.unwrap_or(usize::MAX).min(options.start.saturating_add(options.rows.unwrap_or(usize::MAX)));
    if options.sample.is_none() && options.start >= end { return Err(ForestError::new("rows must be positive and end must be greater than start")); }
    let mut reader = csv_reader(input.as_ref())?;
    let headers = reader.headers().map_err(|error| file_error("could not read CSV headers", error))?.clone();
    let selected: Vec<_> = if options.columns.is_empty() { (0..headers.len()).collect() } else {
        options.columns.iter().map(|name| headers.iter().position(|header| header == name).ok_or_else(|| ForestError::new(format!("unknown column {name:?}"))))
            .collect::<Result<_, _>>()?
    };
    let (mut rng, mut rows, mut total, mut record) = (StdRng::seed_from_u64(options.seed), Vec::new(), 0usize, StringRecord::new());
    while reader.read_record(&mut record).map_err(|error| file_error("could not read CSV", error))? {
        let slot = match options.sample {
            Some(CsvSample::Rows(limit)) => sample_slot(total, limit, &mut rng),
            Some(CsvSample::Fraction(fraction)) => (rng.random::<f64>() < fraction).then_some(rows.len()),
            None => (options.start <= total && total < end).then_some(rows.len()),
        };
        if let Some(slot) = slot { if slot == rows.len() { rows.push((total, record.clone())); } else { rows[slot] = (total, record.clone()); } }
        total += 1;
    }
    if total == 0 { return Err(ForestError::new("CSV contains no data rows")); }
    if matches!(options.sample, Some(CsvSample::Rows(_))) { rows.sort_unstable_by_key(|(index, _)| *index); }
    let mut output = String::new();
    match options.sample {
        Some(CsvSample::Rows(_)) => writeln!(output, "{} randomly sampled rows from {total}", rows.len()).unwrap(),
        Some(CsvSample::Fraction(fraction)) => writeln!(output, "{} rows sampled at {}% from {total}", rows.len(), significant(fraction * 100.0, 4)).unwrap(),
        None if options.start > 0 || options.end.is_some() => {
            if rows.is_empty() { writeln!(output, "0 rows in range from {total}").unwrap(); }
            else { writeln!(output, "rows {}..{} from {total}", options.start, options.start + rows.len()).unwrap(); }
        }
        None if options.rows.is_some() => writeln!(output, "first {} rows from {total}", rows.len()).unwrap(),
        None => {}
    }
    if rows.is_empty() { return Ok(output); }
    let mut cols: Vec<_> = selected.into_iter().map(|index| {
        let lower = headers[index].to_lowercase();
        let digits = if ["second", "time", "fit", "predict", "proba"].iter().any(|part| lower.contains(part)) { 3 } else { 4 };
        (index, Kind::Integer, digits)
    }).collect();
    for (_, row) in &rows { for (index, kind, _) in &mut cols { kind.include(&row[*index]); } }
    let fmt = |(index, kind, digits): (usize, Kind, usize), row: &StringRecord| match kind {
        Kind::Float => row[index].parse::<f64>().map_or_else(|_| row[index].to_owned(), |v| significant(v, digits)),
        Kind::Integer | Kind::Text => row[index].to_owned(),
    };
    let (varying, constants): (Vec<_>, Vec<_>) = cols.into_iter().partition(|&(i, _, _)| rows.iter().any(|(_, r)| r[i] != rows[0].1[i]));
    if varying.is_empty() { output.push_str("No varying columns\n"); } else {
        let mut writer = csv::Writer::from_writer(Vec::new());
        writer.write_record(varying.iter().map(|&(i, _, _)| &headers[i])).unwrap();
        for (_, row) in &rows { writer.write_record(varying.iter().map(|&c| fmt(c, row))).unwrap(); }
        output.push_str(&String::from_utf8(writer.into_inner().unwrap()).unwrap());
    }
    if !constants.is_empty() { output.push_str("Constants:\n"); }
    for col in constants { writeln!(output, "{}={}", &headers[col.0], fmt(col, &rows[0].1)).unwrap(); }
    Ok(output)
}
