use std::sync::Arc;

use arrow_array::{ArrayRef, BooleanArray, Date32Array, Float32Array, Int64Array, NullArray, RecordBatch, StringArray, StringViewArray, TimestampSecondArray};
use arrow_schema::{Field, Schema};
use fastforest::{
    ClassifierForest, Config, EncodedData, Encoder, EncoderOptions, Encoding, FitOptions, FitPlan, Forest, MaxFeatures, MultiLabelSplit, SavedValue,
    StatTarget, plan_fit,
};
use ndarray::{Array1, Array2};

fn arrow_batch<S: Into<String>>(cols: impl IntoIterator<Item = (S, ArrayRef)>) -> RecordBatch {
    let (fields, arrays): (Vec<_>, Vec<_>) = cols.into_iter().map(|(n, a)| (Field::new(n.into(), a.data_type().clone(), true), a)).collect();
    RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap()
}

fn numeric_batch(rows: usize, cols: usize) -> RecordBatch {
    arrow_batch((0..cols).map(|col| {
        let arr = Float32Array::from_iter_values(
            (0..rows).map(|row| if col == cols - 1 { row as f32 / rows as f32 } else { ((row * 17 + col * 31) % 101) as f32 / 100. }));
        (format!("x{col}"), Arc::new(arr) as ArrayRef)
    }))
}

fn encoded(batch: &RecordBatch) -> (Encoder, EncodedData, ndarray::Array2<f32>) {
    let opts = FitOptions { date_columns: Some(&[]), seed: Some(42), ..FitOptions::default() };
    let (encoder, ranked) = Encoder::fit_arrow(batch, None, &opts).unwrap();
    let native = encoder.transform_arrow(batch).unwrap();
    (encoder, ranked, native)
}

fn same_floats(left: &[f32], right: &[f32]) -> bool { left.iter().zip(right).all(|(a, b)| a.to_bits() == b.to_bits()) }

#[test]
fn regression_and_classification_behaviour_story() {
    let batch = numeric_batch(240, 5);
    let (encoder, x, native) = encoded(&batch);
    let y = Array1::from_iter((0..x.n_rows()).map(|row| 4. * native[[row, 0]] - 2. * native[[row, 1]] + native[[row, 4]]));
    let config = Config { n_trees: 24, min_node_size: 8, max_node_samples: 80, seed: Some(42), oob: true, ..Config::default() };
    let fit = |config: &Config| Forest::fit(&x, y.view(), config, None).unwrap();
    let forest = fit(&config);
    let predictions = forest.predict(native.view()).unwrap();
    let baseline = y.iter().sum::<f32>() / y.len() as f32;
    let mse = predictions.iter().zip(&y).map(|(prediction, target)| (prediction - target).powi(2)).sum::<f32>() / y.len() as f32;
    let baseline_mse = y.iter().map(|target| (target - baseline).powi(2)).sum::<f32>() / y.len() as f32;
    assert!(mse < baseline_mse * 0.3 && (forest.feature_importances().iter().sum::<f32>() - 1.).abs() < 1e-5);
    assert!(same_floats(&predictions, &fit(&config).predict(native.view()).unwrap()));
    assert!(forest.oob().unwrap().counts.iter().filter(|&&count| count > 0).count() > x.n_rows() * 99 / 100);

    let trees = forest.predict_trees(native.view()).unwrap();
    assert_eq!(trees.dim(), (x.n_rows(), config.n_trees));
    for (row, prediction) in trees.rows().into_iter().zip(&predictions) {
        assert!((row.iter().sum::<f32>() / config.n_trees as f32 - prediction).abs() < 1e-5);
    }
    let (explained, bias, contributions) = forest.explain(native.view()).unwrap();
    for ((prediction, explained), parts) in predictions.iter().zip(&explained).zip(contributions.rows()) {
        assert!((prediction - explained).abs() < 1e-5 && (explained - bias - parts.iter().sum::<f32>()).abs() < 1e-4);
    }
    assert!(same_floats(&predictions, &forest.predict_arrow(&encoder, &batch).unwrap()));

    let configs = [Config { n_trees: 8, ..config.clone() }, Config { n_trees: 8, min_node_size: 16, ..config.clone() }];
    let standalone = configs.iter().map(fit).collect::<Vec<_>>();
    let batched = Forest::fit_batch(&x, y.view(), &configs, None, None).unwrap();
    for (standalone, batched) in standalone.iter().zip(&batched) {
        assert!(same_floats(&standalone.predict(native.view()).unwrap(), &batched.predict(native.view()).unwrap()));
        let (s_oob, b_oob) = (standalone.oob().unwrap(), batched.oob().unwrap());
        assert_eq!(s_oob.counts, b_oob.counts);
        assert!(same_floats(&s_oob.values, &b_oob.values));
    }
    let reversed = Forest::fit_batch(&x, y.view(), &[configs[1].clone(), configs[0].clone()], None, None).unwrap();
    assert!(same_floats(&batched[0].predict(native.view()).unwrap(), &reversed[1].predict(native.view()).unwrap()));

    let classes = Array1::from_iter(
        (0..x.n_rows()).map(|row| (((native[[row, 0]] * 100.0).round() as usize + 2 * (native[[row, 1]] * 100.0).round() as usize) % 3) as u32));
    let classifier = ClassifierForest::fit(&x, classes.view(), 3, &config, None).unwrap();
    let predicted = classifier.predict(native.view()).unwrap();
    let probabilities = classifier.predict_proba(native.view()).unwrap();
    assert!(predicted.iter().zip(&classes).filter(|(a, b)| a == b).count() > x.n_rows() * 9 / 10);
    assert!(probabilities.rows().into_iter().all(|row| (row.iter().sum::<f32>() - 1.).abs() < 1e-5));
    assert_eq!(predicted, classifier.predict_arrow(&encoder, &batch).unwrap());
    let c_oob = classifier.oob().unwrap();
    assert!(c_oob.values.as_chunks::<3>().0.iter().zip(&c_oob.counts).all(|(row, &count)| count == 0 || (row.iter().sum::<f32>() - 1.).abs() < 1e-5));

    let categorical = arrow_batch([("category", Arc::new(Float32Array::from_iter_values((0..120).map(|row| (row % 4) as f32))) as ArrayRef)]);
    let (_encoder, categorical_x, native) = encoded(&categorical);
    let categorical_y = Array1::from_iter((0..120).map(|row| if row % 4 == 2 { 10. } else { 0. }));
    let config = Config { n_trees: 1, bootstrap_fraction: Some(1.), bootstrap_max: None, max_node_samples: 120, min_node_size: 2,
        max_features: MaxFeatures::Fraction(1.), seed: Some(42), ..Config::default() };
    let equality = Forest::fit(&categorical_x, categorical_y.view(), &config, None).unwrap();
    assert_eq!(equality.predict(native.view()).unwrap(), categorical_y.to_vec());
    assert_eq!(equality.tree_structures(), vec![(3, 2, 1)]);

    assert_eq!(
        plan_fit(1_000_000, Some(20), None, Some(20_000), Some(false), false, 1, false).unwrap(),
        FitPlan { n_trees: 20, rows_per_tree: 20_000, pool_rows: 252_000, replacement: false }
    );
    assert_eq!(plan_fit(1_000_000, None, None, Some(40_000), None, false, 1, false).unwrap().n_trees, 50);
    assert_eq!(plan_fit(1_000_000, None, None, Some(240_000), None, false, 1, false).unwrap().n_trees, 32);
    assert_eq!(plan_fit(10_000, None, None, Some(40_000), None, false, 1, false).unwrap().n_trees, 64);

    let (_encoder, x, native) = encoded(&batch);
    let mut ml_y = Array2::<u8>::zeros((x.n_rows(), 4));
    for row in 0..x.n_rows() {
        ml_y[[row, 0]] = u8::from(native[[row, 0]] > 0.5);
        ml_y[[row, 1]] = u8::from(native[[row, 1]] > 0.5);
        ml_y[[row, 2]] = u8::from(native[[row, 0]] + native[[row, 1]] > 1.0);
        ml_y[[row, 3]] = 1; // constant label
    }
    let ml_cfg = Config { n_trees: 16, min_node_size: 6, max_node_samples: 80, max_labels: Some(2), seed: Some(42), oob: true, ..Config::classification() };
    let weights = [2.0f32, 1.0, 0.0, 1.0];
    let ml = ClassifierForest::fit_multilabel(&x, ml_y.view(), Some(&weights), &ml_cfg, None).unwrap();
    assert!(ml.is_multilabel() && ml.n_classes() == 4);
    assert!(ml.predict(native.view()).is_err() && ml.predict_arrow(&encoder, &batch).is_err());
    let ml_proba = ml.predict_proba(native.view()).unwrap();
    let ml_pred = ml.predict_multilabel(native.view()).unwrap();
    assert!(ml_proba.iter().all(|&p| (0.0..=1.0).contains(&p)));
    assert!(ml_proba.rows().into_iter().all(|row| (row[3] - 1.0).abs() < 1e-6));
    let acc = ml_pred.iter().zip(ml_y.iter()).filter(|(a, b)| a == b).count() as f32 / ml_pred.len() as f32;
    assert!(acc > 0.90);
    let ml2 = ClassifierForest::fit_multilabel(&x, ml_y.view(), Some(&weights), &Config { seed: Some(43), ..ml_cfg }, None).unwrap();
    let merged = ml.combined(&ml2).unwrap();
    assert!(merged.is_multilabel() && merged.n_trees() == 32);
    let ml2_proba = ml2.predict_proba(native.view()).unwrap();
    for ((a, b), p) in ml_proba.iter().zip(&ml2_proba).zip(merged.predict_proba(native.view()).unwrap()) { assert!((p - (a + b) / 2.0).abs() < 1e-6); }
    for split in [MultiLabelSplit::EntropyUnweighted, MultiLabelSplit::GaussianNodeStd] {
        let variant = ClassifierForest::fit_multilabel(&x, ml_y.view(), Some(&weights), &Config { multilabel_split: split, ..ml_cfg.clone() }, None).unwrap();
        let pred = variant.predict_multilabel(native.view()).unwrap();
        let acc = pred.iter().zip(ml_y.iter()).filter(|(a, b)| a == b).count() as f32 / pred.len() as f32;
        assert!(acc > 0.85, "split {} accuracy {acc}", split.as_str());
    }
    assert!(MultiLabelSplit::parse("bogus").is_err());
    assert!(Forest::fit(&x, y.view(), &Config { class_weight_power: 0.5, ..config.clone() }, None).is_err());
    assert!(ClassifierForest::fit(&x, classes.view(), 3, &Config { max_labels: Some(2), ..config.clone() }, None).is_err());
    assert!(ClassifierForest::fit_multilabel(&x, ml_y.view(), None, &Config { split_prior_rows: 1.0, ..ml_cfg.clone() }, None).is_err());

    // Two dominant labels (one 5% rare, cascading into heavy set) above max_labels must not saturate under EntropyUnweighted.
    let mut y_heavy = Array2::<u8>::zeros((x.n_rows(), 12));
    for row in 0..x.n_rows() {
        y_heavy[[row, 0]] = u8::from(native[[row, 0]] > 0.5);
        y_heavy[[row, 1]] = u8::from(row >= x.n_rows() - 12);
        for j in 2..12 { y_heavy[[row, j]] = u8::from(native[[row, 1]] > 0.5); }
    }
    let heavy_cfg = Config { n_trees: 8, min_node_size: 125, bootstrap_fraction: Some(1.0), replacement: false, max_node_samples: 240, max_labels: Some(4),
        max_features: MaxFeatures::Fraction(1.0), seed: Some(42), ..Config::classification() };
    let eq_fit = ClassifierForest::fit_multilabel(&x, y_heavy.view(), None, &heavy_cfg, None).unwrap();
    let mut w_dom = [1.0f32; 12];
    (w_dom[0], w_dom[1]) = (40.0, 200.0);
    let dom_fit = ClassifierForest::fit_multilabel(&x, y_heavy.view(), Some(&w_dom), &heavy_cfg, None).unwrap();
    assert!(eq_fit.feature_importances()[1] > 0.99 && eq_fit.feature_importances()[4] == 0.0);
    assert!(dom_fit.feature_importances()[4] > 0.2 && dom_fit.feature_importances()[0] > 0.2 && dom_fit.feature_importances()[1] == 0.0);
    let (eq_pred, dom_pred) = (eq_fit.predict_multilabel(native.view()).unwrap(), dom_fit.predict_multilabel(native.view()).unwrap());
    assert!(eq_pred.rows().into_iter().all(|p| p[1] == 0));
    assert!(dom_pred.rows().into_iter().enumerate().all(|(row, p)| p[1] == y_heavy[[row, 1]] && (row >= x.n_rows() - 12 || p[0] == y_heavy[[row, 0]])));

    // Packed u128 path (8 active labels, last weight 2) matches unpacked gathered path (9 active labels, last duplicated) bit-for-bit.
    let (mut y8, mut y9) = (Array2::<u8>::zeros((x.n_rows(), 8)), Array2::<u8>::zeros((x.n_rows(), 9)));
    for row in 0..x.n_rows() {
        let (a, b, c, d, e) = (native[[row, 0]], native[[row, 1]], native[[row, 2]], native[[row, 3]], native[[row, 4]]);
        let vals = [a > 0.5, b > 0.5, c > 0.5, d > 0.5, e > 0.5, a + b > 1.0, c + d > 1.0, a + e > 1.0];
        for (j, &v) in vals.iter().enumerate() {
            y8[[row, j]] = u8::from(v);
            y9[[row, j]] = u8::from(v);
        }
        y9[[row, 8]] = y8[[row, 7]];
    }
    let exact_cfg = Config { n_trees: 16, min_node_size: 6, max_node_samples: 80, max_labels: None, seed: Some(42), ..Config::classification() };
    let w8 = [1.0f32, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 2.0];
    let packed = ClassifierForest::fit_multilabel(&x, y8.view(), Some(&w8), &exact_cfg, None).unwrap();
    let unpacked = ClassifierForest::fit_multilabel(&x, y9.view(), None, &exact_cfg, None).unwrap();
    assert_eq!(packed.tree_structures(), unpacked.tree_structures());
    let (p8, p9) = (packed.predict_proba(native.view()).unwrap(), unpacked.predict_proba(native.view()).unwrap());
    let p9_head: Vec<f32> = p9.rows().into_iter().flat_map(|row| row.into_iter().take(8).copied()).collect();
    assert!(same_floats(p8.as_slice().unwrap(), &p9_head));

    // Rare labels (~0.3% positive across 4,000 rows) produce pure random split windows without panicking.
    let rare_n = 4_000usize;
    let rare_batch = arrow_batch((0..2).map(|col| {
        (format!("x{col}"), Arc::new(Float32Array::from_iter_values((0..rare_n).map(|row| ((row * (col + 3) + 7) % 1009) as f32 / 1009.0))) as ArrayRef)
    }));
    let (_rare_enc, rare_x, rare_native) = encoded(&rare_batch);
    let mut rare_y = Array2::<u8>::zeros((rare_n, 2));
    for i in 0..12 {
        rare_y[[i * 317, 0]] = 1;
        rare_y[[i * 331 + 13, 1]] = 1;
    }
    for split in [MultiLabelSplit::EntropyUnweighted, MultiLabelSplit::GaussianNodeStd] {
        for seed in 0..5 {
            let cfg = Config { n_trees: 8, max_node_samples: 320, multilabel_split: split, seed: Some(seed), ..Config::classification() };
            let fit = ClassifierForest::fit_multilabel(&rare_x, rare_y.view(), None, &cfg, None).unwrap();
            assert_eq!(fit.predict_proba(rare_native.view()).unwrap().dim(), (rare_n, 2));
        }
    }

    // Default max_cuts=31; random-threshold (15) and exact (None) cuts handle >max_node_samples features with point masses, and max_cuts=0 errors.
    assert_eq!(Config::default().max_cuts, Some(31));
    assert_eq!(Config::classification().max_cuts, Some(31));
    let cut_n = 500usize;
    let cut_batch = arrow_batch([
        ("x0", Arc::new(Float32Array::from_iter_values((0..cut_n).map(|r| if r % 3 == 0 { 0.0 } else { r as f32 / cut_n as f32 }))) as ArrayRef),
        ("x1", Arc::new(Float32Array::from_iter_values((0..cut_n).map(|r| ((r * 37) % cut_n) as f32 / cut_n as f32))) as ArrayRef),
    ]);
    let (_cut_enc, cut_x, cut_native) = encoded(&cut_batch);
    let cut_y = Array1::from_iter((0..cut_n).map(|row| 3.0 * cut_native[[row, 0]] - 2.0 * cut_native[[row, 1]]));
    let cut_cfg = Config { n_trees: 16, max_node_samples: 100, seed: Some(42), ..Config::default() };
    for max_cuts in [Some(15), None] {
        let cut_fit = Forest::fit(&cut_x, cut_y.view(), &Config { max_cuts, ..cut_cfg }, None).unwrap();
        let cut_pred = cut_fit.predict(cut_native.view()).unwrap();
        let cut_mse = cut_pred.iter().zip(&cut_y).map(|(p, t)| (p - t).powi(2)).sum::<f32>() / cut_n as f32;
        assert!(cut_mse < 0.05);
    }
    assert!(Forest::fit(&cut_x, cut_y.view(), &Config { max_cuts: Some(0), ..cut_cfg }, None).is_err());

    // Default max_features is CappedSqrt(0.9 / 0.6), exact through 180 features and sublinear above.
    assert_eq!(Config::default().max_features, MaxFeatures::CappedSqrt(0.9));
    assert_eq!(Config::classification().max_features, MaxFeatures::CappedSqrt(0.6));
    for frac in [0.6_f32, 0.9] { assert!((1..=180).all(|p| MaxFeatures::CappedSqrt(frac).resolve(p) == MaxFeatures::Fraction(frac).resolve(p))); }
    assert_eq!(MaxFeatures::CappedSqrt(0.6).resolve(500), 180);
    assert_eq!(MaxFeatures::CappedSqrt(0.9).resolve(500), 270);
    assert!(Forest::fit(&cut_x, cut_y.view(), &Config { max_features: MaxFeatures::CappedSqrt(0.0), ..cut_cfg }, None).is_err());

    // bootstrap_fraction > 1 with replacement=true draws > n_rows (not clamped to n_rows).
    let (_s_enc, s_x, _) = encoded(&numeric_batch(12, 2));
    let s_y = Array1::from_iter((0..12).map(|r| r as f32));
    let over = Forest::fit(
        &s_x, s_y.view(),
        &Config { n_trees: 1, min_node_size: 20, bootstrap_fraction: Some(2.0), bootstrap_max: None, replacement: true, seed: Some(42), ..Config::default() },
        None).unwrap();
    assert!(over.tree_structures()[0].2 > 0);

    // Ordered target statistics, target validation, and date/bundle name clashes.
    let fcol = |v: Vec<Option<f32>>| Arc::new(Float32Array::from(v)) as ArrayRef;
    let ord_batch = arrow_batch([
        ("time", fcol((0..120).map(|r| Some((r / 12) as f32)).collect())), ("lvl", fcol((0..120).map(|r| (r % 10 != 0).then_some((r % 6) as f32)).collect())),
        ("const", fcol(vec![Some(1.0); 120])),
    ]);
    let ord_y: Vec<f32> = (0..120).map(|r| 3.0 * (r / 12) as f32 + if r % 10 == 0 { 8.0 } else { (r % 6) as f32 }).collect();
    let ord_opts = FitOptions { date_columns: Some(&[]), order_column: Some(0), seed: Some(42),
        stats: EncoderOptions { target_statistics: true, min_rows_per_level: 1, min_stat_agreement: 0.8, frequency: true, ..EncoderOptions::default() },
        ..FitOptions::default() };
    let (ord_enc, ord_x) = Encoder::fit_arrow(&ord_batch, Some(StatTarget::Regression(&ord_y)), &ord_opts).unwrap();
    assert!(
        ord_enc.columns()[1].encodings().iter().any(|e| matches!(e, Encoding::Statistic(0)))
            && ord_x.n_columns() == 2
            && ord_x.n_projected() == ord_enc.n_features() - 2
    );
    let mut bad_y = ord_y.clone();
    bad_y[0] = f32::NAN;
    assert!(Encoder::fit_arrow(&ord_batch, Some(StatTarget::Regression(&bad_y)), &ord_opts).is_err());
    let mut bad_ml = vec![0u8; 120];
    bad_ml[0] = 2;
    assert!(Encoder::fit_arrow(&ord_batch, Some(StatTarget::MultiLabel { labels: &bad_ml, m: 1, weights: None }), &ord_opts).is_err());
    let probe = arrow_batch([("time", fcol(vec![Some(25.0), Some(5.0)])), ("lvl", fcol(vec![None, Some(2.0)])), ("const", fcol(vec![None, Some(f32::NAN)]))]);
    let probe_x = ord_enc.transform_arrow(&probe).unwrap();
    let lvl_col = ord_enc.columns()[0].encodings().len();
    assert!(probe_x[[0, lvl_col]].is_nan() && (probe_x[[0, lvl_col + 2]] - 12.0).abs() < 1e-5);
    let clash = arrow_batch([
        ("eventDate", Arc::new(StringArray::from_iter_values((0..40).map(|r| format!("2024-01-{:02}", (r % 28) + 1)))) as ArrayRef),
        ("eventYear_0", fcol((0..40).map(|r| Some(f32::from(u8::from(r % 2 == 0)))).collect())),
        ("eventYear_1", fcol((0..40).map(|r| Some(f32::from(u8::from(r % 2 == 1)))).collect())),
    ]);
    let date_spec = [(0, "%Y-%m-%d".into())];
    let (clash_enc, clash_x) =
        Encoder::fit_arrow(&clash, None, &FitOptions { date_columns: Some(&date_spec), seed: Some(1), ..FitOptions::default() }).unwrap();
    assert!(clash_enc.bundle_layout()[0].0 == "bundle_1" && clash_x.n_columns() == 2 && clash_x.n_projected() == clash_enc.n_features() - 1);
    let dup_dates = [(0, "%Y-%m-%d".into()), (0, "%Y-%m-%d".into())];
    assert!(Encoder::fit_arrow(&clash, None, &FitOptions { date_columns: Some(&dup_dates), ..FitOptions::default() }).is_err());
    assert!(Encoder::fit_arrow(&arrow_batch([("flag", clash.column(1).clone()), ("flag", clash.column(2).clone())]), None, &FitOptions::default()).is_err());
    assert!(
        Encoder::fit_arrow(
            &ord_batch, None, &FitOptions { stats: EncoderOptions { stat_components: 257, ..EncoderOptions::default() }, ..FitOptions::default() }
        )
        .is_err()
    );

    // Sorted-path observed-vs-missing split, random_splitter rank-0 safety, and Int64/Boolean into Values::Text.
    let one = |a: ArrayRef| arrow_batch([("x", a)]);
    let miss_y = Array1::from_iter((0..40).map(|r| if r < 30 { 0.0 } else { 10.0 }));
    let miss_base =
        Config { n_trees: 1, min_node_size: 2, bootstrap_fraction: Some(1.0), bootstrap_max: None, replacement: false, seed: Some(42), ..Config::default() };
    let (miss_enc, miss_x, _) = encoded(&one(fcol((0..40).map(|r| (r < 30).then_some(r as f32)).collect())));
    let sorted_miss = Forest::fit(&miss_x, miss_y.view(), &Config { max_node_samples: 20, max_cuts: None, ..miss_base }, None).unwrap();
    let miss_pred = sorted_miss.predict(miss_enc.transform_arrow(&one(fcol(vec![Some(0.0), None]))).unwrap().view()).unwrap();
    assert!(miss_pred[0] < 2.0 && miss_pred[1] > 8.0);
    let (rnd_enc, rnd_x, _) = encoded(&one(fcol((0..40).map(|r| (r < 30).then_some(f32::from(u8::from(r >= 15)))).collect())));
    let rnd_fit = Forest::fit(&rnd_x, miss_y.view(), &Config { n_trees: 8, random_splitter: true, ..miss_base }, None).unwrap();
    let rnd_pred = rnd_fit.predict(rnd_enc.transform_arrow(&one(fcol(vec![Some(0.0), Some(1.0), None]))).unwrap().view()).unwrap();
    assert!(rnd_pred[0] < 1.0 && rnd_pred[1] < 1.0 && rnd_pred[2] > 9.0);
    let (txt_enc, _, _) = encoded(&one(Arc::new(StringArray::from(vec!["1", "2", "100000001", "true", "false"]))));
    let txt = |s: &str| SavedValue::Text(s.into());
    let (i64_p, bool_p) = (one(Arc::new(Int64Array::from(vec![1, 100_000_001]))), one(Arc::new(BooleanArray::from(vec![true, false]))));
    for (b, want) in [
        (&i64_p, [txt("1"), txt("100000001")]), (&bool_p, [txt("true"), txt("false")]),
        (&one(Arc::new(StringViewArray::from(vec!["1", "true"]))), [txt("1"), txt("true")]),
        (&one(Arc::new(NullArray::new(2))), [SavedValue::Null, SavedValue::Null]),
    ] { assert_eq!(txt_enc.display_arrow(b, None).unwrap()[0], want); }
    assert!(txt_enc.transform_arrow(&i64_p).unwrap().iter().chain(txt_enc.transform_arrow(&bool_p).unwrap().iter()).all(|v| v.fract() == 0.0));
    for (arr, fmt) in [
        (Arc::new(Date32Array::from(vec![19_723, 19_724])) as ArrayRef, "%Y-%m-%d"),
        (Arc::new(TimestampSecondArray::from(vec![1_704_067_200, 1_704_153_600]).with_timezone("+02:00")), "%Y-%m-%dT%H:%M:%S%.f%z"),
    ] {
        let (enc, _) = Encoder::fit_arrow(&one(arr.clone()), None, &FitOptions::default()).unwrap();
        assert!(enc.date_columns()[0].1 == fmt && enc.transform_arrow(&one(arr)).unwrap().iter().all(|v| v.is_finite()));
    }

    // ClassProfiles.axes escapes orthogonal-block invariant subspaces and gates ordered multi-component axes directly.
    let blk_batch =
        arrow_batch([("t", fcol((0..160).map(|r| Some((r / 16) as f32)).collect())), ("g", fcol((0..160).map(|r| Some((r % 8) as f32)).collect()))]);
    let fit_ml = |y: &[u8], w: &[f32], order, min_agree, comps| {
        let opts = FitOptions { date_columns: Some(&[]), order_column: order, seed: Some(42),
            stats: EncoderOptions { min_rows_per_level: 1, min_stat_agreement: min_agree, stat_components: comps, ..EncoderOptions::default() },
            ..FitOptions::default() };
        let (enc, _) = Encoder::fit_arrow(&blk_batch, Some(StatTarget::MultiLabel { labels: y, m: w.len(), weights: Some(w) }), &opts).unwrap();
        let p = enc.transform_arrow(&blk_batch).unwrap();
        (enc.columns()[1].encodings().len(), p.column(p.ncols() - 1).to_vec())
    };
    let blk_y: Vec<u8> = (0..160).flat_map(|r| [u8::from(r % 2 == 0), u8::from(r % 8 >= 4), u8::from(r % 8 >= 4)]).collect();
    let (_, blk_s) = fit_ml(&blk_y, &[1.2, 0.9, 0.9], None, 0.0, 1);
    assert!((blk_s[0] - blk_s[1]).abs() < 1e-4 && (blk_s[0] - blk_s[4]).abs() > 0.5);
    let era_y: Vec<u8> = (0..160).flat_map(|r| [u8::from(if r < 96 { r % 8 >= 4 } else { r % 8 < 4 }), u8::from(r % 2 == 0)]).collect();
    let (era_n, era_s) = fit_ml(&era_y, &[40.0, 1.0], Some(0), 0.8, 2);
    assert!(era_n == 2 && (era_s[0] - era_s[2]).abs() < 1e-4 && (era_s[0] - era_s[1]).abs() > 0.5);
}
