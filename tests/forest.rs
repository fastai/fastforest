use std::sync::Arc;

use arrow_array::{ArrayRef, Float32Array, RecordBatch, StringArray};
use arrow_schema::{DataType, Field, Schema};
use fastforest::{
    ClassifierForest, Config, Encoder, EncoderOptions, Encoding, FitPlan, Forest, MaxFeatures, MultiLabelSplit, SavedValue, StatContext, StatTarget, plan_fit,
};
use ndarray::{Array1, Array2};

fn numeric_batch(rows: usize, cols: usize) -> RecordBatch {
    let fields = (0..cols).map(|col| Field::new(format!("x{col}"), DataType::Float32, false)).collect::<Vec<_>>();
    let arrays = (0..cols).map(|col| {
        Arc::new(Float32Array::from_iter_values((0..rows).map(|row| {
            let value = ((row * 17 + col * 31) % 101) as f32 / 100.;
            if col == cols - 1 { row as f32 / rows as f32 } else { value }
        }))) as ArrayRef
    }).collect();
    RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap()
}

fn encoded(batch: &RecordBatch) -> (Encoder, ndarray::Array2<u32>, ndarray::Array2<f32>) {
    let markers = vec![SavedValue::Text(String::new()); batch.num_columns()];
    let (encoder, ranked, _) = Encoder::fit_arrow(batch, &markers, false, Some(vec![]), Some(42), &EncoderOptions::default(), StatContext::default()).unwrap();
    let native = encoder.transform_arrow(batch).unwrap();
    (encoder, ranked, native)
}

fn same_floats(left: &[f32], right: &[f32]) -> bool { left.iter().zip(right).all(|(a, b)| a.to_bits() == b.to_bits()) }

#[test]
fn regression_and_classification_behaviour_story() {
    let batch = numeric_batch(240, 5);
    let (encoder, x, native) = encoded(&batch);
    let y = Array1::from_iter((0..x.nrows()).map(|row| 4. * native[[row, 0]] - 2. * native[[row, 1]] + native[[row, 4]]));
    let config = Config { n_trees: 24, min_node_size: 8, max_node_samples: 80, seed: Some(42), oob: true, ..Config::default() };
    let fit = |config: &Config| Forest::fit(x.view(), &encoder, y.view(), config, None, None).unwrap();
    let forest = fit(&config);
    let predictions = forest.predict(native.view()).unwrap();
    let baseline = y.iter().sum::<f32>() / y.len() as f32;
    let mse = predictions.iter().zip(&y).map(|(prediction, target)| (prediction - target).powi(2)).sum::<f32>() / y.len() as f32;
    let baseline_mse = y.iter().map(|target| (target - baseline).powi(2)).sum::<f32>() / y.len() as f32;
    assert!(mse < baseline_mse * 0.3 && (forest.feature_importances().iter().sum::<f32>() - 1.).abs() < 1e-5);
    assert!(same_floats(&predictions, &fit(&config).predict(native.view()).unwrap()));
    assert!(forest.oob_counts().unwrap().iter().filter(|&&count| count > 0).count() > x.nrows() * 99 / 100);

    let trees = forest.predict_trees(native.view()).unwrap();
    for (row, prediction) in trees.chunks_exact(config.n_trees).zip(&predictions) {
        assert!((row.iter().sum::<f32>() / config.n_trees as f32 - prediction).abs() < 1e-5);
    }
    let (explained, bias, contributions) = forest.explain(native.view()).unwrap();
    for ((prediction, explained), parts) in predictions.iter().zip(explained).zip(contributions.chunks_exact(x.ncols())) {
        assert!((prediction - explained).abs() < 1e-5 && (explained - bias - parts.iter().sum::<f32>()).abs() < 1e-4);
    }

    let configs = [Config { n_trees: 8, ..config.clone() }, Config { n_trees: 8, min_node_size: 16, ..config.clone() }];
    let standalone = configs.iter().map(|config| fit(config)).collect::<Vec<_>>();
    let batched = Forest::fit_batch(x.view(), &encoder, y.view(), &configs, None, None, None).unwrap();
    for (standalone, batched) in standalone.iter().zip(&batched) {
        assert!(same_floats(&standalone.predict(native.view()).unwrap(), &batched.predict(native.view()).unwrap()));
        assert_eq!(standalone.oob_counts(), batched.oob_counts());
        assert!(same_floats(standalone.oob_prediction().unwrap(), batched.oob_prediction().unwrap()));
    }
    let reversed = Forest::fit_batch(x.view(), &encoder, y.view(), &[configs[1].clone(), configs[0].clone()], None, None, None).unwrap();
    assert!(same_floats(&batched[0].predict(native.view()).unwrap(), &reversed[1].predict(native.view()).unwrap()));

    let classes = Array1::from_iter((0..x.nrows()).map(|row| ((x[[row, 0]] + 2 * x[[row, 1]]) % 3) as u32));
    let classifier = ClassifierForest::fit(x.view(), &encoder, classes.view(), 3, &config, None).unwrap();
    let predicted = classifier.predict(native.view()).unwrap();
    let probabilities = classifier.predict_proba(native.view()).unwrap();
    assert!(predicted.iter().zip(&classes).filter(|(a, b)| a == b).count() > x.nrows() * 9 / 10);
    assert!(probabilities.chunks_exact(3).all(|row| (row.iter().sum::<f32>() - 1.).abs() < 1e-5));
    assert!(
        classifier
            .oob_decision()
            .unwrap()
            .chunks_exact(3)
            .zip(classifier.oob_counts().unwrap())
            .all(|(row, &count)| count == 0 || (row.iter().sum::<f32>() - 1.).abs() < 1e-5)
    );

    let categorical = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("category", DataType::Float32, false)])),
        vec![Arc::new(Float32Array::from_iter_values((0..120).map(|row| (row % 4) as f32))) as ArrayRef]).unwrap();
    let (encoder, categorical_x, native) = encoded(&categorical);
    let categorical_y = Array1::from_iter((0..120).map(|row| if row % 4 == 2 { 10. } else { 0. }));
    let config = Config { n_trees: 1, bootstrap_fraction: Some(1.), bootstrap_max: None, max_node_samples: 120, min_node_size: 2,
        max_features: MaxFeatures::Fraction(1.), seed: Some(42), ..Config::default() };
    let equality = Forest::fit(categorical_x.view(), &encoder, categorical_y.view(), &config, None, None).unwrap();
    assert_eq!(equality.predict(native.view()).unwrap(), categorical_y.to_vec());
    assert_eq!(equality.tree_structures(), vec![(3, 2, 1)]);

    assert_eq!(
        plan_fit(1_000_000, Some(20), None, Some(20_000), Some(false), false, 1, false).unwrap(),
        FitPlan { n_trees: 20, rows_per_tree: 20_000, pool_rows: 252_000, replacement: false }
    );
    assert_eq!(plan_fit(1_000_000, None, None, Some(40_000), None, false, 1, false).unwrap().n_trees, 50);
    assert_eq!(plan_fit(1_000_000, None, None, Some(240_000), None, false, 1, false).unwrap().n_trees, 32);
    assert_eq!(plan_fit(10_000, None, None, Some(40_000), None, false, 1, false).unwrap().n_trees, 64);

    let (encoder, x, native) = encoded(&batch);
    let mut ml_y = Array2::<u8>::zeros((x.nrows(), 4));
    for row in 0..x.nrows() {
        ml_y[[row, 0]] = u8::from(native[[row, 0]] > 0.5);
        ml_y[[row, 1]] = u8::from(native[[row, 1]] > 0.5);
        ml_y[[row, 2]] = u8::from(native[[row, 0]] + native[[row, 1]] > 1.0);
        ml_y[[row, 3]] = 1; // constant label
    }
    let ml_cfg = Config { n_trees: 16, min_node_size: 6, max_node_samples: 80, class_weight_power: 0.0, max_labels: Some(2), seed: Some(42), oob: true,
        ..Config::classification() };
    let weights = [2.0f32, 1.0, 0.0, 1.0];
    let ml = ClassifierForest::fit_multilabel(x.view(), &encoder, ml_y.view(), Some(&weights), &ml_cfg, None).unwrap();
    assert!(ml.is_multilabel() && ml.n_classes() == 4);
    assert!(ml.predict(native.view()).is_err());
    let ml_proba = ml.predict_proba(native.view()).unwrap();
    let ml_pred = ml.predict_multilabel(native.view()).unwrap();
    assert!(ml_proba.iter().all(|&p| (0.0..=1.0).contains(&p)));
    assert!(ml_proba.chunks_exact(4).all(|row| (row[3] - 1.0).abs() < 1e-6));
    let acc = ml_pred.iter().zip(ml_y.as_slice().unwrap()).filter(|(a, b)| a == b).count() as f32 / ml_pred.len() as f32;
    assert!(acc > 0.90);
    let ml2 = ClassifierForest::fit_multilabel(x.view(), &encoder, ml_y.view(), Some(&weights), &Config { seed: Some(43), ..ml_cfg }, None).unwrap();
    let merged = ml.combined(&ml2).unwrap();
    assert!(merged.is_multilabel() && merged.n_trees() == 32);
    for split in [MultiLabelSplit::EntropyUnweighted, MultiLabelSplit::EntropyUniform, MultiLabelSplit::GaussianNodeStd] {
        let variant =
            ClassifierForest::fit_multilabel(x.view(), &encoder, ml_y.view(), Some(&weights), &Config { multilabel_split: split, ..ml_cfg.clone() }, None)
                .unwrap();
        let pred = variant.predict_multilabel(native.view()).unwrap();
        let acc = pred.iter().zip(ml_y.as_slice().unwrap()).filter(|(a, b)| a == b).count() as f32 / pred.len() as f32;
        assert!(acc > 0.85, "split {} accuracy {acc}", split.as_str());
    }
    assert!(MultiLabelSplit::parse("bogus").is_err());

    // Two dominant labels (one 5% rare, cascading into heavy set) above max_labels must not saturate under EntropyUnweighted.
    let mut y_heavy = Array2::<u8>::zeros((x.nrows(), 12));
    for row in 0..x.nrows() {
        y_heavy[[row, 0]] = u8::from(native[[row, 0]] > 0.5);
        y_heavy[[row, 1]] = u8::from(row >= x.nrows() - 12);
        for j in 2..12 { y_heavy[[row, j]] = u8::from(native[[row, 1]] > 0.5); }
    }
    let heavy_cfg = Config { n_trees: 8, min_node_size: 125, bootstrap_fraction: Some(1.0), replacement: false, max_node_samples: 240, max_labels: Some(4),
        max_features: MaxFeatures::Fraction(1.0), seed: Some(42), ..Config::classification() };
    let eq_fit = ClassifierForest::fit_multilabel(x.view(), &encoder, y_heavy.view(), None, &heavy_cfg, None).unwrap();
    let mut w_dom = [1.0f32; 12];
    (w_dom[0], w_dom[1]) = (40.0, 200.0);
    let dom_fit = ClassifierForest::fit_multilabel(x.view(), &encoder, y_heavy.view(), Some(&w_dom), &heavy_cfg, None).unwrap();
    assert!(eq_fit.feature_importances()[1] > 0.99 && eq_fit.feature_importances()[4] == 0.0);
    assert!(dom_fit.feature_importances()[4] > 0.2 && dom_fit.feature_importances()[0] > 0.2 && dom_fit.feature_importances()[1] == 0.0);
    let (eq_pred, dom_pred) = (eq_fit.predict_multilabel(native.view()).unwrap(), dom_fit.predict_multilabel(native.view()).unwrap());
    assert!(eq_pred.as_chunks::<12>().0.iter().all(|p| p[1] == 0));
    assert!(dom_pred.as_chunks::<12>().0.iter().enumerate().all(|(row, p)| p[1] == y_heavy[[row, 1]] && (row >= x.nrows() - 12 || p[0] == y_heavy[[row, 0]])));

    // Packed u128 path (8 active labels, last weight 2) matches unpacked gathered path (9 active labels, last duplicated) bit-for-bit.
    let (mut y8, mut y9) = (Array2::<u8>::zeros((x.nrows(), 8)), Array2::<u8>::zeros((x.nrows(), 9)));
    for row in 0..x.nrows() {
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
    let packed = ClassifierForest::fit_multilabel(x.view(), &encoder, y8.view(), Some(&w8), &exact_cfg, None).unwrap();
    let unpacked = ClassifierForest::fit_multilabel(x.view(), &encoder, y9.view(), None, &exact_cfg, None).unwrap();
    assert_eq!(packed.tree_structures(), unpacked.tree_structures());
    let (p8, p9) = (packed.predict_proba(native.view()).unwrap(), unpacked.predict_proba(native.view()).unwrap());
    let p9_head: Vec<f32> = p9.as_chunks::<9>().0.iter().flat_map(|row| row[..8].iter().copied()).collect();
    assert!(same_floats(&p8, &p9_head));

    // Rare labels (~0.3% positive across 4,000 rows) produce pure random split windows without panicking.
    let rare_n = 4_000usize;
    let rare_cols: Vec<ArrayRef> = (0..2)
        .map(|col| Arc::new(Float32Array::from((0..rare_n).map(|row| ((row * (col + 3) + 7) % 1009) as f32 / 1009.0).collect::<Vec<_>>())) as ArrayRef)
        .collect();
    let rare_schema = Arc::new(Schema::new(vec![Field::new("x0", DataType::Float32, false), Field::new("x1", DataType::Float32, false)]));
    let rare_batch = RecordBatch::try_new(rare_schema, rare_cols).unwrap();
    let (rare_enc, rare_x, rare_native) = encoded(&rare_batch);
    let mut rare_y = Array2::<u8>::zeros((rare_n, 2));
    for i in 0..12 {
        rare_y[[i * 317, 0]] = 1;
        rare_y[[i * 331 + 13, 1]] = 1;
    }
    for split in [MultiLabelSplit::EntropyUnweighted, MultiLabelSplit::EntropyUniform, MultiLabelSplit::GaussianNodeStd] {
        for seed in 0..5 {
            let cfg = Config { n_trees: 8, max_node_samples: 320, multilabel_split: split, seed: Some(seed), ..Config::classification() };
            let fit = ClassifierForest::fit_multilabel(rare_x.view(), &rare_enc, rare_y.view(), None, &cfg, None).unwrap();
            assert_eq!(fit.predict_proba(rare_native.view()).unwrap().len(), rare_n * 2);
        }
    }

    // Default max_cuts=31; random-threshold (15) and exact (None) cuts handle >max_node_samples features with point masses, and max_cuts=0 errors.
    assert_eq!(Config::default().max_cuts, Some(31));
    assert_eq!(Config::classification().max_cuts, Some(31));
    let cut_n = 500usize;
    let cut_x0 = Float32Array::from_iter_values((0..cut_n).map(|row| if row % 3 == 0 { 0.0 } else { row as f32 / cut_n as f32 }));
    let cut_x1 = Float32Array::from_iter_values((0..cut_n).map(|row| ((row * 37) % cut_n) as f32 / cut_n as f32));
    let cut_batch = RecordBatch::try_new(
        Arc::new(Schema::new(vec![Field::new("x0", DataType::Float32, false), Field::new("x1", DataType::Float32, false)])),
        vec![Arc::new(cut_x0) as ArrayRef, Arc::new(cut_x1) as ArrayRef]).unwrap();
    let (cut_enc, cut_x, cut_native) = encoded(&cut_batch);
    let cut_y = Array1::from_iter((0..cut_n).map(|row| 3.0 * cut_native[[row, 0]] - 2.0 * cut_native[[row, 1]]));
    let cut_cfg = Config { n_trees: 16, max_node_samples: 100, seed: Some(42), ..Config::default() };
    for max_cuts in [Some(15), None] {
        let cut_fit = Forest::fit(cut_x.view(), &cut_enc, cut_y.view(), &Config { max_cuts, ..cut_cfg }, None, None).unwrap();
        let cut_pred = cut_fit.predict(cut_native.view()).unwrap();
        let cut_mse = cut_pred.iter().zip(&cut_y).map(|(p, t)| (p - t).powi(2)).sum::<f32>() / cut_n as f32;
        assert!(cut_mse < 0.05);
    }
    assert!(Forest::fit(cut_x.view(), &cut_enc, cut_y.view(), &Config { max_cuts: Some(0), ..cut_cfg }, None, None).is_err());

    // Default max_features is CappedSqrt(0.9 / 0.6), exact through 180 features and sublinear above.
    assert_eq!(Config::default().max_features, MaxFeatures::CappedSqrt(0.9));
    assert_eq!(Config::classification().max_features, MaxFeatures::CappedSqrt(0.6));
    for frac in [0.6_f32, 0.9] { assert!((1..=180).all(|p| MaxFeatures::CappedSqrt(frac).resolve(p) == MaxFeatures::Fraction(frac).resolve(p))); }
    assert_eq!(MaxFeatures::CappedSqrt(0.6).resolve(500), 180);
    assert_eq!(MaxFeatures::CappedSqrt(0.9).resolve(500), 270);
    assert!(Forest::fit(cut_x.view(), &cut_enc, cut_y.view(), &Config { max_features: MaxFeatures::CappedSqrt(0.0), ..cut_cfg }, None, None).is_err());

    // bootstrap_fraction > 1 with replacement=true draws > n_rows (not clamped to n_rows).
    let (s_enc, s_x, _) = encoded(&numeric_batch(12, 2));
    let s_y = Array1::from_iter((0..12).map(|r| r as f32));
    let over = Forest::fit(
        s_x.view(), &s_enc, s_y.view(),
        &Config { n_trees: 1, min_node_size: 20, bootstrap_fraction: Some(2.0), bootstrap_max: None, replacement: true, seed: Some(42), ..Config::default() },
        None, None).unwrap();
    assert!(over.tree_structures()[0].2 > 0);

    // Detrended predict_trees/explain/OOB, agreement_sample_rows=0, transform_arrow parity, and bundle/date name clash.
    let fcol = |v: Vec<Option<f32>>| Arc::new(Float32Array::from(v)) as ArrayRef;
    let ord_schema = Arc::new(Schema::new(["time", "lvl", "const"].map(|n| Field::new(n, DataType::Float32, true)).to_vec()));
    let ord_batch = RecordBatch::try_new(ord_schema.clone(), vec![
        fcol((0..120).map(|r| Some((r / 12) as f32)).collect()), fcol((0..120).map(|r| (r % 10 != 0).then_some((r % 6) as f32)).collect()),
        fcol(vec![Some(1.0); 120]),
    ]).unwrap();
    let ord_markers = vec![SavedValue::Text(String::new()); 3];
    let ord_y: Vec<f32> = (0..120).map(|r| 3.0 * (r / 12) as f32 + if r % 10 == 0 { 8.0 } else { (r % 6) as f32 }).collect();
    let ord_opts = EncoderOptions { target_statistics: true, min_rows_per_level: 1, min_stat_agreement: 0.8, frequency: true, ..EncoderOptions::default() };
    let (ord_enc, ord_x, trend) = Encoder::fit_arrow(
        &ord_batch, &ord_markers, false, Some(vec![]), Some(42), &ord_opts,
        StatContext { target: Some(StatTarget::Regression(&ord_y)), order_column: Some(0), detrend: true, ..StatContext::default() }).unwrap();
    assert!(ord_enc.columns()[1].encodings().iter().any(|e| matches!(e, Encoding::Statistic(0))));
    let (trend, trend_vals) = trend.unwrap();
    let ord_y_arr = Array1::from_vec(ord_y);
    let detrended = Forest::fit(
        ord_x.view(), &ord_enc, ord_y_arr.view(), &Config { n_trees: 8, seed: Some(42), oob: true, ..Config::default() }, None, Some((trend, &trend_vals)))
    .unwrap();
    let oob_mse: f32 = detrended.oob_prediction().unwrap().iter().zip(detrended.oob_counts().unwrap()).zip(detrended.oob_indices().unwrap())
        .filter(|((_, c), _)| **c > 0).map(|((p, _), &r)| (p - ord_y_arr[r]).powi(2)).sum::<f32>() / 120.0;
    assert!(oob_mse < 5.0);
    let probe =
        RecordBatch::try_new(ord_schema, vec![fcol(vec![Some(25.0), Some(5.0)]), fcol(vec![None, Some(2.0)]), fcol(vec![None, Some(f32::NAN)])]).unwrap();
    let mut probe_x = ord_enc.transform_arrow(&probe).unwrap();
    let lvl_col = ord_enc.columns()[0].encodings().len();
    assert!(probe_x[[0, lvl_col]].is_nan() && (probe_x[[0, lvl_col + 2]] - 12.0).abs() < 1e-5);
    probe_x[[1, 0]] = f32::NAN;
    let (dp, dt, (de, db, dc)) =
        (detrended.predict(probe_x.view()).unwrap(), detrended.predict_trees(probe_x.view()).unwrap(), detrended.explain(probe_x.view()).unwrap());
    for (i, &p) in dp.iter().enumerate() {
        let (tm, parts) =
            (dt[i * 8..(i + 1) * 8].iter().sum::<f32>() / 8.0, dc[i * detrended.n_features()..(i + 1) * detrended.n_features()].iter().sum::<f32>());
        assert!((tm - p).abs() < 1e-4 && (de[i] - p).abs() < 1e-4 && (db + parts - p).abs() < 1e-4);
    }
    let clash = RecordBatch::try_new(Arc::new(Schema::new(vec![
        Field::new("eventDate", DataType::Utf8, false), Field::new("eventYear_0", DataType::Float32, false),
        Field::new("eventYear_1", DataType::Float32, false),
    ])), vec![
        Arc::new(StringArray::from_iter_values((0..40).map(|r| format!("2024-01-{:02}", (r % 28) + 1)))) as ArrayRef,
        fcol((0..40).map(|r| Some(f32::from(u8::from(r % 2 == 0)))).collect()), fcol((0..40).map(|r| Some(f32::from(u8::from(r % 2 == 1)))).collect()),
    ]).unwrap();
    let (clash_enc, _, _) =
        Encoder::fit_arrow(&clash, &ord_markers, false, Some(vec![(0, "%Y-%m-%d".into())]), Some(1), &EncoderOptions::default(), StatContext::default())
            .unwrap();
    assert_eq!(clash_enc.bundle_layout()[0].0, "bundle_1");
}
