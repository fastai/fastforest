use std::fs;
use std::fs::File;
use std::process::Command;
use std::sync::Arc;

use arrow_array::{
    ArrayRef, BooleanArray, DictionaryArray, Float32Array, Float64Array, Int32Array, Int64Array, RecordBatch, StringArray, UInt8Array, UInt64Array,
};
use arrow_ipc::{reader::FileReader, writer::FileWriter};
use arrow_schema::{Field, Schema};
use fastforest::{
    ClassifierForest, Config, Encoder, EncoderOptions, FileFitOptions, FitOptions, SavedModel, SavedValue, StatTarget, Task, compile_model,
    convert_csv_to_arrow, fit_file, predict_file,
};
use ndarray::Array2;

fn options(task: Task, target: &str, n_trees: usize) -> FileFitOptions {
    let mut opts = FileFitOptions::for_task(task);
    (opts.targets, opts.n_trees, opts.config.seed) = (vec![target.into()], Some(n_trees), Some(42));
    opts
}

fn write_arrow(path: &std::path::Path, cols: Vec<(&str, ArrayRef)>) -> RecordBatch {
    let (fields, arrays): (Vec<_>, Vec<_>) = cols.into_iter().map(|(n, a)| (Field::new(n, a.data_type().clone(), true), a)).collect();
    let batch = RecordBatch::try_new(Arc::new(Schema::new(fields)), arrays).unwrap();
    let mut writer = FileWriter::try_new(File::create(path).unwrap(), &batch.schema()).unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    batch
}

#[test]
fn mixed_file_and_model_story() {
    fastforest::cli::run(["fastforest", "--help"]).unwrap();
    for sub in ["fit", "predict", "convert", "compile"] { fastforest::cli::run(["fastforest", sub, "--help"]).unwrap(); }
    fastforest::cli::run_view(["viewcsv", "--help"]).unwrap();
    let directory = tempfile::tempdir().unwrap();
    let data = directory.path().join("mixed.csv");
    let mut csv = String::from("number,color,target,label\n");
    for row in 0..240 {
        let color = ["red", "green", "blue"][row % 3];
        let target = row as f32 * 0.5 + (row % 3) as f32 * 4.;
        let label = ["low", "middle", "high"][row % 3];
        csv.push_str(&format!("{row},{color},{target},{label}\n"));
    }
    fs::write(&data, csv).unwrap();

    let summary = directory.path().join("summary.csv");
    fs::write(&summary, "dataset,loss,fit_seconds,task\na,0.123456,1.23456,classification\nb,0.00123456,2.34567,classification\n").unwrap();
    let view =
        |path: &std::path::Path, extra: &[&str]| fastforest::cli::format_view(["viewcsv", path.to_str().unwrap()].into_iter().chain(extra.iter().copied()));
    assert_eq!(view(&summary, &[]).unwrap().unwrap(), "dataset,loss,fit_seconds\na,0.1235,1.23\nb,0.001235,2.35\nConstants:\ntask=classification\n");
    assert_eq!(
        view(&summary, &["--start", "1", "--end", "2"]).unwrap().unwrap(),
        "rows 1..2 from 2\nNo varying columns\nConstants:\ndataset=b\nloss=0.001235\nfit_seconds=2.35\ntask=classification\n"
    );
    assert_eq!(view(&summary, &["--start", "100"]).unwrap().unwrap(), "0 rows in range from 2\n");
    assert!(view(&data, &["--sample", "20", "--seed", "42"]).unwrap().unwrap().starts_with("20 randomly sampled rows from 240\n"));
    for bad in [&["--sample", "1", "--rows", "1"][..], &["--sample", "0"], &["--sample", "200%"]] { assert!(view(&summary, bad).is_err()); }
    assert_eq!(view(&summary, &["--cols", "dataset,fit_seconds"]).unwrap().unwrap(), "dataset,fit_seconds\na,1.23\nb,2.35\n");
    let ids_csv = directory.path().join("ids.csv");
    fs::write(&ids_csv, "id,val\n007,1\n7,2\n").unwrap();
    assert_eq!(view(&ids_csv, &[]).unwrap().unwrap(), "id,val\n007,1\n7,2\n");

    let base = options(Task::Regression, "target", 4);
    for (opts, needle) in [
        (FileFitOptions { stat_options: EncoderOptions { stat_components: 0, ..EncoderOptions::default() }, ..base.clone() }, "stat_components"),
        (FileFitOptions { config: Config { max_cuts: Some(0), ..base.config.clone() }, ..base }, "max_cuts"),
    ] { assert!(fit_file(directory.path().join("missing.csv"), &opts).unwrap_err().to_string().contains(needle)); }
    let unknown = fit_file(&data, &FileFitOptions { order: Some("nope".into()), ..options(Task::Regression, "target", 12) });
    assert!(unknown.unwrap_err().to_string().contains("unknown order column"));
    let regression = fit_file(&data, &FileFitOptions { order: Some("label".into()), ..options(Task::Regression, "target", 12) }).unwrap();
    let model_path = directory.path().join("regression.ffm");
    regression.save(&model_path).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert_eq!(fs::metadata(&model_path).unwrap().mode(), fs::metadata(&data).unwrap().mode()); // as readable as any other new file
    }
    let loaded = SavedModel::load(&model_path).unwrap();
    let predictions = directory.path().join("regression-predictions.csv");
    predict_file(&loaded, &data, &predictions, 17, false).unwrap();
    let output = fs::read_to_string(predictions).unwrap();
    assert_eq!(output.lines().count(), 241);
    assert_eq!(output.lines().next(), Some("prediction"));

    let classifier = fit_file(&data, &options(Task::Classification, "label", 12)).unwrap();
    let probabilities = directory.path().join("probabilities.csv");
    predict_file(&classifier, &data, &probabilities, 19, true).unwrap();
    let output = fs::read_to_string(probabilities).unwrap();
    assert_eq!(output.lines().count(), 241);
    assert_eq!(output.lines().next(), Some("proba_high,proba_low,proba_middle"));

    let arrow = directory.path().join("mixed.arrow");
    write_arrow(&arrow, vec![
        ("number", Arc::new(Int64Array::from_iter_values(0..240))),
        ("color", Arc::new(StringArray::from((0..240).map(|row| ["red", "green", "blue"][row % 3]).collect::<Vec<_>>()))),
        ("target", Arc::new(Float32Array::from_iter_values((0..240).map(|row| row as f32 * 0.5 + (row % 3) as f32 * 4.)))),
        ("label", Arc::new(StringArray::from((0..240).map(|row| ["low", "middle", "high"][row % 3]).collect::<Vec<_>>()))),
    ]);
    let model = fit_file(&arrow, &options(Task::Classification, "label", 12)).unwrap();
    let arrow_predictions = directory.path().join("arrow-predictions.arrow");
    predict_file(&model, &arrow, &arrow_predictions, 19, true).unwrap();
    let reader = FileReader::try_new(File::open(&arrow_predictions).unwrap(), None).unwrap();
    assert_eq!(reader.map(|batch| batch.unwrap().num_rows()).sum::<usize>(), 240);

    let numeric_csv = directory.path().join("numeric.csv");
    let mut numeric = String::from("x0,x1,target\n");
    for row in 0..211 { numeric.push_str(&format!("{row},{},{:.3}\n", row % 7, row as f32 * 0.25)); }
    fs::write(&numeric_csv, numeric).unwrap();
    let numeric_arrow = directory.path().join("numeric.arrow");
    convert_csv_to_arrow(&numeric_csv, &numeric_arrow, 23).unwrap();
    let model = fit_file(&numeric_arrow, &options(Task::Regression, "target", 8)).unwrap();
    let output = directory.path().join("predictions.arrow");
    predict_file(&model, &numeric_arrow, &output, 17, false).unwrap();
    let reader = FileReader::try_new(File::open(&output).unwrap(), None).unwrap();
    assert_eq!(reader.map(|batch| batch.unwrap().num_rows()).sum::<usize>(), 211);
    let (dup_csv, dup_arrow) = (directory.path().join("dup.csv"), directory.path().join("dup.arrow"));
    fs::write(&dup_csv, "x0,x0,x1\n1,2,3\n").unwrap();
    write_arrow(&dup_arrow, ["x0", "x0", "x1"].into_iter().map(|n| (n, Arc::new(Int64Array::from(vec![1])) as ArrayRef)).collect());
    for path in [&dup_csv, &dup_arrow] { assert!(predict_file(&model, path, &output, 17, false).unwrap_err().to_string().contains("unique")); }

    // Typed integer classes sort numerically (2 before 10) and fit_file auto-detects dates unless explicitly overridden.
    let typed_arrow = directory.path().join("typed.arrow");
    let typed_batch = write_arrow(&typed_arrow, vec![
        ("when", Arc::new(StringArray::from_iter_values((0..40).map(|r| format!("2024-01-{:02}", (r % 28) + 1))))),
        ("cls", Arc::new(Int64Array::from_iter_values((0..40).map(|r| if r % 2 == 0 { 10 } else { 2 })))), (
            "dcls", Arc::new(DictionaryArray::try_new(Int32Array::from_iter_values((0..40).map(|r| r % 2)), Arc::new(Int64Array::from(vec![10, 2]))).unwrap()),
        ),
    ]);
    let auto_dated = fit_file(&typed_arrow, &options(Task::Classification, "cls", 4)).unwrap();
    assert_eq!(auto_dated.encoder().date_columns(), &[(0, "%Y-%m-%d".to_owned())]);
    assert_eq!(
        SavedModel::from_bytes(&auto_dated.to_bytes().unwrap()).unwrap().encoder().display_arrow(&typed_batch.project(&[0, 2]).unwrap(), Some(&[1])).unwrap()
            [0][0], SavedValue::Int(2024)
    );
    let SavedModel::Classification { classes: dict_classes, .. } = fit_file(&typed_arrow, &options(Task::Classification, "dcls", 4)).unwrap() else { panic!() };
    assert_eq!(dict_classes, [SavedValue::Int(2), SavedValue::Int(10)]);
    let typed_proba = directory.path().join("typed_proba.csv");
    predict_file(&auto_dated, &typed_arrow, &typed_proba, 20, true).unwrap();
    assert_eq!(fs::read_to_string(&typed_proba).unwrap().lines().next(), Some("proba_2,proba_10"));
    let no_dates = fit_file(&typed_arrow, &FileFitOptions { date_columns: Some(vec![]), ..options(Task::Classification, "cls", 4) }).unwrap();
    assert!(no_dates.encoder().date_columns().is_empty());
    let cli_model = directory.path().join("typed_cli.ffm");
    let cli = [
        "fastforest", "fit", typed_arrow.to_str().unwrap(), "--task", "classification", "--target", "cls", "--n-trees", "4", "--seed", "42", "-o",
        cli_model.to_str().unwrap(), "--date-column", "none",
    ];
    fastforest::cli::run(cli).unwrap();
    assert!(SavedModel::load(&cli_model).unwrap().encoder().date_columns().is_empty());
    assert!(fastforest::cli::run(cli.into_iter().chain(["--date-column", "when=%Y-%m-%d"])).is_err());

    // Dictionary value-nulls (non-null keys pointing to null dictionary values) and float NaN targets are rejected as missing.
    let dict_vals = Arc::new(StringArray::from(vec![Some("0"), None, Some("1")]));
    let dict_null = Arc::new(DictionaryArray::try_new(Int32Array::from(vec![0, 1, 2, 0]), dict_vals).unwrap());
    let dict_arrow = directory.path().join("dict_null.arrow");
    write_arrow(&dict_arrow, vec![("x", Arc::new(Int64Array::from_iter_values(0..4))), ("y", dict_null)]);
    for task in [Task::Classification, Task::Regression, Task::MultiLabel] {
        assert!(fit_file(&dict_arrow, &options(task, "y", 4)).unwrap_err().to_string().contains("cannot be missing"));
    }
    let nan_arrow = directory.path().join("nan_cls.arrow");
    write_arrow(&nan_arrow, vec![("x", Arc::new(Int64Array::from_iter_values(0..4))), ("y", Arc::new(Float64Array::from(vec![0.0, 1.0, f64::NAN, 0.0])))]);
    assert!(fit_file(&nan_arrow, &options(Task::Classification, "y", 4)).unwrap_err().to_string().contains("cannot be missing"));
}

#[test]
fn multilabel_file_and_cli_story() {
    let dir = tempfile::tempdir().unwrap();
    let (csv_path, model_path, colors) = (dir.path().join("ml.csv"), dir.path().join("ml.ffm"), ["red", "green", "blue"]);
    let mut csv = String::from("x0,color,l0,l1,l2\n");
    for r in 0..240 { csv.push_str(&format!("{r},{},{},{},1.0\n", colors[r % 3], u8::from(r >= 120), r % 3 == 0)); }
    fs::write(&csv_path, csv).unwrap();
    assert!(fit_file(&csv_path, &options(Task::Regression, "l1", 4)).is_ok());
    let run = |args: &[&str]| {
        fastforest::cli::run(["fastforest", "fit", csv_path.to_str().unwrap(), "-o", model_path.to_str().unwrap()].into_iter().chain(args.iter().copied()))
    };
    run(&[
        "--task", "multilabel", "--target", "l0,l1", "--target", "l2", "--n-trees", "12", "--seed", "42", "--max-labels", "2", "--max-cuts", "none",
        "--label-weights", "l0=3,l2=0",
    ]).unwrap();
    let loaded = SavedModel::load(&model_path).unwrap();
    let SavedModel::Classification { forest, classes, .. } = &loaded else { panic!() };
    assert!(
        forest.is_multilabel()
            && loaded.encoder().input_names() == ["x0", "color"]
            && classes == &[SavedValue::Text("l0".into()), SavedValue::Text("l1".into()), SavedValue::Text("l2".into())]
    );
    let (pred_csv, proba_csv) = (dir.path().join("pred.csv"), dir.path().join("proba.csv"));
    predict_file(&loaded, &csv_path, &pred_csv, 29, false).unwrap();
    predict_file(&loaded, &csv_path, &proba_csv, 29, true).unwrap();
    let (pred, proba) = (fs::read_to_string(&pred_csv).unwrap(), fs::read_to_string(&proba_csv).unwrap());
    assert_eq!((pred.lines().next(), proba.lines().next()), (Some("l0,l1,l2"), Some("proba_l0,proba_l1,proba_l2")));
    assert!(pred.lines().skip(1).enumerate().filter(|(r, l)| *l == format!("{},{},1", u8::from(*r >= 120), u8::from(r % 3 == 0))).count() > 230);
    assert!(proba.lines().skip(1).all(|l| {
        let p: Vec<f32> = l.split(',').map(|s| s.parse().unwrap()).collect();
        p.len() == 3 && (p[2] - 1.0).abs() < 1e-6 && p.iter().all(|&v| (0.0..=1.0).contains(&v))
    }));

    // Arrow IPC typed targets (UInt8/Boolean/Float32) match in-memory Encoder + ClassifierForest::fit_multilabel bit-for-bit.
    let arrow_path = dir.path().join("ml.arrow");
    let full = write_arrow(&arrow_path, vec![
        ("x0", Arc::new(Int64Array::from_iter_values(0..240))), ("color", Arc::new(StringArray::from_iter_values((0..240).map(|r| colors[r % 3])))),
        ("l0", Arc::new(UInt8Array::from_iter_values((0..240).map(|r| u8::from(r >= 120))))),
        ("l1", Arc::new(BooleanArray::from_iter((0..240).map(|r| Some(r % 3 == 0))))),
        ("l2", Arc::new(Float32Array::from_iter_values((0..240).map(|r| f32::from(u8::from(r % 5 == 0)))))),
    ]);
    let mut opts = FileFitOptions { targets: vec!["l0".into(), "l1".into(), "l2".into()], n_trees: Some(12),
        label_weights: vec![("l0".into(), 2.5), ("l2".into(), 0.0)], config: Config { max_cuts: Some(15), seed: Some(42), ..Config::classification() },
        ..FileFitOptions::for_task(Task::MultiLabel) };
    let SavedModel::Classification { encoder: f_enc, forest: f_forest, .. } = fit_file(&arrow_path, &opts).unwrap() else { panic!() };
    let (pred_batch, w) = (full.project(&[0, 1]).unwrap(), [2.5f32, 1.0, 0.0]);
    let y = Array2::from_shape_fn((240, 3), |(r, c)| u8::from([r >= 120, r % 3 == 0, r % 5 == 0][c]));
    let fit_opts = FitOptions { date_columns: Some(&[]), agreement_sample_rows: Some(240), seed: Some(42), ..FitOptions::default() };
    let (enc, x) = Encoder::fit_arrow(&pred_batch, Some(StatTarget::MultiLabel { labels: y.as_slice().unwrap(), m: 3, weights: Some(&w) }), &fit_opts).unwrap();
    let cfg = Config { n_trees: 12, sample_rows: Some(240), replacement: true, ..opts.config.clone() };
    let mem_p =
        ClassifierForest::fit_multilabel(&x, y.view(), Some(&w), &cfg, None).unwrap().predict_proba(enc.transform_arrow(&pred_batch).unwrap().view()).unwrap();
    let file_p = f_forest.predict_proba(f_enc.transform_arrow(&pred_batch).unwrap().view()).unwrap();
    assert!(mem_p.iter().zip(file_p).all(|(a, b)| a.to_bits() == b.to_bits()));

    for bad in [
        &["--task", "regression", "--target", "l0,l1"][..], &["--task", "classification", "--target", "l0", "--target", "l1"],
        &["--task", "multilabel", "--target", "l0,l1", "--class-weight-power", "0.5"],
    ] { assert!(run(bad).is_err()); }
    (opts.targets, opts.label_weights, opts.config) = (vec!["a".into()], vec![], Config::classification());
    let (bad_csv, bad_arrow) = (dir.path().join("bad.csv"), dir.path().join("bad.arrow"));
    for s in ["x,a\n1,\n2,0\n", "x,a\n1,2\n2,0\n"] {
        fs::write(&bad_csv, s).unwrap();
        assert!(fit_file(&bad_csv, &opts).is_err());
    }
    for v in [[Some(0.0f32), None], [Some(0.0), Some(f32::NAN)], [Some(0.0), Some(0.5)]] {
        write_arrow(&bad_arrow, vec![("x", Arc::new(Float32Array::from(vec![1.0, 2.0]))), ("a", Arc::new(Float32Array::from(v.to_vec())))]);
        assert!(fit_file(&bad_arrow, &opts).is_err());
    }
}

#[test]
fn compact_ffm_roundtrip_and_edge_cases() {
    let dir = tempfile::tempdir().unwrap();
    let eq_bits = |a: &[f32], b: &[f32]| a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits());

    // Regression bit-exact predict + explain (internal node values, equality, missing_right) + constant-X root-leaf tree.
    let reg_csv = dir.path().join("reg.csv");
    let mut csv = String::from("x0,cat,y\n");
    for r in 0..180 {
        csv.push_str(&format!(
            "{},{},{:.3}\n", if r % 11 == 0 { String::new() } else { r.to_string() }, ["a", "b", "c", "d"][r % 4], r as f32 * 0.3 + (r % 4) as f32 * 5.0
        ));
    }
    fs::write(&reg_csv, csv).unwrap();
    let reg = fit_file(&reg_csv, &options(Task::Regression, "y", 8)).unwrap();
    let reg_bytes = reg.to_bytes().unwrap();
    let reg_back = SavedModel::from_bytes(&reg_bytes).unwrap();
    let (SavedModel::Regression { encoder: e1, forest: f1, .. }, SavedModel::Regression { encoder: e2, forest: f2, .. }) = (&reg, &reg_back) else { panic!() };
    let batch = write_arrow(&dir.path().join("reg.arrow"), vec![
        ("x0", Arc::new(StringArray::from_iter_values((0..40).map(|r| if r % 11 == 0 { String::new() } else { r.to_string() })))),
        ("cat", Arc::new(StringArray::from_iter_values((0..40).map(|r| ["a", "b", "c", "d"][r % 4])))),
    ]);
    let ((p1, b1, c1), (p2, b2, c2)) =
        (f1.explain(e1.transform_arrow(&batch).unwrap().view()).unwrap(), f2.explain(e2.transform_arrow(&batch).unwrap().view()).unwrap());
    assert!(b1.to_bits() == b2.to_bits() && eq_bits(&p1, &p2) && eq_bits(c1.as_slice().unwrap(), c2.as_slice().unwrap()));

    let const_csv = dir.path().join("const.csv");
    fs::write(&const_csv, "x,y\n1,10\n1,20\n1,30\n1,40\n").unwrap();
    let cbytes = fit_file(&const_csv, &options(Task::Regression, "y", 4)).unwrap().to_bytes().unwrap();
    assert_eq!(cbytes, SavedModel::from_bytes(&cbytes).unwrap().to_bytes().unwrap());

    // Multiclass and sparse multi-label (all-zero trees / cross-tree gap rollover) bit-exact roundtrips.
    let check_cls = |model: &SavedModel, x: &RecordBatch| {
        let bytes = model.to_bytes().unwrap();
        let back = SavedModel::from_bytes(&bytes).unwrap();
        assert_eq!(bytes, back.to_bytes().unwrap());
        let (SavedModel::Classification { encoder: e1, forest: f1, .. }, SavedModel::Classification { encoder: e2, forest: f2, .. }) = (model, &back) else {
            panic!()
        };
        assert!(eq_bits(f1.predict_proba_arrow(e1, x).unwrap().as_slice().unwrap(), f2.predict_proba_arrow(e2, x).unwrap().as_slice().unwrap()));
    };
    let cls_arrow = dir.path().join("cls.arrow");
    let cls_batch = write_arrow(
        &cls_arrow,
        vec![("x", Arc::new(Int64Array::from_iter_values(0..18))), ("c", Arc::new(StringArray::from_iter_values((0..18).map(|r| ["c0", "c1", "c2"][r / 6]))))]);
    let mut cls_opts = FileFitOptions { targets: vec!["c".into()], n_trees: Some(4), ..FileFitOptions::for_task(Task::Classification) };
    (cls_opts.config.seed, cls_opts.config.bootstrap_fraction) = (Some(u64::MAX), Some(0.7));
    let cls = fit_file(&cls_arrow, &cls_opts).unwrap();
    check_cls(&cls, &cls_batch.project(&[0]).unwrap());
    let params = cls.parameters();
    assert!(params.contains(&("seed".into(), SavedValue::Int(i128::from(u64::MAX)))));
    assert!(params.contains(&("bootstrap_fraction".into(), SavedValue::Float(0.7))));

    let ml_arrow = dir.path().join("ml_sparse.arrow");
    let ml_batch = write_arrow(&ml_arrow, vec![
        ("x", Arc::new(Int64Array::from_iter_values(0..16))), ("l0", Arc::new(UInt8Array::from_iter_values((0..16).map(|r| u8::from(r == 0))))),
        ("l1", Arc::new(UInt8Array::from_iter_values((0..16).map(|r| u8::from(r == 0))))),
    ]);
    let mut ml_opts = FileFitOptions { targets: vec!["l0".into(), "l1".into()], n_trees: Some(12), ..FileFitOptions::for_task(Task::MultiLabel) };
    ml_opts.config.seed = Some(11);
    check_cls(&fit_file(&ml_arrow, &ml_opts).unwrap(), &ml_batch.project(&[0]).unwrap());

    let u64_arrow = dir.path().join("u64_cls.arrow");
    write_arrow(&u64_arrow, vec![("x", Arc::new(Int64Array::from(vec![0, 1, 2]))), ("c", Arc::new(UInt64Array::from(vec![0, u64::MAX - 1, u64::MAX])))]);
    assert!(matches!(fit_file(&u64_arrow, &cls_opts), Err(e) if e.to_string().contains("signed 64-bit")));
    assert!(SavedModel::from_bytes(b"FFM\0\x0d\0\0\0rest").is_err());
    assert!(SavedModel::from_bytes(&reg_bytes[..reg_bytes.len() - 4]).is_err());
    let mut flipped = reg_bytes;
    flipped[12] ^= 0xff;
    assert!(SavedModel::from_bytes(&flipped).is_err());
}

#[test]
#[ignore = "builds a complete standalone release executable"]
fn standalone_executable_story() {
    let directory = tempfile::tempdir().unwrap();
    let data = directory.path().join("data.csv");
    fs::write(&data, "x,y\n0,0\n1,2\n2,4\n3,6\n4,8\n5,10\n").unwrap();
    let model = fit_file(&data, &options(Task::Regression, "y", 4)).unwrap();
    let executable = directory.path().join(if cfg!(windows) { "predict.exe" } else { "predict" });
    compile_model(&model, &executable).unwrap();
    let predictions = directory.path().join("predictions.csv");
    let status = Command::new(&executable).args([data.as_os_str(), "--output".as_ref(), predictions.as_os_str()]).status().unwrap();
    assert!(status.success());
    assert_eq!(fs::read_to_string(predictions).unwrap().lines().count(), 7);
}
