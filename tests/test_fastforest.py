import shutil,subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np,pandas as pd,pyarrow as pa,pytest

from fastforest import FastForest,FastForestClassifier,drop_column_importance,feature_dependence,feature_relations,load,sklearn_preprocessor
from fastforest.auto import AutoForest,AutoForestClassifier
from fastforest.preprocessing import _Encoder
from fastforest.tools import _prediction_loss,forest_suite,screen,validate

def test_amlb_cache(tmp_path):
    from fastforest.datasets import amlb,load_amlb
    d = amlb("click", tmp_path)
    d.folder.mkdir(parents=True)
    pd.DataFrame(dict(x=[1,2], click=[0,1])).to_parquet(d.folder/"data.pq")
    assert not d.ready() and d.ready("x")
    (d.folder/"metadata.json").write_text('{"data_set_description":{"default_target_attribute":"click"}}')
    assert d.ready() and not d.ready("missing")
    X,y = load_amlb("click", tmp_path)
    assert list(X) == ["x"] and list(y) == [0,1]
    assert d.load("x")[1].name == "x"
    assert set(d.missing()) == {"features.json","qualities.json"}

def test_signed_zero_and_new_missing_preprocessing(tmp_path):
    X = np.array([[0.], [-0.], [1.], [-1.]], dtype=np.float32)
    tiny = FastForest(n_trees=2, seed=42).fit(X, X[:,0])
    assert tiny.replacement_ and np.isfinite(tiny.predict(X)).all()
    large = np.array([[2.**63], [2.**64]])
    assert np.array_equal(tiny.partial_dependence(large, "x0").grids[0], large[:,0])
    train = pd.DataFrame({"number":[1.,2.,3.,4.], "label":["001","1","1","c"]})
    missing = pd.DataFrame({"number":[np.nan,2.], "label":[None,"001"]})
    with pytest.raises(ValueError, match="had none during training"):
        FastForest(n_trees=2, seed=42).fit(train, X[:,0]).predict(missing)
    permissive = FastForest(n_trees=2, seed=42, allow_new_missing=True).fit(train, X[:,0])
    assert np.isfinite(permissive.predict(missing)).all()
    numeric_permissive = FastForest(n_trees=2, seed=42, allow_new_missing=True).fit(X, X[:,0])
    assert np.isfinite(numeric_permissive.predict(pd.DataFrame({"x0":[np.nan]}))).all() # the all-numeric fast path accepts new missing too
    config = [("defaults", permissive.get_params())]
    assert np.isfinite(validate(permissive, train, X[:,0], missing, X[:2,0], config).results[0].validation_loss)
    permissive.save(tmp_path/"permissive.ffm")
    restored = load(tmp_path/"permissive.ffm")
    assert restored.allow_new_missing and np.array_equal(restored.predict(missing), permissive.predict(missing))
    assert np.array_equal(restored.explain(missing).prediction, restored.predict(missing))
    assert restored.partial_dependence(missing.assign(number=np.nan), "label").grids[0].tolist() == ["001"]
    empty_rel = feature_relations(missing.assign(number=np.nan, other=np.nan))
    assert np.isnan(empty_rel.correlation[0,2]) and empty_rel.counts[0,2] == 0
    chunked = pd.DataFrame({"s":pd.Series(pd.arrays.ArrowExtensionArray(pa.chunked_array([["a","b"], ["c","d"]]))), "n":[1.,2.,3.,4.]})
    assert np.isfinite(FastForest(n_trees=2, seed=42).fit(chunked, X[:,0]).predict(chunked)).all()

def test_fit_predict_oob_story(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.random((300, 5))
    y = 5*X[:, 0] - 3*X[:, 1] + X[:, 4]
    model = FastForest(n_trees=24, min_node_size=8, replacement=False, max_node_samples=80, seed=99, oob=True)

    assert model.fit(X[:, ::-1][:, ::-1], y) is model # non-contiguous float64 input is accepted
    predictions = model.predict(X)
    baseline_mse = np.mean((y-y.mean())**2)
    assert predictions.dtype == np.float32
    assert predictions.shape == y.shape
    assert np.mean((predictions-y)**2) < baseline_mse*0.3
    assert model.n_features_in_ == X.shape[1]
    assert model.get_params()["cutoff_divisor"] == 10
    assert model.get_params()["max_features"] == "capped_sqrt"
    assert model.get_params()["split_prior_rows"] == 3
    assert FastForest().max_node_samples == 320 and FastForest().max_cuts == 31
    assert FastForestClassifier().class_weight_power == .75 and FastForestClassifier().max_labels == 8
    assert FastForestClassifier().multilabel_split == "entropy_unweighted" and FastForestClassifier().max_cuts == 31
    assert FastForest().min_node_size == 8 and FastForest().max_features == "capped_sqrt"
    assert FastForest().target_statistics and FastForest().min_rows_per_level == 20 and np.isclose(FastForest().min_stat_agreement, .75)
    assert model.oob_prediction_.shape == y.shape
    assert model.oob_counts_.shape == y.shape
    assert np.array_equal(model.oob_indices_, np.arange(len(y)))
    assert np.mean(model.oob_counts_ > 0) >= 0.99
    assert np.array_equal(predictions, FastForest(n_trees=24, min_node_size=8,
        replacement=False, max_node_samples=80, seed=99, oob=True).fit(X, y).predict(X))
    assert np.array_equal(predictions, FastForest(n_trees=24, min_node_size=8, replacement=False, max_node_samples=80,
        seed=99, oob=True, target_statistics=True, frequency=True).fit(X, y).predict(X)) # continuous columns qualify nowhere, so statistics change nothing

    alternate = FastForest(n_trees=12, min_node_size=8, max_node_samples=80, seed=99,
        random_splitter=True, max_features="sqrt").fit(X, y)
    alternate_predictions = alternate.predict(X)
    assert np.mean((alternate_predictions-y)**2) < baseline_mse*0.3
    assert alternate.get_params()["random_splitter"] is True

    tree_predictions = model.predict_trees(X)
    assert tree_predictions.shape == (len(X), model.n_trees)
    assert np.allclose(tree_predictions.mean(axis=1), predictions, atol=1e-5)
    assert np.array_equal(model.predict_std(X), tree_predictions.std(axis=1))

    explanation = model.explain(X[:4])
    assert np.allclose(explanation.prediction, explanation.bias+explanation.contributions.sum(axis=1), atol=1e-4)
    assert explanation.row()[0][0] == "x0"
    split_importance = model.split_importance()
    assert np.isclose(split_importance.values.sum(), 1)
    importance = model.permutation_importance(X, y, n_repeats=2, n_samples=None)
    assert importance.sorted().names[0] == "x0"
    assert model.prediction_importance(X, n_repeats=2, n_samples=100).sorted().names[0] == "x0"
    dropped = model.drop_column_importance(X, y, features=["x0"], seed=model.seed)
    assert dropped.values[0] > 0 and dropped.baseline == importance.baseline

    pdp = model.partial_dependence(X, "x0", grid_points=8, n_samples=100)
    assert pdp.average.shape == (8,) and pdp.individual.shape == (100, 8)
    assert pdp.average[-1] > pdp.average[0]
    assert pdp.clustered_ice(3).shape == (3, 8)
    categorical = model.partial_dependence(X, {"choice":["x0", "x1"]}, n_samples=50)
    assert categorical.grids[0].tolist() == ["x0", "x1"] and categorical.individual.shape == (50, 2)
    surface = model.partial_dependence(X, ["x0", "x1"], grid_points=5, n_samples=50)
    assert surface.average.shape == (5, 5) and surface.individual is None
    with pytest.raises(ValueError, match="only supported for classification"): model.partial_dependence(X, "x0", target="x0")

    related = np.column_stack([X[:200, :3], X[:200, 0]])
    relations = feature_relations(related, ["signal", "other", "weak", "signal_copy"])
    assert ("signal", "signal_copy") in relations.groups(threshold=0.01) and (relations.counts == 200).all()
    related = pd.DataFrame(related, columns=['signal', 'other', 'weak', 'signal_copy'])
    related.loc[::10, 'signal'] = np.nan
    dependence = feature_dependence(related.assign(empty=np.nan), n_samples=None, n_trees=5)
    assert dependence.predictability[0] > 0.8 and dependence.predictability[3] > 0.8
    assert np.isnan(dependence.predictability[4]) and np.isnan(dependence.importance[4]).all()

    mixed = np.empty((300, 5), dtype=object)
    mixed[:,0] = ["NA" if i%37 == 0 else str(i) for i in range(len(mixed))]
    mixed[:,1] = ["rare" if i%29 == 0 else "middle" if i%3 == 0 else "common" for i in range(len(mixed))]
    mixed[:,2] = [f"group-{i%9}" for i in range(len(mixed))]
    mixed[:,3] = [str(i%12) for i in range(len(mixed))]
    mixed[:,4] = ""
    mixed_y = np.asarray([0 if value == "NA" else float(value) for value in mixed[:,0]]) + (mixed[:,1] == "common")*20
    mixed_frame = pd.DataFrame(mixed, columns=[f"x{i}" for i in range(mixed.shape[1])])
    mixed_frame[["x1", "x2"]] = mixed_frame[["x1", "x2"]].astype("category")
    with pytest.warns(UserWarning, match="Skipping features"): sklearn_X = sklearn_preprocessor(
        mixed_frame, {0:"NA"}, onehot_max=4).fit_transform(mixed_frame, mixed_y)
    assert sklearn_X.shape == (len(mixed_frame), 6)
    mixed_model = FastForest(n_trees=20, seed=42, missing_values={0:"NA"}).fit(mixed_frame, mixed_y)
    arrow_model = FastForest(n_trees=20, seed=42, missing_values={0:"NA"}).fit(
        pa.Table.from_pandas(mixed_frame, preserve_index=False), mixed_y)
    assert np.array_equal(arrow_model.predict(pa.Table.from_pandas(mixed_frame.iloc[:20], preserve_index=False)), mixed_model.predict(mixed_frame.iloc[:20]))
    assert [info.kind for info in mixed_model.column_info_] == ["numeric", "lexical", "lexical", "numeric", "discarded"]
    assert mixed_model.column_info_[3].all_int and mixed_model.column_info_[3].encoded_features == ("x3",)
    assert mixed_model.column_info_[4].encoded_features == ()
    assert mixed_model.column_info_[2].encoded_features == ("x2",) # the agreement gate rejects a non-transferable statistic
    assert mixed_model.column_info_[0].encoded_features == ("x0",) and not any(name.endswith("_missing") for name in mixed_model._encoder.encoded_names)
    assert mixed_model.column_info_[1].encoded_features == ("x1",)
    stat_model = FastForest(n_trees=20, seed=42, missing_values={0:"NA"}, target_statistics=True, frequency=True,
        min_rows_per_level=1, min_stat_agreement=0).fit(mixed_frame, mixed_y)
    assert stat_model.column_info_[2].encoded_features == ("x2", "x2_stat", "x2_count")
    assert stat_model.column_info_[3].encoded_features == ("x3", "x3_stat") # balanced column omits constant _count
    stat_model.save(tmp_path/"statistics.ffm")
    restored_stats = load(tmp_path/"statistics.ffm")
    assert restored_stats._encoder.encoded_names == stat_model._encoder.encoded_names
    assert np.array_equal(restored_stats.predict(mixed_frame[:20]), stat_model.predict(mixed_frame[:20]))
    repeated_continuous = pd.DataFrame({"continuous":np.repeat([.1,.2,.3,.4,.5,.6], [40,45,50,55,55,55])})
    continuous_model = FastForest(n_trees=4, seed=42, target_statistics=True, frequency=True,
        min_rows_per_level=1, min_stat_agreement=0).fit(repeated_continuous, np.arange(300.))
    assert continuous_model.column_info_[0].encoded_features == ("continuous", "continuous_stat", "continuous_count")
    stat_encoder = _Encoder(missing_values={0:"NA"}, seed=42, stats=dict(target_statistics=True, min_rows_per_level=1,
        min_stat_agreement=0.0, stat_components=1, frequency=True, natural_sort=False))
    stat_encoder.fit_transform(mixed_frame, np.asarray(mixed_y, dtype=np.float32))
    stat_column = list(stat_encoder.encoded_names).index("x2_stat")
    inference_stats = stat_encoder.transform(mixed_frame)[:,stat_column]
    groups = mixed_frame["x2"].to_numpy()
    assert all(len(set(inference_stats[groups == level])) == 1 for level in set(groups)) # inference: one table value per level
    missing_rows = mixed_frame["x0"].to_numpy() == "NA"
    missing_stats = stat_encoder.transform(mixed_frame)[missing_rows]
    names = list(stat_encoder.encoded_names)
    assert set(missing_stats[:,names.index("x0_stat")]) == {np.float32(mixed_y[missing_rows].mean())} # missing is a level: it gets its own mean, not the prior
    assert set(missing_stats[:,names.index("x0_count")]) == {float(missing_rows.sum())} # and its real frequency, not zero
    times = np.repeat(np.arange(10), 12)
    levels = np.tile(np.repeat(list("abcdef"), 2), 10)
    ordered_frame = pd.DataFrame({"time":times, "level":levels})
    ordered_y = (ordered_frame.time+ordered_frame.level.map({level:i for i,level in enumerate("abcdef")})).to_numpy(dtype=np.float32)
    ordered_encoder = _Encoder(seed=42, order="time", stats=dict(target_statistics=True, min_rows_per_level=1,
        min_stat_agreement=.8, stat_components=1, frequency=False, natural_sort=False))
    ordered_encoder.fit_transform(ordered_frame, ordered_y)
    ordered_stat = list(ordered_encoder.encoded_names).index("level_stat")
    ordered_inference = ordered_encoder.transform(ordered_frame)[:,ordered_stat]
    assert all(len(set(ordered_inference[ordered_frame.level == level])) == 1 for level in set(levels))
    agreement = FastForest(n_trees=4, seed=42, order="time", min_rows_per_level=1,
        min_stat_agreement=.8).fit(ordered_frame, ordered_y)
    flipped_y = np.where(times < 5, pd.Categorical(levels).codes, 5-pd.Categorical(levels).codes).astype(np.float32)
    unstable = FastForest(n_trees=4, seed=42, order="time", min_rows_per_level=1,
        min_stat_agreement=.8).fit(ordered_frame, flipped_y)
    assert "level_stat" in agreement._encoder.encoded_names and "level_stat" not in unstable._encoder.encoded_names
    agreement.save(tmp_path/"stat_only.ffm")
    assert np.array_equal(load(tmp_path/"stat_only.ffm").predict(ordered_frame[:8]), agreement.predict(ordered_frame[:8]))
    ordered_without_stats = FastForest(n_trees=4, seed=42, order="time", target_statistics=False).fit(ordered_frame, ordered_y)
    assert not any(name.endswith("_stat") for name in ordered_without_stats._encoder.encoded_names)
    count_column = list(stat_encoder.encoded_names).index("x2_count")
    level_counts = mixed_frame["x2"].map(mixed_frame["x2"].value_counts()).fillna(0).to_numpy()
    assert (stat_encoder.transform(mixed_frame)[:,count_column] == level_counts).all() # counts are exact, not bucketed
    counted = FastForest(n_trees=4, seed=42, missing_values={0:"NA"}, target_statistics=False, frequency=True).fit(mixed_frame, mixed_y)
    assert counted.column_info_[2].encoded_features == ("x2", "x2_count") and np.isfinite(counted.predict(mixed_frame[:4])).all()
    items = pd.DataFrame({"item":["item2","item10","item3"]*20})
    assert FastForest(n_trees=2, seed=42).fit(items, np.arange(60.))._encoder.transform(items.iloc[:3])[:,0].tolist() == [0., 2., 1.] # digit runs compare numerically by default
    lexical = FastForest(n_trees=2, seed=42, natural_sort=False).fit(items, np.arange(60.))
    assert lexical._encoder.transform(items.iloc[:3])[:,0].tolist() == [1., 0., 2.] # natural_sort=False restores plain lexical order
    binary_model = FastForestClassifier(n_trees=8, seed=42, missing_values={0:"NA"}, target_statistics=True, stat_components=2,
        min_rows_per_level=1, min_stat_agreement=0).fit(mixed_frame, mixed[:,1] == "common")
    assert "x2_stat" in binary_model._encoder.encoded_names # binary classification is the two-class profile projection
    assert not any(name.endswith("_stat2") for name in binary_model._encoder.encoded_names) # components cap at K-1
    multiclass_model = FastForestClassifier(n_trees=8, seed=42, missing_values={0:"NA"}, target_statistics=True, frequency=True,
        stat_components=2, min_rows_per_level=1, min_stat_agreement=0).fit(mixed_frame, mixed[:,3])
    assert "x2_stat" in multiclass_model._encoder.encoded_names # multiclass projects level class-profiles onto principal axes
    assert "x2_stat2" in multiclass_model._encoder.encoded_names # the second component is its own gated feature
    assert "x2_count" in multiclass_model._encoder.encoded_names # frequency needs no target, so multiclass carries it
    assert mixed_model.feature_importances_.shape == (mixed.shape[1],) and np.isclose(mixed_model.feature_importances_.sum(), 1)
    assert np.isfinite(mixed_model.predict(mixed_frame.iloc[:4])).all()
    missing_signal = np.arange(600, dtype=np.float32).reshape(-1, 1)
    missing_target = np.zeros(600, dtype=np.float32)
    missing_signal[:100],missing_target[:100] = np.nan,10
    missing_regression = FastForest(n_trees=8, seed=42, missing_values={0:np.nan}).fit(missing_signal, missing_target)
    assert missing_regression.predict([[np.nan], [500]])[0] > 8 and missing_regression.predict([[np.nan], [500]])[1] < 2
    not_a_time = pd.DataFrame({"when":[-2**63,1,2,3]*20}) # NumPy's integer for a missing time
    assert FastForest(n_trees=2, seed=42, missing_values={"when":-2**63}).fit(not_a_time, np.arange(80.)).column_info_[0].had_missing
    novel = mixed[:4].copy()
    novel[:,0] = ["10.5", "301", "NA", "-2"]
    novel[:,1] = ["unseen", "common", "middle", "rare"]
    novel[:,2] = ["group-new", "group-2", "group-8", "aaa"]
    assert np.isfinite(mixed_model.predict(novel)).all()
    mixed_model.save(tmp_path/"mixed.ffm")
    restored = load(tmp_path/"mixed.ffm")
    assert np.array_equal(restored.predict(novel), mixed_model.predict(novel))
    assert restored.feature_names_in_ == mixed_model.feature_names_in_ and restored.oob_prediction_ is None
    assert restored.max_features == "capped_sqrt"
    mixed_frame.iloc[:25].to_csv(tmp_path/"mixed.csv", index=False)
    restored.predict_file(tmp_path/"mixed.csv", tmp_path/"mixed-predictions.csv", batch_size=7)
    assert np.allclose(pd.read_csv(tmp_path/"mixed-predictions.csv").prediction, mixed_model.predict(mixed_frame.iloc[:25]))
    mixed_explanation = mixed_model.explain(novel)
    assert mixed_explanation.values[0,0] == 10.5
    assert mixed_explanation.values[0,1] == "unseen" and isinstance(mixed_explanation.values[0,3], int)
    assert np.allclose(mixed_explanation.prediction,
        mixed_explanation.bias+mixed_explanation.contributions.sum(axis=1), atol=1e-4)
    assert len(mixed_model.tree_node_counts_) == mixed_model.n_trees_
    assert np.array_equal(mixed_model.tree_node_counts_, 2*mixed_model.tree_leaf_counts_-1)
    assert (mixed_model.tree_depths_ > 0).all()
    mixed_importance = mixed_model.permutation_importance(mixed, mixed_y, n_repeats=1, n_samples=100)
    assert mixed_importance.values.shape == (mixed.shape[1],)
    numeric_pdp = mixed_model.partial_dependence(mixed, "x0", grid_points=6, n_samples=30)
    category_pdp = mixed_model.partial_dependence(mixed, "x1", grid_points=6, n_samples=30)
    assert np.issubdtype(numeric_pdp.grids[0].dtype, np.integer)
    assert category_pdp.grids[0].tolist() == ["common", "middle", "rare"]
    bad_missing = novel.copy()
    bad_missing[0,1] = ""
    with pytest.raises(ValueError, match="had none during training"): mixed_model.predict(bad_missing)
    bad_numeric = novel.copy()
    bad_numeric[0,0] = "not-a-number"
    with pytest.raises(ValueError, match="was numeric during training"): mixed_model.predict(bad_numeric)

    dated = pd.DataFrame({"eventDate":["2023-12-31 23:30:15", "2024-01-01 00:00:00", "2024-02-29 12:05:09", "2024-04-01 08:15:30",
        "2024-05-01 08:15:30", "2024-06-01 08:15:30"]*60, "signal":np.arange(360)})
    dated_y = dated.signal+pd.to_datetime(dated.eventDate).dt.month
    dated_model = FastForest(n_trees=12, seed=42, max_features=.75).fit(dated, dated_y)
    assert dated_model.date_columns is None and dated_model.date_columns_ == {'eventDate': '%Y-%m-%d %H:%M:%S'}
    assert dated_model.feature_names_in_[:3] == ("signal", "eventYear", "eventMonth")
    assert dated_model.feature_names_in_[-4:] == ("eventHour", "eventMinute", "eventSecond", "eventElapsed")
    assert len(dated_model.feature_names_in_) == 17 and np.isfinite(dated_model.predict(dated.iloc[:4])).all()
    dated_derived = FastForest(n_trees=4, seed=42, target_statistics=True, frequency=True,
        min_rows_per_level=1, min_stat_agreement=0).fit(dated.iloc[1:], dated_y.iloc[1:])
    assert {"eventMonth_stat", "eventMonth_count"}.issubset(dated_derived._encoder.encoded_names)
    assert dated_derived.get_params()["target_statistics"] is True
    displayed = dated_model._encoder.display(dated.iloc[:1])
    assert displayed[0,1:5].tolist() == [2023, 12, 52, 31]
    malformed = dated.iloc[:2].copy()
    malformed.loc[malformed.index[0], "eventDate"] = "not-a-date"
    assert np.isfinite(dated_model.predict(malformed)).all()
    categorical_dated = dated.copy()
    categorical_dated.loc[categorical_dated.index[0], "eventDate"] = "not-a-date"
    categorical_dated = categorical_dated.astype({"eventDate":"category"})
    categorical_model = FastForest(n_trees=12, seed=42, max_features=.75,
        date_columns={'eventDate': '%Y-%m-%d %H:%M:%S'}).fit(categorical_dated, dated_y)
    assert np.isfinite(categorical_model.predict(categorical_dated.iloc[:4])).all()
    assert categorical_model.drop_column_importance(categorical_dated, dated_y).names == ("signal", "eventDate")
    dated_model.save(tmp_path/"dated.ffm")
    loaded_dated = load(tmp_path/"dated.ffm")
    assert loaded_dated.date_columns_ == dated_model.date_columns_
    assert np.array_equal(loaded_dated.predict(dated.iloc[:8]), dated_model.predict(dated.iloc[:8]))
    compact = pd.DataFrame({"compactDate":[20240113,20240229,20241231,20250816]*20,
        "dayDate":["13/01/2024","29/02/2024","31/12/2024","16/08/2025"]*20, "signal":np.arange(80)})
    compact_model = FastForest(n_trees=4, seed=42).fit(compact, compact.signal)
    assert compact_model.date_columns_ == {"compactDate":"%Y%m%d", "dayDate":"%d/%m/%Y"}
    assert set(compact_model.partial_dependence(compact, "compactDate", grid_points=3).grids[0]) <= set(compact.compactDate)
    FastForest(n_trees=2, date_columns=dated_model.date_columns_).fit(dated.assign(eventDate=""), dated_y).save(tmp_path/"empty-date.ffm")
    # Colliding date-part names disambiguate, explicit date_columns={} round-trips, and missing_values={col: None} works in explain/PDP.
    collide_df = pd.DataFrame(dict(Date=["2024-01-01","2024-02-02","2024-03-03","2024-04-04"]*10, Year=np.arange(40), x=np.arange(40.)))
    collide_m = FastForest(n_trees=4, seed=42).fit(collide_df, collide_df.x)
    assert "Year" in collide_m.feature_names_in_ and "Date_Year" in collide_m.feature_names_in_
    no_dates_m = FastForest(n_trees=2, seed=42, date_columns={}).fit(dated, dated_y)
    no_dates_m.save(tmp_path/"nodates.ffm")
    assert load(tmp_path/"nodates.ffm").date_columns == {}
    null_mk = pd.DataFrame({"a":["", "1", "2", "3"]*10, "b":np.arange(40.)})
    null_m = FastForest(n_trees=4, seed=42, missing_values={"a":None}).fit(null_mk, null_mk.b)
    assert null_m.explain(null_mk.iloc[:4]).values[0,0] is None and null_m.partial_dependence(null_mk, "a").grids[0].tolist() == [1, 2, 3]
    cli_csv,cli_ffm = tmp_path/"cli_params.csv",tmp_path/"cli_params.ffm"
    dated.iloc[:40].assign(y=dated_y.iloc[:40]).to_csv(cli_csv, index=False)
    subprocess.run(["fastforest", "fit", str(cli_csv), "--task", "regression", "--target", "y", "--n-trees", "4", "--min-node-size", "12",
        "--bootstrap-fraction", "0.7", "--allow-new-missing", "--date-column", "none", "-o", str(cli_ffm)], check=True)
    cli_loaded = load(cli_ffm)
    assert cli_loaded.allow_new_missing and cli_loaded.min_node_size == 12 and cli_loaded.bootstrap_fraction == 0.7 and cli_loaded.date_columns == {}

def test_bounded_pool_defaults_story(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.random((8_000, 6), dtype=np.float32)
    y = 5*X[:,0] - 3*X[:,1] + X[:,5]
    model = FastForest(n_trees=8, min_node_size=16, seed=42).fit(X, y)
    assert model.max_features == "capped_sqrt"
    assert np.array_equal(model.predict(X[:10]), FastForest(n_trees=8, min_node_size=16, max_features=.9, seed=42).fit(X, y).predict(X[:10]))

    fixed = FastForest(n_trees=8, min_node_size=16, max_features="sqrt", seed=42).fit(X, y)
    assert fixed.get_params()["max_features"] == "sqrt"

    custom = forest_suite(model, dict(min_node_size=iter([16, 4, 16, 4, 8])))
    assert [params['min_node_size'] for _,params in custom] == [16, 4, 8]
    suite = forest_suite(FastForest(seed=42))
    report = screen(FastForest(seed=42), X[:600], y[:600], suite, trees=8)
    assert report.task == "regression" and report.trees == 8 and len(report.results) == len(suite)
    assert report.results[0].label == "defaults" and report.results[0].oob_loss > report.results[0].train_loss > 0
    assert all(0 < result.coverage <= 1 and result.nodes_mean >= result.leaves_mean for result in report.results)
    with pytest.raises(RuntimeError, match="no OOB predictions"): screen(model, X[:1], y[:1], suite[:1])
    categorical = np.column_stack([np.arange(600)%10, X[:600,1]])
    statistic = FastForest(seed=42, target_statistics=True)
    stat_suite = forest_suite(statistic)[:1]
    first = screen(statistic, categorical, y[:600], stat_suite, trees=8, seed=123).results[0]
    again = screen(statistic, categorical, y[:600], stat_suite, trees=8, seed=123).results[0]
    assert first.oob_loss == again.oob_loss and first.train_loss == again.train_loss
    calibrated = validate(FastForest(seed=42), X[:500], y[:500], X[500:600], y[500:600], suite[:2])
    assert len(calibrated.results) == 2 and all(result.trees >= 32 for result in calibrated.results)
    assert all(result.validation_loss > 0 and result.train_loss > 0 for result in calibrated.results)
    assert all(result.fit_seconds > 0 and result.predict_seconds > 0 for result in calibrated.results)

    classifier = FastForestClassifier(n_trees=2, seed=42)
    classification_suite = [("defaults", classifier.get_params())]
    with pytest.raises(ValueError, match="unseen class.*new"):
        validate(classifier, X[:20], np.where(y[:20] > 0,"high","low"), X[20:22], ["high","new"], classification_suite)
    unseen = validate(classifier, X[:20], np.where(y[:20] > 0,"high","low"), X[20:22], ["high","new"],
        classification_suite, allow_unseen_classes=True)
    assert np.isfinite(unseen.results[0].validation_loss)
    from fastforest.core import _sample_indices
    n_ord = 1_500
    rare = sorted(set(_sample_indices(n_ord, 252, 42, 2).tolist()) - set(_sample_indices(n_ord, 1_000, 42, 1).tolist()))
    ord_lvl = np.arange(n_ord)%10
    ord_X = pd.DataFrame(dict(time=np.arange(n_ord), lvl=[f"g{v}" for v in ord_lvl], x=rng.random(n_ord).astype(np.float32)))
    ord_y = (ord_lvl >= 5).astype(np.int64)
    ord_y[rare[:20]] = 2
    ord_kw = dict(n_trees=4, bootstrap_max=100, order="time", min_rows_per_level=2, min_stat_agreement=.85, seed=42)
    ord_clf,ord_norep = FastForestClassifier(**ord_kw).fit(ord_X, ord_y),FastForestClassifier(replacement=False, **ord_kw).fit(ord_X, ord_y)
    vx,vy = ord_X.iloc[:40],ord_y[:40]
    ord_val = validate(ord_clf, ord_X, ord_y, vx, vy, [("defaults", ord_clf.get_params()), ("norep", ord_norep.get_params())], seed=42, trees=4)
    pool_stub = SimpleNamespace(classes=ord_clf.classes_, multilabel=False)
    assert ord_clf.n_classes_ == 3 and "lvl_stat" in ord_clf._encoder.encoded_names
    assert [r.validation_loss for r in ord_val.results] == [_prediction_loss(pool_stub, m.predict_proba(vx), vy) for m in (ord_clf, ord_norep)]

    large_X = rng.random((10_000, 2), dtype=np.float32)
    bounded = FastForest(n_trees=2, bootstrap_max=100, seed=42, oob=True).fit(large_X, large_X[:,0])
    assert bounded.column_info_[0].cardinality == 126 # ceil(.63*2*100)
    bounded.save(tmp_path/"bounded.ffm")
    restored_bounded = load(tmp_path/"bounded.ffm")
    assert restored_bounded.column_info_[0].cardinality == 126 and np.array_equal(restored_bounded.predict(large_X[:20]), bounded.predict(large_X[:20]))
    assert len(bounded.oob_indices_) == len(bounded.oob_counts_) == 100
    assert len(np.unique(bounded.oob_indices_)) == 100 and bounded.oob_indices_.max() < len(large_X)
    untracked = FastForest(n_trees=2, bootstrap_max=100, seed=42).fit(large_X, large_X[:,0])
    assert np.array_equal(untracked.predict(large_X[:20]), bounded.predict(large_X[:20]))

    sized = AutoForest(bootstrap_max=100, seed=42).fit(X[:600], y[:600])
    assert 32 <= sized.n_trees_ <= 64 and sized.tree_history_ == () and sized.oob_prediction_ is None and sized.min_improvement == .01
    assert list(sized.sizing_["feature_losses"]) == [1.]
    sized_stat = AutoForest(bootstrap_max=100, seed=42, target_statistics=True, min_rows_per_level=1).fit(categorical, y[:600])
    assert np.isfinite(sized_stat.predict(categorical[:10])).all()
    leveled_small = 3.*(np.arange(600)%10)+X[:600,1]
    assert AutoForest(bootstrap_max=2000, seed=42, min_rows_per_level=1).fit(categorical, leveled_small).sizing_["active"] is False
    big_cat = np.column_stack([np.arange(2_500)%10, X[:2_500,1]])
    leveled = 3.*(np.arange(2_500)%10)+X[:2_500,1]
    screened = AutoForest(bootstrap_max=2000, seed=42, min_rows_per_level=1).fit(big_cat, leveled)
    assert screened.sizing_["active"] is True and screened.sizing_["threshold"] == 3600
    assert len(screened.sizing_["stats_losses"]) == 2 and screened.sizing_["bootstrap_losses"] == {}
    assert screened.target_statistics is True
    boundary = AutoForest(seed=42, min_node_size=10_000).fit(np.tile(big_cat, (128,1)), np.tile(leveled,128))
    assert boundary.sizing_["stats_losses"] and list(boundary.sizing_["bootstrap_losses"]) == [320_000]
    automatic = AutoForest(autogrow=True, tree_batch_size=8, max_trees=16, min_improvement=.99, bootstrap_max=100, seed=42).fit(X[:600], y[:600])
    assert automatic.n_trees_ == 8 and len(automatic.tree_history_) == 2
    assert automatic.tree_history_[-1]["accepted"] is False and automatic.sizing_["active"] is True
    automatic.save(tmp_path/"auto.ffm")
    assert np.array_equal(load(tmp_path/"auto.ffm").predict(X[:5]), automatic.predict(X[:5]))
    table = pa.table({"time":X[:600,0], "other":X[:600,1]})
    perfect = AutoForest(seed=42, order="time", bootstrap_max=100, autogrow=True).fit(table, np.ones(600))
    assert perfect.n_trees_ == perfect.tree_batch_size
    labels = np.where(y[:600]>np.median(y[:600]), "high", "low")
    auto_classifier = AutoForestClassifier(autogrow=True, tree_batch_size=8, max_trees=16, min_improvement=.99, bootstrap_max=100, seed=42).fit(X[:600], labels)
    assert auto_classifier.n_trees_ == 8 and auto_classifier.predict_proba(X[:4]).shape == (4,2)
    assert list(auto_classifier.sizing_["feature_losses"]) == [.8, 1.]

def test_multiclass_prediction_oob_and_analysis_story(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.random((900, 6), dtype=np.float32)
    class_id = np.select([X[:,0]+X[:,1] > 1.25, X[:,2]-X[:,3] > .15], [0, 1], default=2)
    y = np.asarray(["canopy", "soil", "water"])[class_id]
    model = FastForestClassifier(n_trees=32, min_node_size=6, max_node_samples=120, seed=42, oob=True, max_features=.75).fit(X, y)

    prediction = model.predict(X)
    probabilities = model.predict_proba(X)
    assert model.classes_.tolist() == ["canopy", "soil", "water"]
    assert 1 <= model.prediction_trees_per_batch_ <= model.n_trees
    assert prediction.dtype.kind == "U" and probabilities.dtype == np.float32
    assert prediction.shape == y.shape and probabilities.shape == (len(y), 3)
    assert np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)
    assert np.array_equal(prediction, model.classes_[probabilities.argmax(axis=1)])
    assert np.mean(prediction == y) > .95
    assert model.oob_decision_function_.shape == probabilities.shape
    assert np.array_equal(model.oob_indices_, np.arange(len(y)))
    valid = model.oob_counts_ > 0
    assert valid.mean() > .99 and np.allclose(model.oob_decision_function_[valid].sum(axis=1), 1, atol=1e-5)
    assert model.oob_score_ > .85
    model.save(tmp_path/"classes.ffm")
    restored = load(tmp_path/"classes.ffm")
    assert np.array_equal(restored.classes_, model.classes_)
    assert np.array_equal(restored.predict_proba(X[:20]), probabilities[:20])
    assert np.array_equal(restored.tree_node_counts_, model.tree_node_counts_)
    ids = [0, 2**64-2, 2**64-1]
    for labels in (ids, np.array(ids, dtype=np.uint64), [-2**63-1, 0, 1], pd.Categorical([-1, 2**64-1, 0])):
        with pytest.raises(ValueError, match="signed 64-bit"): FastForestClassifier().fit(X[:3], labels)
    identifiers = FastForestClassifier(n_trees=4, seed=2**64-1).fit(X[:40], np.array(ids, dtype=str)[class_id[:40]])
    identifiers.save(tmp_path/"ids.ffm")
    loaded = load(tmp_path/"ids.ffm")
    assert loaded.seed == 2**64-1 and loaded.classes_.tolist() == list(map(str, ids))
    assert np.array_equal(loaded.predict(X[:10]), identifiers.predict(X[:10]))
    pd.DataFrame(X[:25], columns=[f"x{i}" for i in range(X.shape[1])]).to_csv(tmp_path/"classes.csv", index=False)
    restored.predict_file(tmp_path/"classes.csv", tmp_path/"class-probabilities.csv", batch_size=9, proba=True)
    assert np.allclose(pd.read_csv(tmp_path/"class-probabilities.csv"), probabilities[:25], atol=1e-6)
    assert np.isclose(model.feature_importances_.sum(), 1)
    assert model.permutation_importance(X, y, n_repeats=1, n_samples=300).values[:4].max() > 0
    for bad_X,bad_y in ((X, y), (X[class_id < 2], class_id[class_id < 2])):
        with pytest.raises(ValueError, match="binary or multi-label"):
            model.permutation_importance(bad_X, bad_y, n_repeats=1, n_samples=100, metric="average_precision")
    bin_str = np.where(class_id[:60] == 0, "a", "b")
    with pytest.raises(ValueError, match="binary or multi-label"):
        FastForestClassifier(n_trees=4, seed=42).fit(X[:60], bin_str).permutation_importance(X[:60], bin_str, n_repeats=1, metric="average_precision")
    assert model.drop_column_importance(X, y, features=["x0"]).values[0] > 0
    mc_pdp = model.partial_dependence(X, "x0", target="canopy", grid_points=6, n_samples=80)
    assert mc_pdp.average.shape == (6,) and mc_pdp.average[-1] > mc_pdp.average[0] and np.all((mc_pdp.average >= 0) & (mc_pdp.average <= 1))
    assert model.permutation_importance(X, y, n_repeats=1, n_samples=200, metric="average_precision", target="canopy").values[:2].max() > 0
    with pytest.raises(ValueError, match="target is required"): model.partial_dependence(X, "x0", grid_points=4, n_samples=40)
    again = FastForestClassifier(n_trees=32, min_node_size=6, max_node_samples=120, seed=42, oob=True, max_features=.75).fit(X, y)
    assert np.array_equal(probabilities, again.predict_proba(X))

    missing_X = X.copy()
    missing_X[::9,0] = np.nan
    missing_model = FastForestClassifier(n_trees=8, seed=42, missing_values={0:np.nan}).fit(missing_X, y)
    assert missing_model.n_features_in_ == X.shape[1] and missing_model.predict(missing_X[:20]).shape == (20,)
    missing_signal = np.arange(600, dtype=np.float32).reshape(-1, 1)
    missing_labels = np.where(np.arange(600) < 100, "missing", "observed")
    missing_signal[:100] = np.nan
    missing_classifier = FastForestClassifier(n_trees=8, seed=42, missing_values={0:np.nan}).fit(missing_signal, missing_labels)
    assert missing_classifier.predict([[np.nan], [500]]).tolist() == ["missing", "observed"]
    unseen_missing = X[:2].copy()
    unseen_missing[0,1] = np.nan
    permissive = FastForestClassifier(n_trees=8, seed=42, missing_values={1:np.nan}, allow_new_missing=True).fit(X, y)
    assert permissive.predict(unseen_missing).shape == (2,)

    category = np.arange(len(X))%3
    grouped_X = np.column_stack([X[:,:2], np.eye(3, dtype=np.float32)[category]])
    grouped_y = np.asarray(["red", "green", "blue"])[category]
    bundled = FastForestClassifier(n_trees=16, seed=42, max_features=.75).fit(grouped_X, grouped_y)
    assert bundled.feature_names_in_ == ("x0", "x1", "x") and bundled.n_features_in_ == 3
    assert bundled.column_info_[-1].members == ("x2", "x3", "x4")
    assert bundled.column_info_[-1].kind == "lexical" and bundled.column_info_[-1].cardinality == 4
    assert bundled.feature_importances_.shape == (3,) and np.mean(bundled.predict(grouped_X) == grouped_y) > .99
    assert bundled._encoder.display(grouped_X[:3])[:,-1].tolist() == ["x2", "x3", "x4"]
    str_bundle = pd.DataFrame({f"s_{i}":np.where(category == i, "1", "0") for i in range(3)})
    assert FastForest(n_trees=4, seed=42).fit(str_bundle, category.astype(np.float32))._encoder.display(str_bundle.iloc[:3])[:,0].tolist() == ["s_0", "s_1", "s_2"]
    assert drop_column_importance(bundled, grouped_X, grouped_y).names == bundled.feature_names_in_
    assert bundled.partial_dependence(grouped_X, "x", target="red", n_samples=60).grids[0].tolist() == ["(none)", "x2", "x3", "x4"]
    bundled_regression = FastForest(n_trees=8, seed=42).fit(grouped_X, category.astype(np.float32))
    assert bundled_regression.partial_dependence(grouped_X, "x").grids[0].tolist() == ["(none)", "x2", "x3", "x4"]
    bundled.save(tmp_path/"bundled.ffm")
    restored_bundle = load(tmp_path/"bundled.ffm")
    assert restored_bundle.column_info_[-1].members == bundled.column_info_[-1].members
    assert np.array_equal(restored_bundle.predict(grouped_X[:20]), bundled.predict(grouped_X[:20]))
    sparse = grouped_X[:2].copy()
    sparse[:,2:] = 0
    sparse[1,2:] = 1
    assert bundled.predict(sparse).shape == (2,)

    sparse_flags = np.zeros((900, 2), dtype=np.float32)
    sparse_flags[:90,0],sparse_flags[90:180,1] = 1,1
    sparse_model = FastForestClassifier(n_trees=8, seed=42).fit(sparse_flags, np.arange(900)%2)
    assert sparse_model.feature_names_in_ == ("x0", "x1")

    large_X = rng.random((8_000, 4), dtype=np.float32)
    large_y = np.where(large_X[:,0]+large_X[:,1] > 1, "high", "low")
    defaulted = FastForestClassifier(n_trees=8, min_node_size=12, seed=42).fit(large_X, large_y)
    assert defaulted.max_features == "capped_sqrt" and defaulted.replacement_
    assert np.array_equal(defaulted.predict_proba(large_X[:10]),
        FastForestClassifier(n_trees=8, min_node_size=12, max_features=.6, seed=42).fit(large_X, large_y).predict_proba(large_X[:10]))
    assert np.allclose(defaulted.partial_dependence(large_X, "x0", grid_points=5, n_samples=60).average,
        defaulted.partial_dependence(large_X, "x0", target=defaulted.classes_[1], grid_points=5, n_samples=60).average)

def test_multilabel_classification_and_bundle_safety_story(tmp_path):
    rng = np.random.default_rng(42)
    n = 600
    X = pd.DataFrame(dict(a=rng.random(n).astype(np.float32), b=rng.random(n).astype(np.float32),
        c=rng.random(n).astype(np.float32), cat=[f"g{i%10}" for i in range(n)]))
    cat_id = np.arange(n)%10
    Y = pd.DataFrame(dict(primary=((X.a > .5) | (cat_id >= 7)).astype(np.uint8), aux_a=(X.b > .4).astype(np.uint8),
        aux_b=((X.a + X.b > 1.0) & (X.c > .2)).astype(np.uint8), rare=(X.c > .92).astype(np.uint8), const_zero=np.zeros(n, dtype=np.uint8)))
    model = FastForestClassifier(n_trees=24, min_node_size=6, max_node_samples=120, seed=42, oob=True,
        min_rows_per_level=1, min_stat_agreement=.5).fit(X, Y)
    assert model.multilabel_ and model.classes_.tolist() == list(Y.columns) and model.n_classes_ == 5
    assert "cat_stat" in model._encoder.encoded_names # multi-label ClassProfiles statistic passes gate
    c8 = np.arange(n)%8
    cat8,l0,l2 = pd.DataFrame(dict(cat=[f"g{i}" for i in c8])), (c8 >= 4).astype(np.uint8), (c8%2).astype(np.uint8)
    rank1 = FastForestClassifier(n_trees=4, seed=42, stat_components=2, min_rows_per_level=1, min_stat_agreement=0).fit(cat8, np.column_stack([l0, l0, 1-l0]))
    assert list(rank1._encoder.encoded_names) == ["cat", "cat_stat"] # rank-deficient targets skip collapsed stat components
    dup_orth = FastForestClassifier(n_trees=4, seed=42, stat_components=3, min_rows_per_level=1, min_stat_agreement=0).fit(cat8, np.column_stack([l0, l0, l2]))
    assert list(dup_orth._encoder.encoded_names) == ["cat", "cat_stat", "cat_stat2"]
    proj = dup_orth._encoder.transform(cat8)
    assert abs(np.corrcoef(proj[:,1], proj[:,2])[0,1]) < 1e-6 and abs(np.corrcoef(proj[:,2], l2)[0,1]) > .99
    proba = model.predict_proba(X)
    pred = model.predict(X)
    assert proba.dtype == np.float32 and proba.shape == (n, 5) and np.all((proba >= 0) & (proba <= 1))
    assert pred.dtype == np.uint8 and pred.shape == (n, 5) and np.array_equal(pred, (proba >= .5).astype(np.uint8))
    assert np.all(proba[:,4] == 0) and np.mean(pred == Y.to_numpy()) > .90
    assert model.oob_decision_function_.shape == (n, 5) and model.oob_score_ > .80
    assert np.array_equal(proba, FastForestClassifier(n_trees=24, min_node_size=6, max_node_samples=120, seed=42, oob=True,
        min_rows_per_level=1, min_stat_agreement=.5).fit(X, Y).predict_proba(X))
    # Arrow table and integer multi-label targets work directly, and alternative split strategies produce valid probabilities.
    arrow_ml = FastForestClassifier(n_trees=8, seed=42).fit(X, pa.Table.from_pandas(Y.astype(np.int64), preserve_index=False))
    assert arrow_ml.classes_.tolist() == list(Y.columns) and arrow_ml.predict_proba(X[:4]).shape == (4, 5)
    for strategy in ("entropy_unweighted", "gaussian_node_std"):
        alt = FastForestClassifier(n_trees=8, seed=42, max_labels=3, multilabel_split=strategy).fit(X, Y)
        alt_p = alt.predict_proba(X[:8])
        assert alt_p.shape == (8, 5) and np.all((alt_p >= 0) & (alt_p <= 1))

    # Boolean targets are accepted and predict uint8 0/1 across save/load, matching predict_file CSV + Arrow outputs.
    bool_model = FastForestClassifier(n_trees=12, seed=42, max_labels=3).fit(X, Y.astype(bool))
    assert bool_model.predict(X[:10]).dtype == np.uint8
    bool_model.save(tmp_path/"ml.ffm")
    restored = load(tmp_path/"ml.ffm")
    assert restored.multilabel_ and restored.classes_.tolist() == list(Y.columns)
    assert restored.predict(X[:10]).dtype == np.uint8 and np.array_equal(restored.predict_proba(X[:20]), bool_model.predict_proba(X[:20]))
    X.iloc[:20].to_csv(tmp_path/"ml.csv", index=False)
    restored.predict_file(tmp_path/"ml.csv", tmp_path/"ml_proba.csv", batch_size=7, proba=True)
    restored.predict_file(tmp_path/"ml.csv", tmp_path/"ml_pred.csv", batch_size=7, proba=False)
    restored.predict_file(tmp_path/"ml.csv", tmp_path/"ml_pred.arrow", batch_size=7, proba=False)
    assert np.allclose(pd.read_csv(tmp_path/"ml_proba.csv"), bool_model.predict_proba(X.iloc[:20]), atol=1e-6)
    assert np.array_equal(pd.read_csv(tmp_path/"ml_pred.csv").to_numpy(), bool_model.predict(X.iloc[:20]))
    assert pa.ipc.open_file(tmp_path/"ml_pred.arrow").read_all().num_rows == 20

    # label_weights steers split choice (and zero-weight labels still get calibrated leaf probabilities without steering splits).
    weighted = FastForestClassifier(n_trees=16, seed=42, label_weights=dict(primary=10., aux_b=0., rare=0., const_zero=0.)).fit(X, Y)
    only_b = FastForestClassifier(n_trees=16, seed=42, label_weights=dict(primary=0., aux_a=10., aux_b=0., rare=0., const_zero=0.)).fit(X, Y)
    assert weighted.predict_proba(X[:5]).shape == (5, 5)
    assert only_b.feature_importances_[1] > .8 and weighted.feature_importances_[0] > only_b.feature_importances_[0]
    assert model.permutation_importance(X, Y, n_repeats=1, n_samples=200).values.shape == (4,)
    assert model.permutation_importance(X, Y, n_repeats=1, n_samples=200, target="aux_a").sorted().names[0] == "b"
    drop_primary = model.drop_column_importance(X, Y, features=["a", "b"], target="primary")
    assert drop_primary.values[0] > drop_primary.values[1]
    reordered_Y = Y[["aux_a", "primary", "aux_b", "rare", "const_zero"]]
    for bad_Y in (reordered_Y, pa.Table.from_pandas(reordered_Y, preserve_index=False)):
        with pytest.raises(ValueError, match="target columns must match training labels"): model.permutation_importance(X, bad_Y, n_repeats=1, n_samples=50)
        with pytest.raises(ValueError, match="target columns must match training labels"): model.drop_column_importance(X, bad_Y, features=["a"])
    # Named outputs in multi-label partial dependence (1D + 2D) and label-free prediction importance.
    ml_pdp = model.partial_dependence(X, "a", target="primary", grid_points=6, n_samples=100)
    assert ml_pdp.average.shape == (6,) and ml_pdp.average[-1] > ml_pdp.average[0] and np.all((ml_pdp.average >= 0) & (ml_pdp.average <= 1))
    ml_surf = model.partial_dependence(X, ["a", "b"], target="aux_b", grid_points=4, n_samples=80)
    assert ml_surf.average.shape == (4, 4) and ml_surf.individual is None and ml_surf.average[-1,-1] > ml_surf.average[0,0]
    with pytest.raises(ValueError, match="target is required"): model.partial_dependence(X, "a", grid_points=4, n_samples=40)
    with pytest.raises(ValueError, match="unknown target"): model.partial_dependence(X, "a", target="nope", grid_points=4, n_samples=40)
    pred_imp = model.prediction_importance(X, n_repeats=2, n_samples=200)
    assert pred_imp.values.shape == (4, 5) and pred_imp.targets == tuple(Y.columns) and np.isnan(pred_imp.baseline)
    assert pred_imp["primary"].sorted().names[0] == "a" and pred_imp["aux_a"].sorted().names[0] == "b"
    assert pred_imp.sorted(target="rare").names[0] == "c" and np.allclose(pred_imp["const_zero"].values, 0)
    assert model.prediction_importance(X, n_repeats=2, n_samples=200, target="aux_a").values.shape == (4,)
    grp_pred = model.prediction_importance(X, features=dict(ab=["a", "b"], c="c"), n_repeats=2, n_samples=200)
    assert grp_pred.names == ("ab", "c") and grp_pred["aux_b"].values[0] > grp_pred["aux_b"].values[1]
    with pytest.raises(ValueError, match="select a target"): pred_imp.sorted()
    weighted.save(tmp_path/"weighted.ffm") # dict label_weights does not break portable .ffm metadata
    assert np.array_equal(load(tmp_path/"weighted.ffm").predict_proba(X[:10]), weighted.predict_proba(X[:10]))

    # max_cuts round-trips through .ffm; AutoForestClassifier, autogrow, screen, and validate work on multi-label targets.
    cut_ml = FastForestClassifier(n_trees=8, max_node_samples=120, max_cuts=15, seed=42).fit(X, Y)
    cut_ml.save(tmp_path/"cut.ffm")
    loaded_cut = load(tmp_path/"cut.ffm")
    assert loaded_cut.max_cuts == 15 and np.array_equal(loaded_cut.predict_proba(X[:20]), cut_ml.predict_proba(X[:20]))
    auto_ml = AutoForestClassifier(autogrow=True, tree_batch_size=8, max_trees=16, min_improvement=.99, seed=42,
        label_weights={"primary":5.}).fit(X, Y)
    assert auto_ml.multilabel_ and auto_ml.n_trees_ == 8 and auto_ml.predict_proba(X[:4]).shape == (4, 5)
    suite = [("defaults", weighted.get_params())]
    ml_screen = screen(weighted, X, Y, suite, trees=4)
    assert ml_screen.task == "multilabel" and np.isfinite(ml_screen.results[0].oob_loss)
    with pytest.raises(ValueError, match="single-target classification"):
        screen(weighted, X, Y, [("cwp", weighted.get_params() | {"class_weight_power": .25})], trees=2)
    assert np.isfinite(validate(weighted, X[:450], Y[:450], X[450:], Y[450:], suite, trees=4).results[0].validation_loss)

    # Sampled evidence bundling prevents rare flags from hijacking a 100%-active one-hot group.
    big_n = 15_000
    g = np.arange(big_n)%2
    rare_clash = np.zeros(big_n, dtype=np.float32)
    rare_clash[[0, 1, 2]] = 1 # clashes with both g==0 and g==1 in full pool, rare enough to often miss 10k conflicts
    bundle_df = pd.DataFrame(dict(grp_0=(g == 0).astype(np.float32), grp_1=(g == 1).astype(np.float32), rare=rare_clash,
        sig=np.linspace(0, 1, big_n, dtype=np.float32)))
    bundle_clf = FastForestClassifier(n_trees=4, seed=42).fit(bundle_df, g)
    bundles = {info.name:set(info.members) for info in bundle_clf.column_info_ if info.members}
    assert bundles == {"grp":{"grp_0", "grp_1"}}
    # Balanced 10-level one-hot group at 1,000 rows bundles cleanly via two-pass sampled evidence.
    cat10 = np.arange(1_000)%10
    oh10 = pd.DataFrame({f"oh_{i}":(cat10 == i).astype(np.float32) for i in range(10)} | {"sig":np.linspace(0, 1, 1_000, dtype=np.float32)})
    oh_clf = FastForestClassifier(n_trees=4, seed=42).fit(oh10, (cat10 >= 5).astype(np.uint8))
    assert {info.name:set(info.members) for info in oh_clf.column_info_ if info.members} == {"oh":{f"oh_{i}" for i in range(10)}}

@pytest.mark.parametrize("allow_unseen", [False, True])
def test_missing_validation_class(allow_unseen):
    X = np.arange(4)[:, None]
    with pytest.raises(ValueError, match="class labels cannot be missing"):
        validate(FastForestClassifier(), X, [0,1,0,1], X, [0,1,None,1], allow_unseen_classes=allow_unseen)

def test_validation_errors():
    for command in ("fastforest", "viewcsv"):
        executable = Path(shutil.which(command))
        assert b"\0" in executable.read_bytes()[:1024]
        result = subprocess.run([command, "--help"], capture_output=True, text=True)
        assert result.returncode == 0 and "Usage:" in result.stdout

    X,y = np.ones((4, 2)),np.ones(4)
    def check(call, message):
        with pytest.raises((TypeError, ValueError, RuntimeError), match=message): call()
    check(lambda: FastForest().fit(X[:, 0], y), "X must be a two-dimensional array")
    check(lambda: FastForest().fit(X, y[:, None]), "y must be a one-dimensional array")
    check(lambda: FastForestClassifier().fit(X, ["one"]*4), "at least two classes")
    check(lambda: FastForestClassifier().fit(X, ["one", "two", None, "two"]), "cannot be missing")
    check(lambda: FastForestClassifier().fit(X, [1, 2, np.nan, 2]), "cannot be missing")
    check(lambda: FastForestClassifier().fit(X, np.zeros((4, 2))), "at least one non-constant label")
    check(lambda: FastForestClassifier().fit(X, np.array([[0, 2], [1, 0], [0, 1], [1, 0]])), "binary")
    check(lambda: FastForestClassifier().fit(X, np.array([[0., np.nan], [1., 0.], [0., 1.], [1., 0.]])), "cannot be missing")
    check(lambda: FastForestClassifier().fit(X, np.zeros((4, 0))), "at least one label")
    check(lambda: FastForestClassifier(max_labels=0).fit(X, np.array([[0, 1], [1, 0], [0, 1], [1, 0]])), "max_labels must be greater than zero")
    check(lambda: FastForest(max_cuts=0).fit(X, y), "max_cuts must be greater than zero")
    check(lambda: FastForestClassifier(multilabel_split="bogus").fit(X, np.array([[0, 1], [1, 0], [0, 1], [1, 0]])), "multilabel_split")
    check(lambda: FastForestClassifier(class_weight_power=.25).fit(X, np.array([[0, 1], [1, 0], [0, 1], [1, 0]])), "single-target classification")
    check(lambda: FastForestClassifier(max_labels=2).fit(X, [0, 1, 0, 1]), "multi-label classification")
    check(lambda: FastForestClassifier().fit(X, np.array([[0, -1], [1, 0], [0, 1], [1, 0]])), "binary")
    check(lambda: FastForestClassifier(label_weights=[1., -1.]).fit(X, np.array([[0, 1], [1, 0], [0, 1], [1, 0]])), "non-negative")
    check(lambda: FastForestClassifier(label_weights=[0., 0.]).fit(X, np.array([[0, 1], [1, 0], [0, 1], [1, 0]])), "positive weight")
    check(lambda: FastForestClassifier(label_weights={"nope":1.}).fit(X, pd.DataFrame({"a":[0,1,0,1], "b":[1,0,1,0]})), "unknown label_weights")
    check(lambda: FastForestClassifier(label_weights=[1.]).fit(X, [0, 1, 0, 1]), "requires multi-label")
    check(lambda: FastForest().fit(X, y[:-1]), "X has 4 rows but y has 3 values")
    check(lambda: FastForest().fit(np.array([[1, np.nan]]), [1]), "non-finite numeric value")
    check(lambda: FastForest(bootstrap_max=0).fit(X, y), "bootstrap_max must be greater than zero")
    check(lambda: FastForest(bootstrap_fraction=1.1, replacement=False).fit(X, y), "cannot exceed 1 without replacement")
    assert FastForest(bootstrap_fraction=1.1, replacement=True).fit(X, y).predict(X).shape == y.shape
    check(lambda: FastForest(max_features=0).fit(X, y), "max_features must be")
    check(lambda: FastForest(max_features="all").fit(X, y), "max_features must be")
    check(lambda: FastForest(cutoff_divisor=np.nan).fit(X, y), "cutoff_divisor must be finite and greater than zero")
    for kwargs,name in [
        ({"min_rows_per_level":0}, "min_rows_per_level"),
        ({"min_stat_agreement":1.1}, "min_stat_agreement"),
    ]: check(lambda kwargs=kwargs: FastForest(target_statistics=True, **kwargs).fit(X, y), name)
    check(lambda: FastForest().predict(X), "must be fitted")
    check(lambda: FastForest().explain(X), "must be fitted")

def test_pairwise_observed_feature_relations():
    # Shared missingness must not manufacture spurious positive Spearman correlation; pairwise counts are exposed.
    shared_a = np.concatenate([np.full(80, np.nan), np.arange(20, dtype=np.float64)])
    shared_b = np.concatenate([np.full(80, np.nan), np.arange(19, -1, -1, dtype=np.float64)])
    partial = np.concatenate([np.arange(90, dtype=np.float64), np.full(10, np.nan)])
    shared_df = pd.DataFrame(dict(a=shared_a, b=shared_b, complete=np.arange(100, dtype=np.float64),
        partial=partial, cat=pd.Categorical([None if i < 10 else f"c{i%3}" for i in range(100)]),
        flag=np.arange(100)%2 == 0, all_null=pd.Series([None]*100, dtype=object)))
    shared_rel = feature_relations(shared_df)
    assert shared_rel.correlation[0,1] < -.99 and shared_rel.counts[0,1] == 20 and shared_rel.counts[0,2] == 20
    assert shared_rel.correlation[0,3] > .99 and shared_rel.counts[0,3] == 10 and shared_rel.counts[2,4] == 90
    assert shared_rel.counts[2,5] == 100 and shared_rel.counts[0,6] == 0
    assert np.isnan(shared_rel.correlation[0,6]) and shared_rel.correlation[6,6] == 1. and len(shared_rel.groups()) >= 1
    sv_tbl = pa.table(dict(sv=pa.array([None if i < 10 else f"s{i%4}" for i in range(100)], type=pa.string_view()), n=np.arange(100, dtype=np.float64)))
    assert feature_relations(sv_tbl).counts[0,1] == 90
