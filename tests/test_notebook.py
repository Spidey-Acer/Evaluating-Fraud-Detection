import json
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
LOCAL_DATA = ROOT / "data" / "creditcard.arff"


@pytest.fixture(scope="module")
def notebook():
    document = json.loads((ROOT / "EvaluatingFraudDetection.ipynb").read_text(encoding="utf-8"))
    tags = {"setup", "data-functions", "model-functions", "metric-functions"}
    namespace = {}
    for cell in document["cells"]:
        if tags.intersection(cell["metadata"].get("tags", [])):
            exec("".join(cell["source"]), namespace)
    return namespace


@pytest.fixture
def payments(notebook):
    pd = notebook["pd"]
    return pd.DataFrame({
        "Time": [row // 3 for row in range(100)],
        "Amount": list(range(100)),
        "V1": [row % 7 for row in range(100)],
        "Class": [int(row % 5 == 0) for row in range(100)],
    })


@pytest.mark.parametrize("with_time", [True, False])
def test_split_keeps_each_payment_in_one_part(notebook, payments, with_time):
    pd = notebook["pd"]
    if not with_time:
        payments = payments.drop(columns="Time")
    raw = pd.concat([payments, payments.iloc[[1, 24, 96]]], ignore_index=True)

    train, validation, test, kind = notebook["split_payments"](raw)
    combined = pd.concat([train, validation, test])
    assert len(combined) == len(payments)
    assert combined.index.is_unique
    assert not combined.duplicated().any()
    if with_time:
        assert kind == "Chronological"
        assert train["Time"].max() < validation["Time"].min()
        assert validation["Time"].max() < test["Time"].min()
    else:
        assert kind == "Stratified random"
        assert all(part["Class"].mean() == payments["Class"].mean()
                   for part in (train, validation, test))
        again = notebook["split_payments"](raw)
        for part, repeated in zip((train, validation, test), again[:3]):
            pd.testing.assert_frame_equal(part, repeated)


@pytest.mark.skipif(not LOCAL_DATA.is_file(), reason="Local ARFF is unavailable")
def test_local_data_has_no_overlap(notebook):
    raw = notebook["load_payments"](LOCAL_DATA)
    train, validation, test, _ = notebook["split_payments"](raw)
    combined = notebook["pd"].concat([train, validation, test])
    assert len(combined) == len(raw) - raw.duplicated().sum()
    assert combined.index.is_unique
    assert not combined.duplicated().any()
    assert train["Time"].max() < validation["Time"].min()
    assert validation["Time"].max() < test["Time"].min()


def test_missing_arff_uses_openml(notebook, payments, monkeypatch, tmp_path):
    fetched = payments.astype({"Class": "category"})

    def fetch_openml(*, data_id, as_frame):
        assert data_id == 1597
        assert as_frame is True
        return SimpleNamespace(frame=fetched)

    monkeypatch.setitem(notebook, "fetch_openml", fetch_openml)
    result = notebook["load_payments"](tmp_path / "creditcard.arff")
    notebook["pd"].testing.assert_frame_equal(result, payments.astype({"Class": "int8"}))


def test_scalers_fit_only_training_rows(notebook, payments, monkeypatch):
    train, validation, test, _ = notebook["split_payments"](payments)
    logistic_candidates = [item for item in notebook["candidates"]()
                           if item[0][0] == "Logistic regression"]
    monkeypatch.setitem(notebook, "candidates", lambda: iter(logistic_candidates))
    scaler_class = notebook["StandardScaler"]
    original_fit = scaler_class.fit
    seen = []

    def record_fit(self, features, *args, **kwargs):
        seen.append(features.index)
        return original_fit(self, features, *args, **kwargs)

    monkeypatch.setattr(scaler_class, "fit", record_fit)
    models, _ = notebook["select_models"](train, validation)
    assert len(seen) == len(logistic_candidates)
    for model in models.values():
        model.predict_proba(notebook["features"](test))
        notebook["np"].testing.assert_allclose(
            model.named_steps["scale"].mean_, notebook["features"](train).mean()
        )
    assert len(seen) == len(logistic_candidates)
    for fit_index in seen:
        assert fit_index.equals(train.index)
        assert fit_index.intersection(test.index).empty


def test_false_alarms_match_confusion_matrix(notebook):
    from sklearn.metrics import confusion_matrix

    np = notebook["np"]
    labels = np.array([1, 0, 1, 0, 0, 1])
    scores = np.array([0.99, 0.90, 0.90, 0.8, 0.1, 0.05])
    selected_rows = [[0, 1], [0, 1, 2, 3], [0, 1, 2, 3, 4, 5]]
    expected = []
    for rows in selected_rows:
        reviewed = np.zeros(len(labels), dtype=int)
        reviewed[rows] = 1
        _, false_alarms, _, caught = confusion_matrix(labels, reviewed, labels=[0, 1]).ravel()
        expected.append((caught, false_alarms))

    np.testing.assert_array_equal(notebook["review_counts"](labels, scores, (2, 4, 10)), expected)

def test_forward_search(notebook, payments):
    from collections import Counter

    grid = Counter(key[0] for key, _ in notebook["candidates"]())
    assert len(grid) == 3 and set(grid.values()) == {4}
    folds = list(notebook["windows"](payments))
    assert len(folds) == 3
    for past, future in folds:
        assert past.Time.max() < future.Time.min()
    for (_, previous), (past, future) in zip(folds, folds[1:]):
        assert previous.index.isin(past.index).all()
        assert previous.Time.max() < future.Time.min()


def test_paired_interval(notebook):
    np = notebook["np"]
    y = np.tile([0, 1], 20)
    scores = np.arange(len(y), dtype=float)
    interval, _, _ = notebook["bootstrap"](y, {"a": scores, "b": scores}, "none", repeats=50)
    np.testing.assert_array_equal(interval, [0., 0.])


def test_dotted_line_is_fraud_percentage(notebook, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    notebook["plt"].switch_backend("Agg")
    monkeypatch.setattr(notebook["plt"], "show", lambda: None)
    np = notebook["np"]
    labels = np.array([0, 0, 1, 0, 0, 0, 1])
    scope = dict(notebook, test_y=labels, no_review="Never fraud",
                 scores_by_model={"Never fraud": np.zeros_like(labels)})
    doc = json.loads((ROOT / "EvaluatingFraudDetection.ipynb").read_bytes())
    chart, = [c for c in doc["cells"] if "precision-recall" in c["metadata"].get("tags", [])]
    exec("".join(chart["source"]), scope)
    line, = [line for line in scope["ax"].lines if line.get_linestyle() == ":"]
    np.testing.assert_allclose(line.get_ydata(), 100 * 2 / 7)
    notebook["plt"].close(scope["fig"])
