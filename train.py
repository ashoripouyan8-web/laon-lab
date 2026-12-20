"""آموزش مدل درخت تصمیم و ساخت فایل build/model.json که سایت از آن استفاده می‌کند.

اجرا:  python train.py          (حدود ۲ تا ۴ دقیقه، بیشترینش انتخاب عمق با اعتبارسنجی متقاطع است)
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_score
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from schema import (CATEGORICAL, CATEGORIES, DERIVED, MEDIUM_RISK, MODEL_NUMERIC, NEIGHBORS, NUMERIC, RAW,
                    RISK_CLASS, SAMPLE_ROWS, TARGET, add_derived)

ROOT = Path(__file__).parent
TEST_SIZE = 0.2
SEED = 42
TREE_FOLDS = 3
# درخت ساده فقط برای آموزش است و باید روی صفحه جا شود؛ پس عمق را عمداً تا ۷ محدود می‌کنیم (روی داده یک‌میلیونی درخت بی‌قید ده‌ها هزار برگ می‌شود)
GRID = {"tree__max_depth": [3, 4, 5, 6, 7], "tree__min_samples_leaf": [500, 1500, 5000]}
SEARCH_ROWS = 80_000      # انتخاب عمق و تعداد درخت جنگل روی این تعداد ردیف تصادفی از داده آموزش انجام می‌شود (سرعت)
FOREST_FIT_ROWS = 300_000  # جنگل نهایی با حداکثر این تعداد ردیف آموزش می‌بیند
DATA_FILES = ["data/loan_iran_1m.csv.gz", "data/loan_iran.csv"]
SEED_ROWS = 40_000         # فایل یک‌میلیونی = ۴۰ هزار متقاضی اصلی (ردیف‌های اول) + حدود ۲۴ نسخهٔ کمی تغییریافته از هر کدام
TOLERANCE = 0.003      # مدل ساده‌تری را انتخاب می‌کنیم که از بهترین حداکثر ۰٫۳٪ ضعیف‌تر باشد
BINS = 24
META = Path(__file__).parent / "data" / "meta.json"

# مدل اصلی: جنگل تقویتی (Gradient Boosting) = صدها درخت کوچک که پشت‌سرهم اشتباه قبلی‌ها را درست می‌کنند
FOREST_DEPTHS = [2, 3, 4, 5]
FOREST_CHECKPOINTS = [1, 2, 3, 5, 8, 12, 20, 30, 40, 50, 60, 80, 100, 120, 150, 180, 220, 260, 300, 350, 400]
FOREST_RATE = 0.1
FOREST_SUBSAMPLE = 0.8
FOREST_TOLERANCE = 0.002   # در Log-loss؛ کوچک‌ترین جنگلی را می‌گیریم که از بهترین حداکثر این‌قدر ضعیف‌تر باشد

DIGITS_NOTE = "all numbers are rounded for JSON"


def build_pipeline(max_depth=None, min_samples_leaf=1, estimator=None):
    fill = ColumnTransformer(
        [("num", SimpleImputer(strategy="median"), NUMERIC), ("cat", SimpleImputer(strategy="most_frequent"), CATEGORICAL)],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    encode = ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL)],
        remainder="passthrough", verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    tree = estimator if estimator is not None else DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=min_samples_leaf, random_state=SEED)
    return Pipeline([("fill", fill), ("derive", FunctionTransformer(add_derived)), ("encode", encode), ("tree", tree)])


def round_(value, digits=4):
    return None if value is None or (isinstance(value, float) and not np.isfinite(value)) else round(float(value), digits)


def export_tree(pipeline):
    """درخت را به JSON تو در تو تبدیل می‌کند؛ هر گره یک سؤال بله/خیر است."""
    tree = pipeline.named_steps["tree"]
    names = list(tree.feature_names_in_)
    t = tree.tree_
    classes = list(tree.classes_)
    risk_index = classes.index(RISK_CLASS)

    def question(feature, threshold):
        for column, options in CATEGORIES.items():
            for option in options:
                if feature == f"{column}_{option}":
                    return {"column": column, "op": "==", "value": option}, False
        return {"column": feature, "op": "<=", "value": float(threshold)}, True

    def walk(i, counter=[0]):
        values = t.value[i][0]
        share = float(values[risk_index] / values.sum())
        node = {"id": int(i), "samples": int(t.n_node_samples[i]), "risk_share": share,
                "prediction": int(classes[int(np.argmax(values))]), "gini": float(t.impurity[i])}
        if t.children_left[i] != -1:
            q, left_is_yes = question(names[t.feature[i]], t.threshold[i])
            left, right = walk(t.children_left[i]), walk(t.children_right[i])
            node["question"] = q
            node["yes"], node["no"] = (left, right) if left_is_yes else (right, left)
        return node

    return walk(0)


def grouped_importance(pipeline):
    """اهمیت ستون‌های one-hot هر ستون متنی را جمع می‌کنیم تا «نوع وثیقه» یک عدد داشته باشد."""
    tree = pipeline.named_steps["tree"]  # برای جنگل هم کار می‌کند: هر دو feature_importances_ دارند
    totals = {}
    for name, value in zip(tree.feature_names_in_, tree.feature_importances_):
        base = next((c for c in CATEGORICAL if name.startswith(c + "_")), name)
        totals[base] = totals.get(base, 0) + float(value)
    return sorted(({"feature": k, "importance": round(v, 5)} for k, v in totals.items() if v > 0), key=lambda d: -d["importance"])


def feature_table(raw, derived):
    """بازه، میانه و نوع هر ستون؛ برای ساخت فرم و هشدار «خارج از بازه»."""
    schema = []
    for name in NUMERIC:
        col = raw[name]
        schema.append({"name": name, "type": "number", "min": float(col.min()), "max": float(col.max()), "median": float(col.median()),
                       "p01": float(col.quantile(0.01)), "p99": float(col.quantile(0.99)),
                       "p10": float(col.quantile(0.10)), "p90": float(col.quantile(0.90)),
                       "integer": bool((col.dropna() % 1 == 0).all())})
    for name in CATEGORICAL:
        col = raw[name].dropna()
        schema.append({"name": name, "type": "category", "options": CATEGORIES[name], "mode": col.mode().iloc[0]})
    ranges = {n: {"min": float(derived[n].min()), "max": float(derived[n].max()), "median": float(derived[n].median())} for n in DERIVED}
    return schema, ranges


def histogram(frame, name, y):
    """سهم هر گروه (خوش‌حساب/بدحساب) در هر بازه و درصد تخلف هر بازه."""
    col = frame[name]
    values = col.dropna()
    unique = np.sort(values.unique())
    if len(unique) <= 13:
        edges = np.append(unique, unique[-1] + 1)
        centers = unique
        idx = np.searchsorted(unique, col.to_numpy(), side="left")
        labels = [float(u) for u in unique]
        discrete = True
    else:
        lo, hi = float(values.quantile(0.005)), float(values.quantile(0.995))
        edges = np.linspace(lo, hi, BINS + 1)
        centers = (edges[:-1] + edges[1:]) / 2
        idx = np.clip(np.digitize(col.to_numpy(), edges) - 1, 0, BINS - 1)
        labels = [float(c) for c in centers]
        discrete = False
    ok = ~col.isna().to_numpy()
    k = len(centers)
    good = np.bincount(idx[ok & (y == 0)], minlength=k)
    bad = np.bincount(idx[ok & (y == 1)], minlength=k)
    total = good + bad
    return {
        "discrete": discrete, "x": [round(v, 3) for v in labels], "lo": float(edges[0]), "hi": float(edges[-1] if not discrete else unique[-1]),
        "good": [round(float(v), 5) for v in good / max(good.sum(), 1)], "bad": [round(float(v), 5) for v in bad / max(bad.sum(), 1)],
        "count": [int(v) for v in total],
        "rate": [round(float(b / t), 4) if t >= 30 else None for b, t in zip(bad, total)],
    }


def dataset_overview(raw, derived, y):
    frame = derived.copy()
    features = []
    for name in MODEL_NUMERIC:
        entry = {"name": name, "type": "number", "derived": name in DERIVED, **histogram(frame, name, y)}
        entry["mean_good"] = round(float(frame.loc[y == 0, name].mean()), 3)
        entry["mean_bad"] = round(float(frame.loc[y == 1, name].mean()), 3)
        entry["median"] = round(float(frame[name].median()), 3)
        features.append(entry)
    for name in CATEGORICAL:
        groups = frame.groupby(name, dropna=True)
        features.append({"name": name, "type": "category", "categories": [
            {"value": v, "count": int(len(g)), "rate": round(float(y[g.index].mean()), 4)} for v, g in groups]})
    return {"rows": int(len(frame)), "bad": int(y.sum()), "good": int((y == 0).sum()), "missing_cells": int(raw.isna().sum().sum()),
            "missing_by_column": {c: int(n) for c, n in raw.isna().sum().items() if n}, "features": features}


def sensitivity(model, X, df, n=600):
    """اگر فقط یک ستون را از صدک ۱۰ به صدک ۹۰ ببریم (بقیه ثابت)، احتمال تخلف به‌طور میانگین چند امتیاز عوض می‌شود؟
    برای ستون متنی: فاصله بهترین و بدترین گزینه. خروجی بین ۰ و ۱ است."""
    base = X.sample(min(n, len(X)), random_state=1).reset_index(drop=True)
    filled = base.copy()
    for c in NUMERIC:
        filled[c] = filled[c].astype(float).fillna(df[c].median())
    for c in CATEGORICAL:
        filled[c] = filled[c].fillna(df[c].mode().iloc[0])
    out = {}
    for c in NUMERIC:
        a, b = filled.copy(), filled.copy()
        a[c], b[c] = float(df[c].quantile(0.1)), float(df[c].quantile(0.9))
        out[c] = float(np.abs(model.predict_proba(b)[:, 1] - model.predict_proba(a)[:, 1]).mean())
    for c in CATEGORICAL:
        ps = []
        for o in CATEGORIES[c]:
            a = filled.copy()
            a[c] = o
            ps.append(model.predict_proba(a)[:, 1])
        out[c] = float((np.max(ps, 0) - np.min(ps, 0)).mean())
    return out


def _fold_job(depth, train_idx, valid_idx, X, y):
    """یک جنگل با ۳۰۰ درخت روی یک بخش آموزش می‌دهد و در چند نقطه (تعداد درخت) روی بخش کنار گذاشته‌شده می‌سنجد."""
    pre = build_pipeline()[:-1]
    Xt, Xv = pre.fit_transform(X.iloc[train_idx]), pre.transform(X.iloc[valid_idx])
    gb = GradientBoostingClassifier(n_estimators=max(FOREST_CHECKPOINTS), max_depth=depth, learning_rate=FOREST_RATE,
                                    subsample=FOREST_SUBSAMPLE, random_state=SEED).fit(Xt, y[train_idx])
    loss, acc = {}, {}
    for k, proba in enumerate(gb.staged_predict_proba(Xv), start=1):
        if k in FOREST_CHECKPOINTS:
            loss[k] = float(log_loss(y[valid_idx], proba[:, 1]))
            acc[k] = float(accuracy_score(y[valid_idx], proba[:, 1] >= 0.5))
    return depth, loss, acc


def search_forest(X_train, y_train, g_train):
    """با اعتبارسنجی متقاطع (۳ بخش، فقط روی داده آموزش) عمق و تعداد درخت را انتخاب می‌کند."""
    if len(X_train) > SEARCH_ROWS:
        keep = np.sort(np.random.default_rng(SEED).choice(len(X_train), SEARCH_ROWS, replace=False))
        X_train, y_train, g_train = X_train.iloc[keep], y_train[keep], g_train[keep]
    folds = list(GroupKFold(3).split(X_train, y_train, g_train))
    jobs = [(d, tr, va) for d in FOREST_DEPTHS for tr, va in folds]
    done = Parallel(n_jobs=2)(delayed(_fold_job)(d, tr, va, X_train, y_train) for d, tr, va in jobs)
    table = []
    for depth in FOREST_DEPTHS:
        mine = [r for r in done if r[0] == depth]
        for k in FOREST_CHECKPOINTS:
            table.append({"depth": depth, "trees": k, "loss": float(np.mean([r[1][k] for r in mine])), "acc": float(np.mean([r[2][k] for r in mine])),
                          "acc_std": float(np.std([r[2][k] for r in mine]))})
    best = min(t["loss"] for t in table)
    ok = [t for t in table if t["loss"] <= best + FOREST_TOLERANCE]
    chosen = min(ok, key=lambda t: (t["trees"] * 2 ** t["depth"], t["loss"]))
    return table, best, chosen


def export_forest(pipeline, X_sample):
    """جنگل را به چند آرایه ساده تبدیل می‌کند که جاوااسکریپت بتواند با یک حلقه اجرا کند."""
    gb = pipeline.named_steps["tree"]
    names = list(gb.feature_names_in_)
    features = []
    for name in names:
        hit = next(({"c": column, "v": option} for column, options in CATEGORIES.items() for option in options if name == f"{column}_{option}"), None)
        features.append(hit or {"c": name})
    roots, feature, threshold, left, right, value = [], [], [], [], [], []
    for stage in gb.estimators_[:, 0]:
        t = stage.tree_
        offset = len(feature)
        roots.append(offset)
        for i in range(t.node_count):
            is_leaf = t.children_left[i] == -1
            feature.append(-1 if is_leaf else int(t.feature[i]))
            threshold.append(0.0 if is_leaf else float(t.threshold[i]))
            left.append(-1 if is_leaf else offset + int(t.children_left[i]))
            right.append(-1 if is_leaf else offset + int(t.children_right[i]))
            value.append(float(t.value[i, 0, 0]) if is_leaf else 0.0)
    # مقدار شروع (قبل از اولین درخت) را از خود مدل بیرون می‌کشیم تا به نسخه scikit-learn وابسته نباشد
    Xt = pipeline[:-1].transform(X_sample)
    raw = gb.decision_function(Xt)
    manual = sum(gb.learning_rate * stage.predict(Xt.to_numpy(dtype=np.float32)) for stage in gb.estimators_[:, 0])
    starts = raw - manual
    assert np.ptp(starts) < 1e-9, "مقدار شروع باید برای همه پرونده‌ها یکی باشد"
    return {"learning_rate": float(gb.learning_rate), "init": float(starts[0]), "n_trees": int(len(roots)), "depth": int(gb.max_depth),
            "features": features, "roots": roots, "feature": feature, "threshold": threshold, "left": left, "right": right, "value": value}


def forest_curve(pipeline, X_train, y_train, X_test, y_test, cv_table, depth):
    """دقت جنگل با ۱، ۲، ۳ ... درخت؛ برای نمودار «چند درخت کافی است؟»
    (دقت آموزش روی ۱۰۰ هزار ردیف تصادفی از داده آموزش سنجیده می‌شود تا حافظه پر نشود)"""
    gb = pipeline.named_steps["tree"]
    cv = {t["trees"]: t for t in cv_table if t["depth"] == depth}
    keep = np.sort(np.random.default_rng(SEED + 1).choice(len(X_train), min(SEARCH_ROWS, len(X_train)), replace=False))
    Xa, ya = pipeline[:-1].transform(X_train.iloc[keep]), y_train[keep]
    Xb = pipeline[:-1].transform(X_test)
    train_acc, test_acc, test_loss = {}, {}, {}
    for k, (pa, pb) in enumerate(zip(gb.staged_predict_proba(Xa), gb.staged_predict_proba(Xb)), start=1):
        if k in FOREST_CHECKPOINTS:
            train_acc[k] = accuracy_score(ya, pa[:, 1] >= 0.5)
            test_acc[k] = accuracy_score(y_test, pb[:, 1] >= 0.5)
            test_loss[k] = float(log_loss(y_test, pb[:, 1]))
    return [{"trees": k, "train": round(train_acc[k], 4), "test": round(test_acc[k], 4), "cv": round(cv[k]["acc"], 4), "test_loss": round(test_loss[k], 4)}
            for k in FOREST_CHECKPOINTS if k <= gb.n_estimators_]


def bayes_ceiling(rows):
    """سقف نظری دقت را فقط وقتی می‌دهیم که داده را خود make_dataset.py ساخته باشد (تعداد ردیف‌ها با meta.json بخواند)."""
    if not META.exists():
        return None
    meta = json.loads(META.read_text(encoding="utf-8"))
    return meta.get("bayes_accuracy") if meta.get("rows") == rows else None


def load_data():
    for name in DATA_FILES:
        if (ROOT / name).exists():
            print("data:", name, flush=True)
            return pd.read_csv(ROOT / name, encoding="utf-8-sig")
    raise FileNotFoundError("data/loan_iran_1m.csv.gz یا data/loan_iran.csv پیدا نشد")


def replica_groups(df):
    """در فایل یک‌میلیونی هر متقاضی حدود ۲۵ بار (با ±۱۰٪ تغییر در مقدارهای عددی) تکرار شده است. اگر آزمون را تصادفی بگیریم،
    نسخه‌های همان آدم هم در آموزش هست و دقت الکی بالا می‌رود. پس هر ردیف را به نزدیک‌ترین «متقاضی اصلی» (۴۰ هزار ردیف اول) وصل می‌کنیم
    و آموزش/آزمون را بر اساس متقاضی جدا می‌کنیم. برای داده‌ای که تکراری ندارد None برمی‌گرداند."""
    if len(df) <= SEED_ROWS:
        return None
    cache = ROOT / "build" / f"groups_{len(df)}.npy"
    if cache.exists():
        return np.load(cache)
    numeric = df[NUMERIC].fillna(df[NUMERIC].median()).rank(pct=True).to_numpy(np.float32)
    cats = np.hstack([pd.get_dummies(df[c].fillna("?")).to_numpy(np.float32) * 0.25 for c in CATEGORICAL])
    F = np.hstack([numeric, cats])
    tree = NearestNeighbors(n_neighbors=1, algorithm="kd_tree").fit(F[:SEED_ROWS])
    parent = tree.kneighbors(F[SEED_ROWS:], return_distance=False)[:, 0]
    groups = np.concatenate([np.arange(SEED_ROWS), parent]).astype(np.int32)
    y = df[TARGET].to_numpy()
    print(f"replica groups: {len(df) - SEED_ROWS} copies -> {SEED_ROWS} applicants | label agrees with parent {np.mean(y[SEED_ROWS:] == y[parent]):.4f}", flush=True)
    cache.parent.mkdir(exist_ok=True)
    np.save(cache, groups)
    return groups


def train(df, groups=None):
    raw = df[RAW]
    y = df[TARGET].to_numpy()
    groups = np.arange(len(df)) if groups is None else np.asarray(groups)
    unique = np.unique(groups)
    test_groups = np.random.default_rng(SEED).choice(unique, int(round(len(unique) * TEST_SIZE)), replace=False)
    is_test = np.isin(groups, test_groups)               # آزمون = همهٔ نسخه‌های متقاضیانی که اصلاً در آموزش نیستند
    X_train, X_test, y_train, y_test = raw[~is_test], raw[is_test], y[~is_test], y[is_test]
    g_train = groups[~is_test]

    started = time.time()
    search = GridSearchCV(build_pipeline(), GRID, cv=GroupKFold(TREE_FOLDS), scoring="accuracy", n_jobs=2)
    search.fit(X_train, y_train, groups=g_train)
    results = pd.DataFrame(search.cv_results_)
    best = results["mean_test_score"].max()
    ok = results[results["mean_test_score"] >= best - TOLERANCE].sort_values(["param_tree__max_depth", "param_tree__min_samples_leaf"], ascending=[True, False])
    chosen = ok.iloc[0]
    params = {"max_depth": int(chosen["param_tree__max_depth"]), "min_samples_leaf": int(chosen["param_tree__min_samples_leaf"]), "random_state": SEED}
    print(f"grid search: {time.time() - started:.0f}s | best CV {best:.4f} | chosen {params} CV {chosen['mean_test_score']:.4f}", flush=True)

    # --- درخت ساده (برای آموزش و صفحه «درخت تصمیم») ---
    tree_model = build_pipeline(params["max_depth"], params["min_samples_leaf"]).fit(X_train, y_train)
    tree = tree_model.named_steps["tree"]
    tree_pred = tree_model.predict(X_test)
    tree_report = classification_report(y_test, tree_pred, output_dict=True, zero_division=0)

    # --- مدل اصلی: جنگل تقویتی. درصدی که سایت نشان می‌دهد از این مدل می‌آید ---
    started = time.time()
    cv_table, best_loss, pick = search_forest(X_train, y_train, g_train)
    print(f"forest search: {time.time() - started:.0f}s | best CV log-loss {best_loss:.4f} | chosen depth {pick['depth']}, {pick['trees']} trees "
          f"(CV log-loss {pick['loss']:.4f}, CV acc {pick['acc']:.4f})", flush=True)
    forest_params = {"depth": pick["depth"], "trees": pick["trees"], "learning_rate": FOREST_RATE, "subsample": FOREST_SUBSAMPLE, "random_state": SEED}
    fit_rows = np.sort(np.random.default_rng(SEED + 2).choice(len(X_train), min(FOREST_FIT_ROWS, len(X_train)), replace=False))
    started = time.time()
    model = build_pipeline(estimator=GradientBoostingClassifier(
        n_estimators=pick["trees"], max_depth=pick["depth"], learning_rate=FOREST_RATE, subsample=FOREST_SUBSAMPLE, random_state=SEED)).fit(X_train.iloc[fit_rows], y_train[fit_rows])
    print(f"forest fit on {len(fit_rows)} rows: {time.time() - started:.0f}s", flush=True)
    pred = model.predict(X_test)
    report = classification_report(y_test, pred, output_dict=True, zero_division=0)
    matrix = confusion_matrix(y_test, pred, labels=[0, 1])
    effects = sensitivity(model, X_test, df)

    curve = []
    for depth in range(1, 13):
        m = build_pipeline(depth, params["min_samples_leaf"]).fit(X_train, y_train)
        cv = cross_val_score(build_pipeline(depth, params["min_samples_leaf"]), X_train, y_train, cv=GroupKFold(TREE_FOLDS), groups=g_train, scoring="accuracy", n_jobs=2)
        curve.append({"depth": depth, "train": round(accuracy_score(y_train, m.predict(X_train)), 4), "test": round(accuracy_score(y_test, m.predict(X_test)), 4), "cv": round(float(cv.mean()), 4)})
    # بدون محدودیت عمق (برای نمایش بیش‌برازش در صفحه آموزش)
    free = build_pipeline(None, 1).fit(X_train, y_train)
    unlimited = {"train": round(accuracy_score(y_train, free.predict(X_train)), 4), "test": round(accuracy_score(y_test, free.predict(X_test)), 4),
                 "depth": int(free.named_steps["tree"].get_depth()), "leaves": int(free.named_steps["tree"].get_n_leaves())}

    derived_all = add_derived(raw.fillna({c: raw[c].median() for c in NUMERIC}))
    schema, derived_ranges = feature_table(raw, derived_all)
    analysis = {
        "train_accuracy": round(accuracy_score(y_train, model.predict(X_train)), 4),
        "test_accuracy": round(accuracy_score(y_test, pred), 4),
        "cv_mean": round(pick["acc"], 4), "cv_std": round(pick["acc_std"], 4), "cv_folds": 3,
        "baseline_accuracy": round(float(max(y_test.mean(), 1 - y_test.mean())), 4),
        "risk_recall": round(report["1"]["recall"], 4), "risk_precision": round(report["1"]["precision"], 4),
        "good_recall": round(report["0"]["recall"], 4), "good_precision": round(report["0"]["precision"], 4),
        "report": [{"class": c, **{k: round(report[c][k], 4) for k in ("precision", "recall", "f1-score")}, "support": int(report[c]["support"])} for c in ("0", "1")],
        "averages": [{"name": n, **{k: round(report[n][k], 4) for k in ("precision", "recall", "f1-score")}, "support": int(report[n]["support"])} for n in ("macro avg", "weighted avg")],
        "confusion_matrix": matrix.tolist(),
        "bayes_accuracy": bayes_ceiling(len(df)),
        "importance": grouped_importance(model), "sensitivity": sorted(({"feature": k, "effect": round(v, 4)} for k, v in effects.items()), key=lambda d: -d["effect"]),
        "forest": {**forest_params, "cv_loss": round(pick["loss"], 4), "cv_folds": 3, "best_cv_loss": round(best_loss, 4), "tolerance": FOREST_TOLERANCE,
                   "test_loss": round(float(log_loss(y_test, model.predict_proba(X_test)[:, 1])), 4),
                   "curve": forest_curve(model, X_train, y_train, X_test, y_test, cv_table, pick["depth"]),
                   "by_depth": [{"depth": d, **min((t for t in cv_table if t["depth"] == d), key=lambda t: t["loss"])} for d in FOREST_DEPTHS],
                   "nodes": int(sum(est.tree_.node_count for est in model.named_steps["tree"].estimators_[:, 0]))},
        "simple": {"train_accuracy": round(accuracy_score(y_train, tree_model.predict(X_train)), 4), "test_accuracy": round(accuracy_score(y_test, tree_pred), 4),
                   "cv_mean": round(float(chosen["mean_test_score"]), 4), "cv_std": round(float(chosen["std_test_score"]), 4), "cv_folds": TREE_FOLDS,
                   "risk_recall": round(tree_report["1"]["recall"], 4), "risk_precision": round(tree_report["1"]["precision"], 4),
                   "importance": grouped_importance(tree_model), "sensitivity": sorted(({"feature": k, "effect": round(v, 4)} for k, v in sensitivity(tree_model, X_test, df).items()), key=lambda d: -d["effect"])},
        "depth_curve": curve, "unlimited": unlimited,
        "actual_depth": int(tree.get_depth()), "leaves": int(tree.get_n_leaves()), "nodes": int(tree.tree_.node_count),
        "data": {"total": int(len(df)), "train": int(len(X_train)), "test": int(len(X_test)), "features": len(RAW), "model_features": len(tree.feature_names_in_),
                 "applicants": int(len(unique)), "test_applicants": int(len(test_groups)), "replicated": bool(len(unique) < len(df)),
                 "search_rows": int(min(SEARCH_ROWS, len(X_train))), "forest_rows": int(min(FOREST_FIT_ROWS, len(X_train)))},
        "grid": {"depths": GRID["tree__max_depth"], "leaves": GRID["tree__min_samples_leaf"], "best_cv": round(float(best), 4), "tolerance": TOLERANCE, "fits": int(len(results) * TREE_FOLDS)},
    }

    # نمونه برای «پرونده‌های مشابه» و نمودار پراکندگی
    rng = np.random.default_rng(SEED)
    pool = np.flatnonzero(~pd.Series(groups).duplicated().to_numpy())     # از هر متقاضی فقط یک ردیف
    pick = rng.choice(pool, min(SAMPLE_ROWS, len(pool)), replace=False)
    filled = raw.copy()
    for c in NUMERIC:
        filled[c] = filled[c].fillna(raw[c].median())
    for c in CATEGORICAL:
        filled[c] = filled[c].fillna(raw[c].mode().iloc[0])
    sample = filled.iloc[pick]
    rows = [[*[round(float(v), 2) for v in r[NUMERIC]], *[CATEGORIES[c].index(r[c]) for c in CATEGORICAL], int(label)] for (_, r), label in zip(sample.iterrows(), y[pick])]
    scatter_frame = add_derived(sample.iloc[:700])
    scatter = {"columns": MODEL_NUMERIC, "rows": [[round(float(r[c]), 3) for c in MODEL_NUMERIC] + [int(l)] for (_, r), l in zip(scatter_frame.iterrows(), y[pick][:700])]}

    # سه پرونده واقعی از داده آزمون برای دکمه‌های نمونه
    test_filled = filled.loc[X_test.index]
    proba = model.predict_proba(test_filled)[:, 1]
    cases = []
    for level, mask in (("low", proba <= 0.05), ("medium", (proba >= MEDIUM_RISK) & (proba <= 0.6)), ("high", proba >= 0.85)):
        candidates = np.flatnonzero(mask) if mask.any() else [int(np.argmin(np.abs(proba - 0.45)))]
        i = int(np.random.default_rng(7).choice(candidates))
        record = test_filled.iloc[i]
        cases.append({"level": level, "risk": round(float(proba[i]), 4), "values": {c: (record[c] if c in CATEGORICAL else float(record[c])) for c in RAW}, "actual_default": int(y_test[list(X_test.index).index(test_filled.index[i])])})

    overview = dataset_overview(raw, derived_all.assign(**{c: raw[c] for c in raw.columns}), y)
    preview = df.head(10).replace({np.nan: None})
    overview["preview"] = {"columns": list(preview.columns), "rows": preview.values.tolist()}

    info = {
        "schema": schema, "derived": derived_ranges, "params": params, "forest_params": forest_params, "analysis": analysis,
        "tree": export_tree(tree_model), "forest": export_forest(model, X_train.head(50)),
        "dataset": overview, "cases": cases, "scatter": scatter,
        "constants": {"annual_rate": 0.23, "medium_risk": MEDIUM_RISK, "neighbors": NEIGHBORS, "risk_class": RISK_CLASS},
        "medians": {c: float(raw[c].median()) for c in NUMERIC}, "modes": {c: raw[c].mode().iloc[0] for c in CATEGORICAL},
        "derived_medians": {c: float(derived_all[c].median()) for c in DERIVED},
    }
    return model, info, rows, (X_train, X_test, y_train, y_test), tree_model


def clean(obj):
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return None if not np.isfinite(obj) else float(obj)
    return obj


if __name__ == "__main__":
    df = load_data()
    model, info, rows, split, tree_model = train(df, replica_groups(df))
    (ROOT / "build").mkdir(exist_ok=True)
    joblib.dump((model, tree_model, split[1].index.to_numpy()), ROOT / "build/models.joblib")   # برای آزمون هم‌خوانی جاوااسکریپت با scikit-learn
    payload = {"info": clean(info), "rows": rows}
    (ROOT / "build/model.json").write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    a = info["analysis"]
    print(f"train {a['train_accuracy']:.4f} | test {a['test_accuracy']:.4f} | baseline {a['baseline_accuracy']:.4f} | risk recall {a['risk_recall']:.4f} precision {a['risk_precision']:.4f}")
    print(f"simple tree: test {a['simple']['test_accuracy']:.4f} depth {a['actual_depth']} leaves {a['leaves']} | unlimited tree: {a['unlimited']}")
    print("forest:", {k: v for k, v in a["forest"].items() if k not in ("curve", "by_depth")})
    print("sensitivity (points):", {d["feature"]: round(d["effect"] * 100, 1) for d in a["sensitivity"]})
    print("top importance:", a["importance"][:6])
    print("model.json KB:", (ROOT / "build/model.json").stat().st_size // 1024)
