"""Part D: churn model, leakage check, model comparison, imbalance, threshold by money, scores for everyone.

Usage:  python part_d_model.py     (reads outputs/subscriber_features.csv from Part B)
Every random choice uses 42.
"""
import json
import os
import time

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
OUT = "outputs"
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d",
           "avg_resolution_hours", "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
CANDIDATES = NUMERIC + CATEGORICAL
LEAKS = ["retention_offer_declined", "cancellation_reason"]

CONTACT_COST_INR = 500
RETAINED_SHARE = 0.35
RETAINED_VALUE_INR = 4800
THRESHOLDS = [round(0.10 + 0.05 * i, 2) for i in range(13)]          # 0.10, 0.15, ..., 0.70


def lr():
    return LogisticRegression(max_iter=1000, random_state=SEED)


def pipe(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def cv():
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def load():
    df = pd.read_csv(os.path.join(OUT, "subscriber_features.csv"))      # file order, never sorted or shuffled
    df["tickets_90d"] = df["tickets_90d"].fillna(0)                      # an empty count means no ticket
    df["high_priority_tickets"] = df["high_priority_tickets"].fillna(0)
    df["cancellation_reason"] = (df["cancellation_reason"].fillna("").astype(str).str.strip() != "").astype(int)
    X = pd.get_dummies(df[CANDIDATES], columns=CATEGORICAL, drop_first=True).astype(float)
    y = df["churned"].astype(int)
    return df, X, y


def write_json(name, obj):
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def scores(y_true, pred, prob):
    return {"accuracy": accuracy_score(y_true, pred), "precision": precision_score(y_true, pred, zero_division=0),
            "recall": recall_score(y_true, pred), "f1": f1_score(y_true, pred), "roc_auc": roc_auc_score(y_true, prob)}


# ------------------------------------------------------------------ Task 2
def leakage(df, X, y, idx_train, idx_test):
    scan_cols = NUMERIC + LEAKS
    rows = []
    for c in scan_cols:
        x = df[c].astype(float)
        if c == "avg_resolution_hours":
            x = x.fillna(x.median())
        a = roc_auc_score(y, x)
        auc = max(a, 1 - a)
        rows.append((c, round(auc, 4), bool(auc >= 0.90)))
    pd.DataFrame(rows, columns=["feature", "single_feature_auc", "flagged"]).to_csv(
        os.path.join(OUT, "leakage_scan.csv"), index=False)

    out = []
    variants = {"clean": X, "with_leaks": pd.concat([X, df[LEAKS].astype(float)], axis=1)}
    for name, data in variants.items():
        model = pipe(lr()).fit(data.loc[idx_train], y.loc[idx_train])
        auc = roc_auc_score(y.loc[idx_test], model.predict_proba(data.loc[idx_test])[:, 1])
        coefs = np.abs(model[-1].coef_[0])
        largest = int(np.argmax(coefs))
        others = np.delete(coefs, largest)
        out.append((name, round(auc, 4), round(float(coefs[largest]), 4), round(float(np.median(others)), 4)))
        print("%s: largest coefficient is %s" % (name, data.columns[largest]))
    pd.DataFrame(out, columns=["variant", "test_auc", "largest_abs_coefficient",
                               "median_abs_other_coefficients"]).to_csv(
        os.path.join(OUT, "leakage_model_comparison.csv"), index=False)


# ------------------------------------------------------------------ Task 3
def models():
    m = {"lr": lr()}
    for k in (3, 5, 7, 9, 11):
        m["knn_k%d" % k] = KNeighborsClassifier(n_neighbors=k)
    m["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
    m["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
    m["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=SEED)
    m["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)
    for n in (10, 20, 50, 100):
        m["rf_%d" % n] = RandomForestClassifier(n_estimators=n, random_state=SEED)
    for rate in (0.1, 0.5):
        m["gb_lr%s" % rate] = GradientBoostingClassifier(learning_rate=rate, max_depth=3, n_estimators=100,
                                                         random_state=SEED)
    return m


def compare_models(X_train, y_train):
    rows = []
    for name, model in models().items():
        r = cross_validate(pipe(model), X_train, y_train, cv=cv(), scoring=["f1", "roc_auc", "accuracy"],
                           return_train_score=True)
        auc_m, auc_s = r["test_roc_auc"].mean(), r["test_roc_auc"].std(ddof=1)
        rows.append({"model": name,
                     "cv_f1_mean": r["test_f1"].mean(), "cv_f1_std": r["test_f1"].std(ddof=1),
                     "cv_auc_mean": auc_m, "cv_auc_std": auc_s,
                     "cv_auc_low": auc_m - 2 * auc_s, "cv_auc_high": auc_m + 2 * auc_s,
                     "cv_accuracy_mean": r["test_accuracy"].mean(),
                     "train_accuracy_mean": r["train_accuracy"].mean(),
                     "fit_seconds_mean": r["fit_time"].mean()})
    out = pd.DataFrame(rows).round(4)
    out.to_csv(os.path.join(OUT, "model_comparison.csv"), index=False)
    return out


# ------------------------------------------------------------------ Task 4
def imbalance(X_train, y_train, X_test, y_test):
    rows = []
    for name, model in [("none", lr()),
                        ("class_weight_balanced", LogisticRegression(max_iter=1000, random_state=SEED,
                                                                     class_weight="balanced"))]:
        p = pipe(model).fit(X_train, y_train)
        prob = p.predict_proba(X_test)[:, 1]
        rows.append(dict(strategy=name, **scores(y_test, (prob >= 0.5).astype(int), prob)))

    imputer = SimpleImputer(strategy="median").fit(X_train)
    scaler = StandardScaler().fit(imputer.transform(X_train))
    train_scaled = scaler.transform(imputer.transform(X_train))
    test_scaled = scaler.transform(imputer.transform(X_test))            # the test rows are never resampled
    X_res, y_res = SMOTE(random_state=SEED).fit_resample(train_scaled, y_train)
    model = lr().fit(X_res, y_res)
    prob = model.predict_proba(test_scaled)[:, 1]
    rows.append(dict(strategy="smote", **scores(y_test, (prob >= 0.5).astype(int), prob)))
    pd.DataFrame(rows).round(4).to_csv(os.path.join(OUT, "imbalance_comparison.csv"), index=False)
    return len(y_res), int(y_res.sum())


# ------------------------------------------------------------------ Task 5
def net_value(tp, fp, contact_cost=CONTACT_COST_INR):
    return tp * RETAINED_SHARE * RETAINED_VALUE_INR - (tp + fp) * contact_cost


def threshold_table(prob, y_test, contact_cost=CONTACT_COST_INR):
    y = np.asarray(y_test)
    rows = []
    for t in THRESHOLDS:
        pred = (prob >= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append({"threshold": t, "tp": tp, "fp": fp, "fn": fn, "precision": round(precision, 4),
                     "recall": round(recall, 4), "f1": round(f1, 4),
                     "net_value_inr": round(net_value(tp, fp, contact_cost), 2)})
    return pd.DataFrame(rows)


def choose_threshold(table):
    best = table.loc[table["net_value_inr"].idxmax()]                  # first maximum = lower threshold on a tie
    f1_best = table.loc[table["f1"].idxmax()]                          # f1 is rounded, so ties go to the lower one
    return {"threshold": float(best["threshold"]), "net_value_inr": float(best["net_value_inr"]),
            "f1_optimal_threshold": float(f1_best["threshold"]),
            "net_value_at_f1_optimal_inr": float(f1_best["net_value_inr"])}


# ------------------------------------------------------------------ Task 6
def score_everyone(df, X, y, threshold):
    prob = cross_val_predict(pipe(lr()), X, y, cv=cv(), method="predict_proba")[:, 1]
    p = np.round(prob, 4)
    band = np.where(p >= threshold, "High", np.where(p >= threshold / 2, "Medium", "Low"))
    out = pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": p, "risk_band": band})
    out.to_csv(os.path.join(OUT, "churn_scores.csv"), index=False)
    bands = ["High", "Medium", "Low"]
    summary = {"oof_roc_auc": round(float(roc_auc_score(y, prob)), 4), "threshold": threshold,
               "rows_per_band": {b: int((band == b).sum()) for b in bands},
               "churn_rate_per_band": {b: round(float(y[band == b].mean()), 4) for b in bands}}
    write_json("churn_scores_summary.json", summary)
    return summary


def main():
    os.makedirs(OUT, exist_ok=True)
    df, X, y = load()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

    # Task 1: split and the lazy "never churns" baseline
    lazy = np.zeros(len(y_test), dtype=int)
    split = {"train_rows": len(X_train), "test_rows": len(X_test), "train_churners": int(y_train.sum()),
             "test_churners": int(y_test.sum()), "lazy_accuracy": round(accuracy_score(y_test, lazy), 4),
             "lazy_recall": round(recall_score(y_test, lazy, zero_division=0), 4)}

    # Task 2: leakage (every later task uses the clean features X only)
    leakage(df, X, y, X_train.index, X_test.index)

    # Task 3: sixteen models, 5-fold CV on the training rows
    t0 = time.perf_counter()
    compare_models(X_train, y_train)
    print("model comparison: %.1f s" % (time.perf_counter() - t0))

    # Task 4: imbalance three ways
    split["smote_train_rows"], split["smote_train_churners"] = imbalance(X_train, y_train, X_test, y_test)
    write_json("split_and_baseline.json", split)

    # Task 5: threshold by money, plain logistic regression
    model = pipe(lr()).fit(X_train, y_train)
    prob = model.predict_proba(X_test)[:, 1]
    table = threshold_table(prob, y_test)
    table.to_csv(os.path.join(OUT, "threshold_table.csv"), index=False)
    chosen = choose_threshold(table)
    write_json("chosen_threshold.json", chosen)
    doubled = threshold_table(prob, y_test, contact_cost=2 * CONTACT_COST_INR)   # sensitivity for D-4
    doubled[["threshold", "tp", "fp", "net_value_inr"]].to_csv(
        os.path.join(OUT, "threshold_table_cost_1000.csv"), index=False)

    # Task 6: coefficients and out-of-fold scores for all subscribers
    pd.DataFrame({"feature": X.columns, "coefficient": np.round(model[-1].coef_[0], 4)}).to_csv(
        os.path.join(OUT, "lr_coefficients.csv"), index=False)
    summary = score_everyone(df, X, y, chosen["threshold"])

    for name in ["split_and_baseline.json", "leakage_scan.csv", "leakage_model_comparison.csv",
                 "model_comparison.csv", "imbalance_comparison.csv", "threshold_table.csv",
                 "chosen_threshold.json", "threshold_table_cost_1000.csv", "lr_coefficients.csv"]:
        print("==", name)
        print(open(os.path.join(OUT, name), encoding="utf-8").read())
    print("== churn_scores_summary.json")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
