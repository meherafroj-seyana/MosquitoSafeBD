"""
evaluate.py
===========
MosquitoSafe BD - comparative evaluation.

Runs every comparison from the README "Evaluation" section and writes:

    results/metrics.json            every number, machine-readable
    results/summary.md              Markdown tables (pasted into the README)
    results/*.csv                   one table per comparison
    results/*.png                   plots

Run:  python evaluate.py           (about 1 minute)

    Comparison            Methods                                        Protocol
    --------------------  ---------------------------------------------  ---------------------------
    Outbreak prediction   LogReg vs Linear Regression (>50) vs baseline   80/20 stratified split
    Symptom checker       LogReg vs KNN on 1,000 real Kaggle patients     stratified 5-fold CV
    Leakage check         symptoms vs + blood test vs + NS1/IgM/IgG       stratified 5-fold CV
    Resistance model      KNN k = 1..15 vs LogReg                         stratified 5-fold CV
    Risk zones            K-Means k = 2..6                                elbow + silhouette
    Patient routing       A* vs Dijkstra vs BFS                           all start/goal pairs
    Hospital choice       strict CSP vs strict + relaxed pass             1,000 random scenarios
    Spray route           path enumeration vs greedy                      36 starts x 10 budgets
    System                response time of the main calls                 100 calls each
"""

import json
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402
from sklearn.dummy import DummyClassifier  # noqa: E402
from sklearn.linear_model import LinearRegression, LogisticRegression  # noqa: E402
from sklearn.metrics import (confusion_matrix, mean_absolute_error,  # noqa: E402
                             mean_squared_error, roc_curve, silhouette_score)
from sklearn.model_selection import (StratifiedKFold, cross_validate,  # noqa: E402
                                     train_test_split)
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

import ai_models as am  # noqa: E402
import optimization as opt  # noqa: E402
from data_generator import OUTBREAK_THRESHOLD  # noqa: E402

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(ROOT, "results")
SEED = 42
CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = ["accuracy", "precision", "recall", "f1", "roc_auc"]

# ---- Plot style (dataviz reference palette, light mode) ----------------------
SERIES = ["#257de0", "#f47230", "#00b894"]       # first three slots: validated all-pairs
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans", "sans-serif"],
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": AXIS, "axes.labelcolor": INK_2,
    "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "legend.frameon": False, "lines.linewidth": 2, "lines.markersize": 6,
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "figure.constrained_layout.use": True,
})


def save(fig, name):
    fig.savefig(os.path.join(RESULTS, name))
    plt.close(fig)


def cv_summary(model, X, y):
    """Mean and std of every metric over the 5 folds."""
    s = cross_validate(model, X, y, cv=CV, scoring=SCORING)
    return {m: {"mean": round(float(s[f"test_{m}"].mean()), 4),
                "std": round(float(s[f"test_{m}"].std()), 4)} for m in SCORING}


def plot_confusion(ax, cm, labels, title):
    ax.imshow(cm, cmap=SEQ_BLUE)
    ax.grid(False)
    for i in range(2):
        for j in range(2):
            dark = cm[i, j] > cm.max() * 0.55
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center", fontsize=12,
                    color="#ffffff" if dark else INK)
    ax.set_xticks([0, 1], labels)
    ax.set_yticks([0, 1], labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title)
    for s in ax.spines.values():
        s.set_visible(False)


# ===========================================================================
# 1. Outbreak prediction
# ===========================================================================
def eval_outbreak(d):
    data = am.add_weather_lags(d["weather_cases"], d["zones"])
    X, y, cases = data[am.OUTBREAK_FEATURES], data["Outbreak"], data["Actual_Cases"]
    X_tr, X_te, y_tr, y_te, c_tr, c_te = train_test_split(
        X, y, cases, test_size=0.2, stratify=y, random_state=SEED)

    logreg = am.logreg_pipeline().fit(X_tr, y_tr)
    p_log = logreg.predict_proba(X_te)[:, 1]

    linreg = Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]).fit(X_tr, c_tr)
    c_hat = linreg.predict(X_te)
    p_lin = (c_hat > OUTBREAK_THRESHOLD).astype(int)          # predicted cases > 50

    base = DummyClassifier(strategy="constant", constant=0).fit(X_tr, y_tr)

    rows = {
        "Logistic Regression": am.classification_metrics(y_te, (p_log >= 0.5).astype(int), p_log),
        "Linear Regression (cases > 50)": am.classification_metrics(y_te, p_lin, c_hat),
        "Always 'no outbreak' baseline": am.classification_metrics(y_te, base.predict(X_te), np.zeros(len(y_te))),
    }
    reg = {"MAE": round(float(mean_absolute_error(c_te, c_hat)), 2),
           "RMSE": round(float(np.sqrt(mean_squared_error(c_te, c_hat))), 2)}
    table = pd.DataFrame(rows).T
    table.to_csv(os.path.join(RESULTS, "outbreak_comparison.csv"))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.4, 1]})
    for (name, score), color in zip([("Logistic Regression", p_log),
                                     ("Linear Regression", c_hat)], SERIES):
        fpr, tpr, _ = roc_curve(y_te, score)
        auc = rows["Logistic Regression" if name.startswith("Log") else "Linear Regression (cases > 50)"]["roc_auc"]
        a1.plot(fpr, tpr, color=color, label=f"{name} (AUC {auc:.3f})")
    a1.plot([0, 1], [0, 1], color=AXIS, linewidth=1, label="Baseline (AUC 0.500)")
    a1.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.01))
    a1.set_title("Outbreak prediction: ROC curves (test set)")
    a1.legend(loc="lower right")
    plot_confusion(a2, confusion_matrix(y_te, (p_log >= 0.5).astype(int)),
                   ["No outbreak", "Outbreak"], "Logistic Regression")
    save(fig, "outbreak_roc_confusion.png")
    return {"models": rows, "linear_regression_cases": reg, "test_size": int(len(y_te)),
            "outbreak_rate": round(float(y.mean()), 4)}


# ===========================================================================
# 2. Symptom checker (real Kaggle patients) + clinical, leakage, low platelets
# ===========================================================================
def eval_symptoms(d):
    p = d["patients_kaggle"]
    X, y = p[am.SYMPTOM_FEATURES], p["Has_Disease"]
    app_model = lambda: am.logreg_pipeline(class_weight="balanced", alpha=am.REGULARISATION)
    models = {
        "Logistic Regression": app_model(),
        "KNN (k = 15)": Pipeline([("scaler", StandardScaler()),
                                  ("model", KNeighborsClassifier(n_neighbors=15))]),
    }
    res = {name: cv_summary(m, X, y) for name, m in models.items()}

    feature_sets = {
        "Symptoms only (app, citizen)": am.SYMPTOM_FEATURES,
        "Symptoms + platelets (app, platelet count only)": am.PLATELET_FEATURES,
        "Symptoms + platelets + WBC (app, blood test)": am.CLINICAL_FEATURES,
        "Symptoms + NS1/IgM/IgG (leakage, not used)": am.SYMPTOM_FEATURES + am.LEAKY_LAB_TESTS,
        "NS1 alone (leakage, not used)": ["NS1"],
    }
    leakage = {name: cv_summary(app_model(), p[f], y) for name, f in feature_sets.items()}
    unregularised = cv_summary(am.logreg_pipeline(class_weight="balanced"), X, y)

    low = (p["Platelet_Count"] < am.LOW_PLATELETS).astype(int)
    platelet = cv_summary(app_model(), X, low)

    flat = lambda r: pd.DataFrame({k: {m: f"{v[m]['mean']:.3f} ± {v[m]['std']:.3f}" for m in SCORING}
                                   for k, v in r.items()}).T
    flat(res).to_csv(os.path.join(RESULTS, "symptom_comparison.csv"))
    flat(leakage).to_csv(os.path.join(RESULTS, "leakage_experiment.csv"))
    flat({"Low platelets (< 100,000)": platelet}).to_csv(os.path.join(RESULTS, "platelet_model.csv"))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1.4, 1]})
    metrics = ["recall", "precision", "f1", "roc_auc"]
    x = np.arange(len(metrics))
    w = 0.36
    for i, (name, color) in enumerate(zip(res, SERIES)):
        means = [res[name][m]["mean"] for m in metrics]
        stds = [res[name][m]["std"] for m in metrics]
        bars = a1.bar(x + (i - 0.5) * (w + 0.02), means, w, yerr=stds, color=color, label=name,
                      error_kw={"ecolor": INK_2, "elinewidth": 1, "capsize": 3})
        a1.bar_label(bars, labels=[f"{v:.2f}" for v in means], padding=3, fontsize=8, color=INK_2)
    a1.set_xticks(x, ["Recall", "Precision", "F1", "ROC-AUC"])
    a1.set_ylim(0, 1.08)
    a1.set_title("Symptom checker on 1,000 real patients (5-fold CV)")
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
    a1.grid(axis="x", visible=False)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    lr = app_model().fit(X_tr, y_tr)
    plot_confusion(a2, confusion_matrix(y_te, lr.predict(X_te)), ["No dengue", "Dengue"],
                   "Logistic Regression (hold-out)")
    save(fig, "symptom_comparison.png")

    fig, ax = plt.subplots(figsize=(8, 3.6))
    names = list(leakage)
    acc = [leakage[n]["accuracy"]["mean"] for n in names]
    colors = [SERIES[0], SERIES[0], SERIES[0], SERIES[1], SERIES[1]]
    bars = ax.barh(names[::-1], acc[::-1], color=colors[::-1], height=0.55)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in acc[::-1]], padding=4, fontsize=8, color=INK_2)
    ax.set_xlim(0.5, 1.04)
    ax.set_xlabel("Accuracy (5-fold CV)")
    ax.set_title("Leakage check: NS1 alone already predicts the label")
    ax.grid(axis="y", visible=False)
    save(fig, "leakage_experiment.png")
    return {"dengue": res, "leakage": leakage, "unregularised_logreg": unregularised,
            "low_platelets": platelet}


# ===========================================================================
# 3. Resistance model
# ===========================================================================
def eval_resistance(d):
    e = d["entomology_survey"]
    X, y = e[am.RESISTANCE_FEATURES], e["Permethrin_Resistant"]
    rows = []
    for k in range(1, 16):
        knn = Pipeline([("scaler", StandardScaler()), ("model", KNeighborsClassifier(n_neighbors=k))])
        s = cross_validate(knn, X, y, cv=CV, scoring=["accuracy", "f1"])
        rows.append({"k": k, "accuracy": s["test_accuracy"].mean(), "f1": s["test_f1"].mean()})
    knn_df = pd.DataFrame(rows).round(4)
    lr = cross_validate(am.logreg_pipeline(), X, y, cv=CV, scoring=["accuracy", "f1"])
    lr_acc, lr_f1 = float(lr["test_accuracy"].mean()), float(lr["test_f1"].mean())
    knn_df.to_csv(os.path.join(RESULTS, "resistance_knn_k.csv"), index=False)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(knn_df["k"], knn_df["accuracy"], color=SERIES[0], marker="o", label="KNN accuracy")
    ax.axhline(lr_acc, color=SERIES[1], linewidth=2, label=f"Logistic Regression accuracy ({lr_acc:.3f})")
    k_app = am.RESISTANCE_K
    ax.axvline(k_app, color=AXIS, linewidth=1)
    ax.annotate(f"k = {k_app} (used in the app)", (k_app, knn_df["accuracy"].min()),
                xytext=(-6, 0), textcoords="offset points", ha="right", color=INK_2, fontsize=9)
    best = knn_df.loc[knn_df["accuracy"].idxmax()]
    ax.annotate(f"best k = {int(best['k'])}: {best['accuracy']:.3f}", (best["k"], best["accuracy"]),
                xytext=(0, -18), textcoords="offset points", ha="right", color=INK, fontsize=9)
    ax.set(xlabel="k (neighbours)", ylabel="Cross-validated accuracy", xticks=range(1, 16),
           ylim=(knn_df["accuracy"].min() - 0.01, max(lr_acc, knn_df["accuracy"].max()) + 0.02))
    ax.set_title("Resistance model: KNN for k = 1–15 vs Logistic Regression")
    ax.legend(loc="lower right")
    save(fig, "resistance_knn_k.png")
    return {"knn_by_k": knn_df.to_dict(orient="records"),
            "knn_app": {**knn_df[knn_df["k"] == am.RESISTANCE_K].iloc[0].to_dict(), "k": am.RESISTANCE_K},
            "knn_k5_readme_original": knn_df[knn_df["k"] == 5].iloc[0].to_dict(),
            "best_k": int(best["k"]),
            "logreg": {"accuracy": round(lr_acc, 4), "f1": round(lr_f1, 4)},
            "resistant_rate": round(float(y.mean()), 4)}


# ===========================================================================
# 4. Risk zones (K-Means)
# ===========================================================================
def eval_kmeans(d):
    per_zone = d["entomology_survey"].groupby("Zone_ID")[am.RISK_FEATURES].mean()
    Xs = StandardScaler().fit_transform(per_zone)
    rows = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xs)
        rows.append({"k": k, "inertia": round(float(km.inertia_), 3),
                     "silhouette": round(float(silhouette_score(Xs, km.labels_)), 4)})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS, "kmeans_k.csv"), index=False)

    # Two measures on different scales -> two panels, never a dual axis
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, col, title in [(a1, "inertia", "Elbow: inertia"), (a2, "silhouette", "Silhouette score")]:
        ax.plot(df["k"], df[col], color=SERIES[0], marker="o")
        ax.scatter([3], df.loc[df["k"] == 3, col], s=90, color=SERIES[0], edgecolor="#ffffff",
                   linewidth=2, zorder=3)
        ax.annotate(f"k = 3: {df.loc[df['k'] == 3, col].iloc[0]:.2f}", (3, df.loc[df['k'] == 3, col].iloc[0]),
                    xytext=(8, 8), textcoords="offset points", fontsize=9)
        ax.set(xlabel="k (clusters)", xticks=range(2, 7))
        ax.set_title(title)
    fig.suptitle("Risk zones: choosing k for K-Means", x=0.01, ha="left", fontweight="bold")
    save(fig, "kmeans_k.png")
    return {"by_k": rows}


# ===========================================================================
# 5. Patient routing
# ===========================================================================
def eval_routing(G):
    rows = []
    pairs = [(s, t) for s in G.nodes for t in G.nodes if s != t]
    for s, t in pairs:
        ref = opt.dijkstra(G, s, t).cost
        for fn in (opt.astar, opt.dijkstra, opt.bfs):
            r = fn(G, s, t)
            rows.append({"algorithm": r.algorithm, "cost": r.cost, "expanded": r.nodes_expanded,
                         "runtime_ms": r.runtime_ms, "optimal": abs(r.cost - ref) < 0.01})
    df = pd.DataFrame(rows)
    order = ["A*", "Dijkstra", "BFS"]
    summary = df.groupby("algorithm").agg(
        mean_cost_min=("cost", "mean"), mean_nodes_expanded=("expanded", "mean"),
        mean_runtime_ms=("runtime_ms", "mean"), optimal_pct=("optimal", "mean")).loc[order]
    summary["optimal_pct"] *= 100
    summary = summary.round(3)
    summary.to_csv(os.path.join(RESULTS, "routing_comparison.csv"))

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, col, title, fmt in [(a1, "mean_nodes_expanded", "Mean nodes expanded (lower = less work)", "{:.1f}"),
                                (a2, "mean_cost_min", "Mean route travel time (min)", "{:.1f}")]:
        bars = ax.barh(order[::-1], summary[col].loc[order[::-1]], color=SERIES[0], height=0.55)
        ax.bar_label(bars, labels=[fmt.format(v) for v in summary[col].loc[order[::-1]]],
                     padding=4, fontsize=9, color=INK_2)
        ax.set_title(title)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, summary[col].max() * 1.18)
    fig.suptitle(f"Patient routing over all {len(pairs)} start/goal pairs", x=0.01, ha="left",
                 fontweight="bold")
    save(fig, "routing_comparison.png")
    return {"pairs": len(pairs), "summary": summary.reset_index().to_dict(orient="records")}


# ===========================================================================
# 6. Hospital choice (CSP)
# ===========================================================================
def eval_csp(G, n=1000):
    rng = np.random.default_rng(SEED)
    base = opt.load_hospitals()
    outcome = {"strict": 0, "relaxed": 0, "none": 0}
    extra_time = []
    for _ in range(n):
        h = base.copy()
        h["Available_Beds"] = np.where(rng.random(len(h)) < 0.35, 0, rng.integers(1, 30, len(h)))
        h["Has_Specialist"] = rng.random(len(h)) < 0.5
        start = int(rng.integers(0, 20))
        r = opt.route_to_hospital(start, G, h)
        if r is None:
            outcome["none"] += 1
        elif r.relaxed:
            outcome["relaxed"] += 1
        else:
            outcome["strict"] += 1
            # how much longer than the nearest hospital with any free bed?
            any_bed = opt.route_to_hospital(start, G, h.assign(Has_Specialist=False))
            extra_time.append(r.travel_time - any_bed.travel_time)
    pct = {k: round(100 * v / n, 1) for k, v in outcome.items()}
    result = {
        "scenarios": n,
        "assigned_strict_pct": pct["strict"],
        "assigned_relaxed_pct": pct["relaxed"],
        "unassigned_pct": pct["none"],
        "strict_only_success_pct": pct["strict"],
        "strict_plus_relaxed_success_pct": round(pct["strict"] + pct["relaxed"], 1),
        "mean_extra_minutes_for_specialist": round(float(np.mean(extra_time)), 2),
    }
    # On the actual generated data: every ward
    real = [opt.route_to_hospital(s, G, base) for s in range(opt.N_WARDS)]
    result["real_data_strict_pct"] = round(100 * np.mean([not r.relaxed for r in real]), 1)
    pd.DataFrame([result]).to_csv(os.path.join(RESULTS, "csp_comparison.csv"), index=False)

    fig, ax = plt.subplots(figsize=(8, 2.6))
    labels = ["Strict CSP only", "Strict + relaxed pass"]
    vals = [result["strict_only_success_pct"], result["strict_plus_relaxed_success_pct"]]
    bars = ax.barh(labels[::-1], vals[::-1], color=SERIES[0], height=0.5)
    ax.bar_label(bars, labels=[f"{v:.1f}%" for v in vals[::-1]], padding=4, color=INK_2)
    ax.set(xlim=(0, 110), xlabel="Patients assigned a hospital (%)")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"Hospital choice over {n:,} random capacity scenarios")
    save(fig, "csp_comparison.png")
    return result


# ===========================================================================
# 7. Spray route
# ===========================================================================
def eval_spray(G, ward_risk):
    budgets = list(range(30, 301, 30))
    rows = []
    for b in budgets:
        for s in range(opt.N_WARDS):
            for fn, name in [(opt.plan_spray_route, "Path enumeration"),
                             (opt.greedy_spray_route, "Greedy nearest-risk")]:
                p = fn(s, ward_risk, budget=b, G=G)
                rows.append({"budget": b, "start": s, "method": name, "risk": p.risk_covered,
                             "cost": p.cost, "runtime_ms": p.runtime_ms, "checked": p.paths_checked})
    df = pd.DataFrame(rows)
    summary = df.groupby(["budget", "method"]).agg(
        mean_risk=("risk", "mean"), mean_runtime_ms=("runtime_ms", "mean")).round(3).reset_index()
    summary.to_csv(os.path.join(RESULTS, "spray_comparison.csv"), index=False)
    wide = df.pivot_table(index=["budget", "start"], columns="method", values="risk")
    win = {
        "enumeration_better_pct": round(100 * float((wide["Path enumeration"] > wide["Greedy nearest-risk"]).mean()), 1),
        "tie_pct": round(100 * float((wide["Path enumeration"] == wide["Greedy nearest-risk"]).mean()), 1),
        "greedy_better_pct": round(100 * float((wide["Path enumeration"] < wide["Greedy nearest-risk"]).mean()), 1),
    }
    overall = df.groupby("method").agg(mean_risk=("risk", "mean"),
                                       mean_runtime_ms=("runtime_ms", "mean")).round(3)

    # Depth limit trade-off: at large budgets the depth limit, not the budget,
    # stops path enumeration.  Deeper = more risk covered but slower.
    depth_rows = []
    for depth in (6, 8, 10, 12):
        plans = [opt.plan_spray_route(s, ward_risk, budget=300, max_depth=depth, G=G) for s in range(opt.N_WARDS)]
        depth_rows.append({"max_depth": depth,
                           "mean_risk": round(float(np.mean([p.risk_covered for p in plans])), 2),
                           "mean_runtime_ms": round(float(np.mean([p.runtime_ms for p in plans])), 2),
                           "mean_paths_checked": round(float(np.mean([p.paths_checked for p in plans])), 1)})
    greedy_300 = float(np.mean([opt.greedy_spray_route(s, ward_risk, budget=300, G=G).risk_covered
                                for s in range(opt.N_WARDS)]))
    pd.DataFrame(depth_rows).to_csv(os.path.join(RESULTS, "spray_depth_tradeoff.csv"), index=False)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.9))
    for name, color in zip(["Path enumeration", "Greedy nearest-risk"], SERIES):
        s = summary[summary["method"] == name]
        a1.plot(s["budget"], s["mean_risk"], color=color, marker="o", label=name)
        a2.plot(s["budget"], s["mean_runtime_ms"], color=color, marker="o", label=name)
    a1.set(xlabel="Budget (min)", ylabel="Mean risk covered")
    a1.set_title("Risk covered within budget")
    a1.legend(loc="upper left")
    a2.set(xlabel="Budget (min)", ylabel="Mean runtime (ms)")
    a2.set_title("Runtime")
    fig.suptitle("Spray planner: mean over 20 start wards per budget", x=0.01, ha="left",
                 fontweight="bold")
    save(fig, "spray_comparison.png")
    return {"overall": overall.reset_index().to_dict(orient="records"), **win,
            "depth_tradeoff_budget_300": depth_rows,
            "greedy_budget_300_mean_risk": round(greedy_300, 2)}


# ===========================================================================
# 8. System response time
# ===========================================================================
def eval_response_time(models, G, n=100):
    def timed(fn):
        t = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            t.append((time.perf_counter() - t0) * 1000)
        return {"mean_ms": round(float(np.mean(t)), 2), "p95_ms": round(float(np.percentile(t, 95)), 2)}

    risk = opt.ward_risk_from_zones(models.risk_zones())
    return {
        "symptom_check": timed(lambda: models.predict_symptoms({"Fever": 1, "Joint_Pain": 2, "Eye_Pain": 1}, zone_id=3)),
        "zone_outbreak": timed(lambda: models.zone_outbreak(3, 30)),
        "insecticide": timed(lambda: models.zone_insecticide(3)),
        "hospital_route (reads CSV + CSP + A*)": timed(lambda: opt.route_to_hospital(22, G)),
        "spray_route (budget 120)": timed(lambda: opt.plan_spray_route(0, risk, budget=120, G=G)),
    }


# ===========================================================================
# Summary
# ===========================================================================
def write_summary(r):
    o = r["outbreak"]["models"]
    s = r["symptoms"]["dengue"]
    lk = r["symptoms"]["leakage"]
    lp = r["symptoms"]["low_platelets"]
    res = r["resistance"]
    km3 = next(x for x in r["kmeans"]["by_k"] if x["k"] == 3)
    rt = {x["algorithm"]: x for x in r["routing"]["summary"]}
    csp = r["csp"]
    sp = {x["method"]: x for x in r["spray"]["overall"]}
    pm = lambda m: f"{m['mean']:.3f} ± {m['std']:.3f}"

    lines = [
        "| Model | Metric | Score |",
        "| --- | --- | --- |",
        f"| Outbreak LogReg | ROC-AUC / F1 (test) | {o['Logistic Regression']['roc_auc']:.3f} / {o['Logistic Regression']['f1']:.3f} |",
        f"| Symptom LogReg (real Kaggle data) | Recall (5-fold CV) | {pm(s['Logistic Regression']['recall'])} |",
        f"| Blood-test LogReg (real Kaggle data) | Recall (5-fold CV) | {pm(lk['Symptoms + platelets + WBC (app, blood test)']['recall'])} |",
        f"| Low-platelet LogReg (real Kaggle data) | Recall (5-fold CV) | {pm(lp['recall'])} |",
        f"| KNN resistance (k = {res['knn_app']['k']}) | Accuracy (5-fold CV) | {res['knn_app']['accuracy']:.3f} |",
        f"| K-Means (k = 3) | Silhouette | {km3['silhouette']:.3f} |",
        f"| A* vs Dijkstra | Mean nodes expanded | {rt['A*']['mean_nodes_expanded']:.1f} vs {rt['Dijkstra']['mean_nodes_expanded']:.1f} (same cost, 100% optimal) |",
        f"| CSP strict → + relaxed | Patients assigned | {csp['strict_only_success_pct']:.1f}% → {csp['strict_plus_relaxed_success_pct']:.1f}% |",
        f"| Spray: enumeration vs greedy | Mean risk covered | {sp['Path enumeration']['mean_risk']:.1f} vs {sp['Greedy nearest-risk']['mean_risk']:.1f} |",
        "",
        "### Outbreak prediction (80/20 split)",
        "| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, m in o.items():
        lines.append(f"| {name} | {m['accuracy']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['roc_auc']:.3f} |")
    lr = r["outbreak"]["linear_regression_cases"]
    lines += [f"\nLinear Regression on case counts: MAE {lr['MAE']}, RMSE {lr['RMSE']}.", "",
              "### Symptom checker (1,000 real Kaggle patients, stratified 5-fold CV)",
              "| Model | Recall | Precision | F1 | ROC-AUC |", "| --- | --- | --- | --- | --- |"]
    for name, m in s.items():
        lines.append(f"| {name} | {pm(m['recall'])} | {pm(m['precision'])} | {pm(m['f1'])} | {pm(m['roc_auc'])} |")
    lines += ["", "### Leakage check (Logistic Regression, 5-fold CV)",
              "| Features | Accuracy | Recall | ROC-AUC |", "| --- | --- | --- | --- |"]
    for name, m in lk.items():
        lines.append(f"| {name} | {pm(m['accuracy'])} | {pm(m['recall'])} | {pm(m['roc_auc'])} |")
    lines += ["", "NS1 / IgM / IgG are the lab tests the label comes from, so they are kept out of every model.",
              f"Low-platelet model (platelets < 100,000 from symptoms): recall {pm(lp['recall'])}, "
              f"ROC-AUC {pm(lp['roc_auc'])}."]
    lines += ["", "### Resistance model (5-fold CV)",
              f"KNN k = {res['knn_app']['k']} (used in the app): accuracy {res['knn_app']['accuracy']:.3f}, "
              f"F1 {res['knn_app']['f1']:.3f}; k = 5: accuracy {res['knn_k5_readme_original']['accuracy']:.3f}; "
              f"best k = {res['best_k']}; Logistic Regression: accuracy {res['logreg']['accuracy']:.3f}, "
              f"F1 {res['logreg']['f1']:.3f}.", "",
              "### Patient routing (all start/goal pairs)",
              "| Algorithm | Mean travel time (min) | Mean nodes expanded | Optimal routes |",
              "| --- | --- | --- | --- |"]
    for a in ["A*", "Dijkstra", "BFS"]:
        x = rt[a]
        lines.append(f"| {a} | {x['mean_cost_min']:.2f} | {x['mean_nodes_expanded']:.1f} | {x['optimal_pct']:.1f}% |")
    lines += ["", f"### Spray planner ({opt.N_WARDS} start wards × 10 budgets, depth limit 8)",
              f"Path enumeration covers more risk in {r['spray']['enumeration_better_pct']}% of cases, "
              f"ties in {r['spray']['tie_pct']}%, and greedy wins in {r['spray']['greedy_better_pct']}% "
              f"(large budgets, where the depth limit binds).", "",
              f"Depth-limit trade-off at budget 300 min (greedy: {r['spray']['greedy_budget_300_mean_risk']}):", "",
              "| Max depth | Mean risk covered | Mean runtime (ms) | Paths checked |",
              "| --- | --- | --- | --- |"]
    for x in r["spray"]["depth_tradeoff_budget_300"]:
        lines.append(f"| {x['max_depth']} | {x['mean_risk']} | {x['mean_runtime_ms']} | {x['mean_paths_checked']:,.0f} |")
    lines += ["", "### System response time (mean / p95 over 100 calls)",
              "| Call | Mean (ms) | p95 (ms) |", "| --- | --- | --- |"]
    for k, v in r["response_time"].items():
        lines.append(f"| {k} | {v['mean_ms']} | {v['p95_ms']} |")
    text = "\n".join(lines) + "\n"
    with open(os.path.join(RESULTS, "summary.md"), "w", encoding="utf-8") as f:
        f.write(text)
    return text


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    os.makedirs(RESULTS, exist_ok=True)
    t0 = time.perf_counter()
    d = am.load_data()
    G = opt.load_graph()
    models = am.get_models()
    steps = [
        ("outbreak", lambda: eval_outbreak(d)),
        ("symptoms", lambda: eval_symptoms(d)),
        ("resistance", lambda: eval_resistance(d)),
        ("kmeans", lambda: eval_kmeans(d)),
        ("routing", lambda: eval_routing(G)),
        ("csp", lambda: eval_csp(G)),
        ("spray", lambda: eval_spray(G, opt.ward_risk_from_zones(models.risk_zones()))),
        ("response_time", lambda: eval_response_time(models, G)),
    ]
    results = {}
    for name, fn in steps:
        t = time.perf_counter()
        results[name] = fn()
        print(f"  {name:<14} done in {time.perf_counter() - t:5.1f} s")
    with open(os.path.join(RESULTS, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    print()
    print(write_summary(results))
    print(f"Saved to ./results/ in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
