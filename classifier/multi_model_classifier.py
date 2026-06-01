"""
Multi-model classifier for 5k samples to predict autism vs no autism.
Extends base LR classifier with SVM, XGBoost, Random Forest, MLP.
Focus: F1-score, detailed False Positive analysis, per-model FP breakdown.
"""

import numpy as np
import pandas as pd
import os
import warnings
warnings.filterwarnings("ignore")

from collections import defaultdict

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score, accuracy_score, f1_score,
    precision_score, recall_score,
    precision_recall_curve, auc,
    confusion_matrix, classification_report
)

try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("[WARN] XGBoost not installed. Skipping XGBClassifier. Install via: pip install xgboost")

try:
    from lightgbm import LGBMClassifier
    LGBM_AVAILABLE = True
except ImportError:
    LGBM_AVAILABLE = False
    print("[WARN] LightGBM not installed. Skipping LGBMClassifier. Install via: pip install lightgbm")

import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams["figure.dpi"] = 150

# ─── CONFIG ───────────────────────────────────────────────────────────────────
FILE = "/mnt/data/shyam/sarthak/SPARK_DAFT/hier_transformer/runs_256_flank/sample_hier_cls_Aggr_256_5k.h5" #update this with the file name of the extracted representations
LABELS_CSV = "/mnt/data/shyam/sarthak/SPARK_DAFT/SPARKDataRelease_2025-12-15/individuals_registration-2025-12-15.csv"
OUTPUT_DIR = "./256_cls_pool_multi_model_results"
N_SPLITS = 5
RANDOM_STATE = 42
# ──────────────────────────────────────────────────────────────────────────────

os.makedirs(OUTPUT_DIR, exist_ok=True)
file_name = os.path.basename(FILE)
output_name = file_name.replace(".h5", "").replace(".npz", "") + "_multi_model.csv"
save_path = os.path.join(OUTPUT_DIR, output_name)

# ─── DATA LOADING ─────────────────────────────────────────────────────────────
print("[INFO] Loading sample embeddings:", file_name)

ext = os.path.splitext(FILE)[1]

if ext == ".npz":
    data = np.load(FILE, allow_pickle=True)
    X = data["X"]
    sample_ids = data["sample_ids"]

elif ext in [".h5", ".hdf5"]:
    import h5py
    with h5py.File(FILE, "r") as f:
        print("Available keys:", list(f.keys()))
        X = f["representations"][:]
        sample_ids = f["sample_ids"][:]
else:
    raise ValueError(f"Unsupported file format: {ext}")

# Decode bytes → str
sample_ids = [
    sid.decode("utf-8") if isinstance(sid, (bytes, np.bytes_)) else str(sid)
    for sid in sample_ids
]
sample_ids = np.array([sid.replace(".gvcf", "") for sid in sample_ids])

print(f"X shape       : {X.shape}")
print(f"Num samples   : {len(sample_ids)}")
print(f"NaN count     : {np.isnan(X).sum()}")

# ─── LABELS ───────────────────────────────────────────────────────────────────
print("[INFO] Loading labels...")

reg = pd.read_csv(LABELS_CSV)
labels_df = reg[["subject_sp_id", "asd"]].copy()
labels_df["ASD"] = labels_df["asd"].astype(int)

label_dict = {
    str(k): int(v)
    for k, v in zip(labels_df["subject_sp_id"], labels_df["ASD"])
}

# ─── ALIGNMENT ────────────────────────────────────────────────────────────────
print("[INFO] Aligning labels...")

valid_idx = [i for i, sid in enumerate(sample_ids) if sid in label_dict]

if len(valid_idx) == 0:
    print("ERROR: No matching sample IDs.")
    print("Example sample_id:", sample_ids[0])
    print("Example label key:", list(label_dict.keys())[0])
    exit()

X = X[valid_idx]
sample_ids = sample_ids[valid_idx]
y = np.array([label_dict[sid] for sid in sample_ids])

print(f"Final samples : {len(y)}")
print(f"ASD cases     : {y.sum()}")
print(f"Controls      : {len(y) - y.sum()}")
print(f"Class balance : {np.bincount(y)}")

# ─── SANITY CHECKS ────────────────────────────────────────────────────────────
assert len(X) == len(y), "Mismatch between X and y sizes"
assert not np.isnan(X).any(), "NaN values in X"
print("[INFO] Data OK")

# ─── MODEL DEFINITIONS ────────────────────────────────────────────────────────
# All classifiers are wrapped in Pipelines with StandardScaler for fair comparison.
# class_weight="balanced" used on all models that support it to handle class imbalance.

MODELS = {
    "LogisticRegression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=10000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ]),
    "SVM_RBF": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(
            kernel="rbf",
            probability=True,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ]),
    "RandomForest": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=300,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ]),
    "GradientBoosting": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=4,
            random_state=RANDOM_STATE
        ))
    ]),
    "MLP": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(256, 128),
            max_iter=500,
            early_stopping=True,
            random_state=RANDOM_STATE
        ))
    ]),
}

if XGBOOST_AVAILABLE:
    # scale_pos_weight handles class imbalance for XGBoost
    pos_weight = (len(y) - y.sum()) / y.sum()
    MODELS["XGBoost"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            use_label_encoder=False,
            random_state=RANDOM_STATE,
            n_jobs=-1
        ))
    ])

if LGBM_AVAILABLE:
    MODELS["LightGBM"] = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1
        ))
    ])

# ─── CROSS-VALIDATION LOOP ────────────────────────────────────────────────────
print(f"\n[INFO] Running {N_SPLITS}-fold stratified CV on {len(MODELS)} models...\n")

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

# Aggregated storage per model
results = {}          # model_name → dict of metric lists
fp_trackers = {}      # model_name → defaultdict(int)
fp_prob_trackers = {} # model_name → defaultdict(list)
all_outputs = {}      # model_name → {probs, true, preds}

for model_name in MODELS:
    results[model_name] = {
        "acc": [], "auc": [], "f1": [],
        "precision": [], "recall": [], "fp_ratio": []
    }
    fp_trackers[model_name] = defaultdict(int)
    fp_prob_trackers[model_name] = defaultdict(list)
    all_outputs[model_name] = {"probs": [], "true": [], "preds": []}

for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
    print(f"── Fold {fold}/{N_SPLITS} ─────────────────────────────────────────")
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    for model_name, pipe in MODELS.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]

        # ── False Positive tracking ──────────────────────────────────────
        fp_mask = (y_pred == 1) & (y_test == 0)
        fp_indices = np.where(fp_mask)[0]

        for idx in fp_indices:
            global_idx = test_idx[idx]
            sid = sample_ids[global_idx]
            fp_trackers[model_name][sid] += 1
            fp_prob_trackers[model_name][sid].append(y_prob[idx])

        fp_probs = y_prob[fp_mask]

        # High-confidence FP: above median predicted probability
        threshold_50 = np.percentile(y_prob, 50)
        high_conf_fp = np.sum(fp_probs >= threshold_50)
        total_fp = len(fp_probs)
        fp_ratio = high_conf_fp / total_fp if total_fp > 0 else 0.0

        # ── Metrics ──────────────────────────────────────────────────────
        acc  = accuracy_score(y_test, y_pred)
        auc_ = roc_auc_score(y_test, y_prob)
        f1   = f1_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred)

        results[model_name]["acc"].append(acc)
        results[model_name]["auc"].append(auc_)
        results[model_name]["f1"].append(f1)
        results[model_name]["precision"].append(prec)
        results[model_name]["recall"].append(rec)
        results[model_name]["fp_ratio"].append(fp_ratio)

        all_outputs[model_name]["probs"].extend(y_prob)
        all_outputs[model_name]["true"].extend(y_test)
        all_outputs[model_name]["preds"].extend(y_pred)

        print(
            f"  [{model_name:20s}] "
            f"Acc={acc:.3f} | AUC={auc_:.3f} | F1={f1:.3f} | "
            f"Prec={prec:.3f} | Rec={rec:.3f} | FP_ratio={fp_ratio:.3f}"
        )

print("\n")

# ─── SUMMARY TABLE ────────────────────────────────────────────────────────────
print("=" * 80)
print("  FINAL CROSS-VALIDATION SUMMARY")
print("=" * 80)

summary_rows = []
for model_name, metrics in results.items():
    row = {"Model": model_name}
    for metric, values in metrics.items():
        row[f"{metric}_mean"] = np.mean(values)
        row[f"{metric}_std"]  = np.std(values)
    summary_rows.append(row)

summary_df = pd.DataFrame(summary_rows)
summary_df = summary_df.sort_values("f1_mean", ascending=False)

# Pretty print
print(f"\n{'Model':<22} {'F1':>8} {'AUC':>8} {'Precision':>10} {'Recall':>8} {'Accuracy':>10} {'FP_Ratio':>10}")
print("-" * 80)
for _, row in summary_df.iterrows():
    print(
        f"{row['Model']:<22} "
        f"{row['f1_mean']:.3f}±{row['f1_std']:.3f}  "
        f"{row['auc_mean']:.3f}±{row['auc_std']:.3f}  "
        f"{row['precision_mean']:.3f}±{row['precision_std']:.3f}    "
        f"{row['recall_mean']:.3f}±{row['recall_std']:.3f}  "
        f"{row['acc_mean']:.3f}±{row['acc_std']:.3f}    "
        f"{row['fp_ratio_mean']:.3f}±{row['fp_ratio_std']:.3f}"
    )

summary_df.to_csv(os.path.join(OUTPUT_DIR, "model_comparison_summary.csv"), index=False)
print(f"\n[INFO] Summary CSV saved.")

# ─── FALSE POSITIVE ANALYSIS (PER MODEL) ─────────────────────────────────────
print("\n" + "=" * 80)
print("  FALSE POSITIVE ANALYSIS (PER MODEL)")
print("=" * 80)

fp_dfs = {}

for model_name in MODELS:
    fp_tracker = fp_trackers[model_name]
    fp_prob_tracker = fp_prob_trackers[model_name]

    fp_summary = []
    for sid, count in fp_tracker.items():
        avg_prob  = np.mean(fp_prob_tracker[sid])
        max_prob  = np.max(fp_prob_tracker[sid])
        min_prob  = np.min(fp_prob_tracker[sid])
        std_prob  = np.std(fp_prob_tracker[sid])
        fp_summary.append((sid, count, avg_prob, max_prob, min_prob, std_prob))

    fp_df = pd.DataFrame(
        fp_summary,
        columns=["sample_id", "fp_count", "avg_prob", "max_prob", "min_prob", "std_prob"]
    )
    fp_df = fp_df.sort_values("fp_count", ascending=False)
    fp_df["model"] = model_name

    always_fp = fp_df[fp_df["fp_count"] == N_SPLITS]

    print(f"\n[{model_name}]")
    print(f"  Total unique FP samples   : {len(fp_df)}")
    print(f"  FP in ALL {N_SPLITS} folds (persistent): {len(always_fp)}")
    print(f"  Top 5 recurring FPs:")
    print(fp_df.head(5).to_string(index=False))

    fp_df.to_csv(os.path.join(OUTPUT_DIR, f"fp_analysis_{model_name}.csv"), index=False)
    always_fp.to_csv(os.path.join(OUTPUT_DIR, f"always_fp_{model_name}.csv"), index=False)

    fp_dfs[model_name] = fp_df

# ─── CROSS-MODEL FP OVERLAP ───────────────────────────────────────────────────
print("\n" + "=" * 80)
print("  CROSS-MODEL FP OVERLAP ANALYSIS")
print("=" * 80)

# Samples that appear as FP in every model
sets_of_fps = [set(fp_dfs[m]["sample_id"]) for m in MODELS]
common_fps = sets_of_fps[0].intersection(*sets_of_fps[1:])

print(f"\nSamples flagged as FP by ALL {len(MODELS)} models: {len(common_fps)}")

if len(common_fps) > 0:
    common_fp_rows = []
    for sid in common_fps:
        row = {"sample_id": sid}
        for model_name in MODELS:
            sub = fp_dfs[model_name]
            match = sub[sub["sample_id"] == sid]
            row[f"{model_name}_fp_count"] = match["fp_count"].values[0] if len(match) > 0 else 0
            row[f"{model_name}_avg_prob"]  = match["avg_prob"].values[0] if len(match) > 0 else np.nan
        common_fp_rows.append(row)

    common_fp_df = pd.DataFrame(common_fp_rows).sort_values(
        f"{list(MODELS.keys())[0]}_fp_count", ascending=False
    )
    print(common_fp_df.to_string(index=False))
    common_fp_df.to_csv(os.path.join(OUTPUT_DIR, "cross_model_common_fps.csv"), index=False)
    print(f"[INFO] Cross-model FP CSV saved.")

# ─── FULL PREDICTION CSVS ─────────────────────────────────────────────────────
for model_name in MODELS:
    out = all_outputs[model_name]
    pred_df = pd.DataFrame({
        "sample_id": np.tile(sample_ids, 1),   # note: OOF covers all samples once
        "true":  out["true"],
        "pred":  out["preds"],
        "prob":  out["probs"],
    })

    # Outcome type column (TP/FP/TN/FN)
    def label_outcome(row):
        if row.true == 1 and row.pred == 1: return "TP"
        if row.true == 0 and row.pred == 1: return "FP"
        if row.true == 0 and row.pred == 0: return "TN"
        return "FN"

    pred_df["outcome"] = pred_df.apply(label_outcome, axis=1)
    pred_df.to_csv(os.path.join(OUTPUT_DIR, f"predictions_{model_name}.csv"), index=False)

print(f"\n[INFO] All prediction CSVs saved to: {OUTPUT_DIR}/")

# ─── PLOTS ────────────────────────────────────────────────────────────────────
print("\n[INFO] Generating plots...")

# ── 1. F1 Score Comparison (bar chart with std) ──────────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
models_sorted = summary_df["Model"].tolist()
f1_means = summary_df["f1_mean"].tolist()
f1_stds  = summary_df["f1_std"].tolist()
colors = sns.color_palette("Set2", len(models_sorted))
bars = ax.bar(models_sorted, f1_means, yerr=f1_stds, capsize=5,
              color=colors, edgecolor="black", linewidth=0.7)
ax.set_ylabel("F1 Score")
ax.set_title("F1 Score by Model (5-fold CV, mean ± std)")
ax.set_ylim(0, 1.05)
for bar, mean, std in zip(bars, f1_means, f1_stds):
    ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + std + 0.01,
            f"{mean:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
plt.xticks(rotation=20, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "f1_comparison.png"))
plt.close()

# ── 2. Metric Heatmap ────────────────────────────────────────────────────────
metric_cols = ["f1_mean", "auc_mean", "precision_mean", "recall_mean", "acc_mean"]
heatmap_df = summary_df.set_index("Model")[metric_cols]
heatmap_df.columns = ["F1", "AUC", "Precision", "Recall", "Accuracy"]

fig, ax = plt.subplots(figsize=(9, max(4, len(MODELS) * 0.8 + 1)))
sns.heatmap(
    heatmap_df.astype(float), annot=True, fmt=".3f",
    cmap="YlOrRd", vmin=0.4, vmax=1.0,
    linewidths=0.5, ax=ax
)
ax.set_title("Model Performance Heatmap (CV Mean)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "metric_heatmap.png"))
plt.close()

# ── 3. FP vs TP Probability Distributions (per model) ───────────────────────
n_models = len(MODELS)
fig, axes = plt.subplots(
    (n_models + 1) // 2, 2,
    figsize=(14, 4 * ((n_models + 1) // 2))
)
axes = axes.flatten()

for i, model_name in enumerate(MODELS):
    out = all_outputs[model_name]
    probs = np.array(out["probs"])
    true  = np.array(out["true"])
    preds = np.array(out["preds"])

    fp_probs_arr = probs[(preds == 1) & (true == 0)]
    tp_probs_arr = probs[(preds == 1) & (true == 1)]

    ax = axes[i]
    if len(fp_probs_arr) > 1:
        sns.kdeplot(fp_probs_arr, label=f"FP (n={len(fp_probs_arr)})", ax=ax, fill=True, alpha=0.4, color="red")
    if len(tp_probs_arr) > 1:
        sns.kdeplot(tp_probs_arr, label=f"TP (n={len(tp_probs_arr)})", ax=ax, fill=True, alpha=0.4, color="green")
    ax.set_title(f"{model_name} — FP vs TP Probability")
    ax.set_xlabel("Predicted Probability (ASD)")
    ax.legend()
    ax.grid(alpha=0.3)

# Hide unused axes
for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle("False Positive vs True Positive Probability Distributions", fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fp_vs_tp_distributions.png"), bbox_inches="tight")
plt.close()

# ── 4. Confusion Matrices (per model, aggregated over CV) ────────────────────
fig, axes = plt.subplots(
    (n_models + 1) // 2, 2,
    figsize=(12, 5 * ((n_models + 1) // 2))
)
axes = axes.flatten()

for i, model_name in enumerate(MODELS):
    out = all_outputs[model_name]
    cm = confusion_matrix(out["true"], out["preds"])
    ax = axes[i]
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Control", "ASD"],
        yticklabels=["Control", "ASD"],
        ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"{model_name}\nConfusion Matrix (CV Aggregated)")

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrices.png"))
plt.close()

# ── 5. Confidence Boxplot per Outcome Type (per model) ───────────────────────
fig, axes = plt.subplots(
    (n_models + 1) // 2, 2,
    figsize=(14, 5 * ((n_models + 1) // 2))
)
axes = axes.flatten()

for i, model_name in enumerate(MODELS):
    out = all_outputs[model_name]
    df_tmp = pd.DataFrame({"prob": out["probs"], "true": out["true"], "pred": out["preds"]})
    df_tmp["type"] = df_tmp.apply(label_outcome, axis=1)
    order = ["TP", "FP", "TN", "FN"]
    existing = [t for t in order if t in df_tmp["type"].values]
    palette = {"TP": "#2ecc71", "FP": "#e74c3c", "TN": "#3498db", "FN": "#e67e22"}
    ax = axes[i]
    sns.boxplot(data=df_tmp, x="type", y="prob", order=existing,
                palette={k: palette[k] for k in existing}, ax=ax)
    ax.set_title(f"{model_name} — Confidence by Outcome")
    ax.set_xlabel("Outcome Type")
    ax.set_ylabel("Predicted Probability")
    ax.grid(axis="y", alpha=0.3)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle("Prediction Confidence by Outcome Type (TP / FP / TN / FN)", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "confidence_boxplots.png"))
plt.close()

# ── 6. FP Frequency Distribution per Model ───────────────────────────────────
fig, axes = plt.subplots(
    (n_models + 1) // 2, 2,
    figsize=(14, 4 * ((n_models + 1) // 2))
)
axes = axes.flatten()

for i, model_name in enumerate(MODELS):
    fp_df = fp_dfs[model_name]
    count_dist = fp_df["fp_count"].value_counts().sort_index()
    ax = axes[i]
    ax.bar(count_dist.index.astype(str), count_dist.values, color=sns.color_palette("Set2")[i % 8])
    ax.set_title(f"{model_name} — FP Count Distribution")
    ax.set_xlabel("# Folds as FP")
    ax.set_ylabel("# Samples")
    ax.grid(axis="y", alpha=0.3)
    for x, y_val in zip(count_dist.index, count_dist.values):
        ax.text(str(x), y_val + 0.3, str(y_val), ha="center", fontsize=9)

for j in range(i + 1, len(axes)):
    axes[j].set_visible(False)

plt.suptitle("How Many Folds Was Each FP Sample Flagged?", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fp_frequency_distribution.png"))
plt.close()

# ── 7. Precision-Recall Curves (all models on same plot) ─────────────────────
plt.figure(figsize=(8, 6))
palette_pr = sns.color_palette("tab10", n_colors=len(MODELS))

for idx, model_name in enumerate(MODELS):
    out = all_outputs[model_name]
    precision_vals, recall_vals, _ = precision_recall_curve(out["true"], out["probs"])
    pr_auc_val = auc(recall_vals, precision_vals)
    plt.plot(recall_vals, precision_vals,
             label=f"{model_name} (AUC={pr_auc_val:.3f})",
             color=palette_pr[idx], linewidth=2)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curves (All Models — CV Aggregated)")
plt.legend(loc="lower left", fontsize=9)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "pr_curves_all_models.png"))
plt.close()

# ── 8. FP High-Confidence Ratio Comparison ───────────────────────────────────
plt.figure(figsize=(9, 5))
fp_ratio_means = [np.mean(results[m]["fp_ratio"]) for m in MODELS]
fp_ratio_stds  = [np.std(results[m]["fp_ratio"]) for m in MODELS]
model_names_list = list(MODELS.keys())
bars = plt.bar(model_names_list, fp_ratio_means, yerr=fp_ratio_stds,
               capsize=5, color=sns.color_palette("Set1", len(MODELS)),
               edgecolor="black", linewidth=0.7)
plt.ylabel("High-Confidence FP Ratio")
plt.title("High-Confidence FP Ratio per Model\n(FP with probability ≥ 50th percentile / total FP)")
plt.xticks(rotation=20, ha="right")
for bar, mean, std in zip(bars, fp_ratio_means, fp_ratio_stds):
    plt.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + std + 0.005,
             f"{mean:.3f}", ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "fp_confidence_ratio.png"))
plt.close()

print(f"\n[INFO] All plots saved to: {OUTPUT_DIR}/")
print("\n[DONE] Multi-model classifier complete.")
