"""Base classifier for 5k samples to predict autism vs no autism"""

import numpy as np
import pandas as pd
import os

from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score
from sklearn.metrics import precision_recall_curve, auc
from sklearn.metrics import confusion_matrix
from collections import defaultdict

import matplotlib.pyplot as plt
import seaborn as sns

plt.rcParams["figure.dpi"] = 150
# Create output directory
output_dir = "../analysis/transformer_hier_aggr_256_5k_results_12_May" #update this with the desired output directory name
os.makedirs(output_dir, exist_ok=True)

# Load sample embeddings (.npz + .h5 support)
file = "/mnt/data/shyam/sarthak/SPARK_DAFT/hier_transformer/runs_256_flank/sample_hier_cls_Aggr_256_5k.h5" #update this with the file name of the extracted representations
file_name = os.path.basename(file)
output_name = file_name.replace(".h5", ".csv")

# JOIN them together to create the full save path
save_path = os.path.join(output_dir, output_name)

print("[INFO]")
print(f"[INFO] Loading sample embeddings : {file_name}")

ext = os.path.splitext(file)[1]

if ext == ".npz":
    data = np.load(file, allow_pickle=True)
    X = data["X"]
    sample_ids = data["sample_ids"]

elif ext in [".h5", ".hdf5"]:
    import h5py
    with h5py.File(file, "r") as f:
        print("Available keys:", list(f.keys()))

        # Correct key based on your file
        X = f["representations"][:]
        sample_ids = f["sample_ids"][:]

else:
    raise ValueError(f"Unsupported file format: {ext}")


# sample_ids (bytes → string)
sample_ids = [
    sid.decode("utf-8") if isinstance(sid, (bytes, np.bytes_)) else str(sid)
    for sid in sample_ids
]
sample_ids = np.array([sid.replace(".gvcf", "") for sid in sample_ids])

# Debug sanity check
print("X shape:", X.shape)
print("Num samples:", len(sample_ids))
print("Nan count:", np.isnan(X).sum())

# Load labels (external CSV)
print("[INFO] Loading labels...")

reg = pd.read_csv(
    "/mnt/data/shyam/sarthak/SPARK_DAFT/SPARKDataRelease_2025-12-15/individuals_registration-2025-12-15.csv"
)

labels_df = reg[['subject_sp_id', 'asd']].copy()
labels_df["ASD"] = labels_df["asd"].astype(int)

label_dict = {
    str(k): int(v)
    for k, v in zip(labels_df["subject_sp_id"], labels_df["ASD"])
}

# Align X and y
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

print("Final samples:", len(y))
print("ASD cases:", y.sum())
print("Controls:", len(y) - y.sum())
print("Class balance:", np.bincount(y))


# Sanity checks
print("[INFO] Running sanity checks...")

assert len(X) == len(y)
assert not np.isnan(X).any()

print("Data OK")

# Model training (5-fold CV)
print("[INFO] Training model...")

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

accs, aucs, f1s = [], [], []

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(
        max_iter=10000,
        class_weight="balanced"
    ))
])

all_probs = []
all_true = []
all_preds = []
fp_ratios = [] #false positives ratio
fp_tracker = defaultdict(int) #counts fp occurrences
fp_probs_tracker = defaultdict(list) #store probs

for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):

    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test) #predicition
    y_prob = pipe.predict_proba(X_test)[:, 1] #probabilities

    #identify false positives and store the samples which are frequently fp across folds
    fp_mask = (y_pred == 1) & (y_test == 0)

    fp_indices = np.where(fp_mask)[0]

    for idx in fp_indices:
        global_idx = test_idx[idx]  # map back to original dataset index
        sid = sample_ids[global_idx]

        fp_tracker[sid] += 1
        fp_probs_tracker[sid].append(y_prob[idx])

    fp_probs = y_prob[fp_mask]
    print("False positive probabilities:", fp_probs[:10])

    #compute 50th and 90 th percentiles
    threshold_50 = np.percentile(y_prob, 50)
    threshold_90 = np.percentile(y_prob, 90)

    #count high confidence False positives
    high_conf_fp = np.sum(fp_probs >= threshold_50)
    total_fp = len(fp_probs)

    if total_fp > 0:
        ratio = high_conf_fp / total_fp
    else:
        ratio = 0

    print(f"Fold {fold} | High-confidence FP ratio: {ratio:.3f}")

    fp_ratios.append(ratio)
    accs.append(accuracy_score(y_test, y_pred))
    aucs.append(roc_auc_score(y_test, y_prob))
    f1s.append(f1_score(y_test, y_pred))

    all_probs.extend(y_prob)
    all_true.extend(y_test)
    all_preds.extend(y_pred)

    print(
        f"Fold {fold} | "
        f"Acc={accs[-1]:.3f} | "
        f"AUC={aucs[-1]:.3f} | "
        f"F1={f1s[-1]:.3f}"
    )

print("\n[INFO] Analyzing False Positive Consistency...")

fp_summary = []

for sid, count in fp_tracker.items():
    avg_prob = np.mean(fp_probs_tracker[sid])
    fp_summary.append((sid, count, avg_prob))

# Convert to DataFrame
fp_df = pd.DataFrame(fp_summary, columns=["sample_id", "fp_count", "avg_prob"])

# Sort by most frequent FP
fp_df = fp_df.sort_values(by="fp_count", ascending=False)

print("\nTop False Positive Samples:")
print(fp_df.head(10))

# Save results
fp_df.to_csv("fp_analysis.csv", index=False)

#always false positive samples
always_fp = fp_df[fp_df["fp_count"] == 5]

print("\nSamples that are FP in ALL folds:")
print(always_fp)

always_fp.to_csv("always_fp_samples.csv", index=False)

#fp ratio analysis
print("\n=== FP Confidence Analysis ===")
print(f"High-confidence FP ratio: {np.mean(fp_ratios):.3f} ± {np.std(fp_ratios):.3f}")

# Final metrics
print("\n=== Mean CV Performance ===")
print(f"Accuracy : {np.mean(accs):.3f} ± {np.std(accs):.3f}")
print(f"ROC-AUC  : {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
print(f"F1-score : {np.mean(f1s):.3f} ± {np.std(f1s):.3f}")

# save predictions
pred_df = pd.DataFrame({
    "sample_id": sample_ids,
    "true": all_true,
    "pred": all_preds,
    "prob": all_probs
})

#change this with the file name
pred_df.to_csv(save_path, index=False)
print(f"[INFO] Predictions saved to: {save_path}")



##PLOTS

# 1) KDE plot of predicted probabilities for both ASD and control
plt.figure()
sns.kdeplot(np.array(all_probs)[np.array(all_true)==0], label="Control")
sns.kdeplot(np.array(all_probs)[np.array(all_true)==1], label="ASD")
plt.xlabel("Predicted Probability (ASD)")
plt.title("Probability Distribution by True Label")
plt.legend()
plt.grid()

# plt.savefig(os.path.join(output_dir, "prob_distribution.png"))
plt.close()

# 2) False positive vs True Positive Distribution Histogram
fp_probs = np.array(all_probs)[(np.array(all_preds)==1) & (np.array(all_true)==0)]
tp_probs = np.array(all_probs)[(np.array(all_preds)==1) & (np.array(all_true)==1)]

plt.figure()
sns.kdeplot(fp_probs, label="False Positives")
sns.kdeplot(tp_probs, label="True Positives")
plt.legend()
plt.title("FP vs TP Probability Distribution")

# plt.savefig(os.path.join(output_dir, "fp_vs_tp.png"))
plt.close()


# 3) Boxplot of Probabilities by Outcome Type
df = pd.DataFrame({
    "prob": all_probs,
    "true": all_true,
    "pred": all_preds
})

def label(row):
    if row.true==1 and row.pred==1: return "TP"
    if row.true==0 and row.pred==1: return "FP"
    if row.true==0 and row.pred==0: return "TN"
    return "FN"

df["type"] = df.apply(label, axis=1)

plt.figure()
sns.boxplot(data=df, x="type", y="prob")
plt.title("Prediction Confidence by Outcome Type")

# plt.savefig(os.path.join(output_dir, "confidence_boxplot.png"))
plt.close()


# Confusion matrix
print("\n[INFO] Computing Confusion Matrix...")

cm = confusion_matrix(all_true, all_preds)

print("Confusion Matrix:")
print(cm)

plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Control", "ASD"],
            yticklabels=["Control", "ASD"])

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix (CV Aggregated)")

# plt.savefig(os.path.join(output_dir, "confusion_matrix.png"))
plt.close()


# PR Curve
print("\n[INFO] Computing PR curve...")

precision, recall, _ = precision_recall_curve(all_true, all_probs)
pr_auc = auc(recall, precision)

print("PR-AUC:", pr_auc)

plt.figure()
plt.plot(recall, precision, label=f"PR-AUC = {pr_auc:.3f}")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve (CV)")
plt.legend()
plt.grid()
# plt.savefig(os.path.join(output_dir, "pr_curve.png"))
plt.close()


# Permutation test
print("\n[INFO] Running permutation test...")

y_perm = np.random.permutation(y)

aucs_perm = []

for train_idx, test_idx in skf.split(X, y_perm):
    pipe.fit(X[train_idx], y_perm[train_idx])
    probs = pipe.predict_proba(X[test_idx])[:, 1]
    aucs_perm.append(roc_auc_score(y_perm[test_idx], probs))

print("Permuted-label AUC:", np.mean(aucs_perm))
