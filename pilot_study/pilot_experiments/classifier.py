"""Multiple instance learning setup, build per sample bags(50 bags with 500 sequences) where the label corresponds
to the sample id for autism classification"""
from collections import defaultdict
import numpy as np
import pandas as pd
import os
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score

#load the files
embeddings = np.load("variant_embeddings.npy", allow_pickle=True)
sample_id = np.load("sample_ids.npy", allow_pickle=True) #embedding indices, fix this for pipeline , keep the basename
variant_id = np.load("variant_ids.npy", allow_pickle=True)

print(embeddings.shape, sample_id.shape)

#map the sample_ids in embeddings to the subject_sp_id
FASTA_DIR = "../fasta"

#List FASTA files in deterministic order, similar to embedding generation from fasta sequences
fasta_files = sorted(
    f for f in os.listdir(FASTA_DIR)
    if f.endswith((".fa", ".fasta"))
)

#Extract subject_sp_id from filenames
sp_ids = [os.path.splitext(f)[0] for f in fasta_files]

print(len(sp_ids))
print(sp_ids[:5])

#Build mapping explicitly
sample_map_df = pd.DataFrame({
    "sample_id": range(len(sp_ids)),
    "subject_sp_id": sp_ids
})
print(sample_map_df.head())



#ASD diagnosis sample labels i.e. ASD -> subject_sp_id
reg = pd.read_csv("/SPARKDataRelease_2025-12-15/individuals_registration-2025-12-15.csv")

labels_df = reg[['subject_sp_id','asd']].copy()
labels_df["ASD"] = labels_df["asd"].astype(int)
labels_df = labels_df[["subject_sp_id", "ASD"]]

#join between sample_id, subject_spid and asd
sample_labels_df = sample_map_df.merge(labels_df,
                                       on="subject_sp_id",
                                       how="inner"
                                    ).sort_values("sample_id")

print(sample_labels_df.head())
print("Num samples with labels:", len(sample_labels_df))

# keep only samples with valid ASD labels
final_samples = sample_labels_df.dropna(subset=["ASD"]).reset_index(drop=True)
print("Final sample count:", len(final_samples)) #48 samples only out of 50, as two don't have ASD labels



#create bags for multiple instance learning
bags = defaultdict(list) #empty list for a key that doesn't exist
for emb, sid in zip(embeddings, sample_id):
    bags[sid].append(emb)

assert all(len(bags[sid]) == 500 for sid in bags)

#mean pooling using valid sample ids
X = np.stack([
    np.mean(bags[sid], axis=0)
    for sid in final_samples.sample_id
])

#Y-labels
y = final_samples["ASD"].astype(int).values

assert X.shape[0] == y.shape[0] == 48
assert set(np.unique(y)).issubset({0, 1})

print("ASD cases:", y.sum())
print("Controls:", len(y) - y.sum())

#train and evaluate
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

accs, aucs, f1s = [], [], []

pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", LogisticRegression(
        penalty="l2",
        C=1.0,
        max_iter=1000,
        class_weight="balanced"  # important for ASD imbalance
    ))
])

for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]

    accs.append(accuracy_score(y_test, y_pred))
    aucs.append(roc_auc_score(y_test, y_prob))
    f1s.append(f1_score(y_test, y_pred))

    print(
        f"Fold {fold} | "
        f"Acc={accs[-1]:.3f} | "
        f"AUC={aucs[-1]:.3f} | "
        f"F1={f1s[-1]:.3f}"
    )

print("\n=== Mean CV Performance ===")
print(f"Accuracy : {np.mean(accs):.3f} ± {np.std(accs):.3f}")
print(f"ROC-AUC  : {np.mean(aucs):.3f} ± {np.std(aucs):.3f}")
print(f"F1-score : {np.mean(f1s):.3f} ± {np.std(f1s):.3f}")


y_perm = np.random.permutation(y)

aucs_perm = []
for train_idx, test_idx in skf.split(X, y_perm):
    pipe.fit(X[train_idx], y_perm[train_idx])
    probs = pipe.predict_proba(X[test_idx])[:, 1]
    aucs_perm.append(roc_auc_score(y_perm[test_idx], probs))

print("Permuted-label AUC:", np.mean(aucs_perm))