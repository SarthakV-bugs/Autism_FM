"""
pc1_confounding_audit.py
========================
Rigorous pipeline to test whether model performance is driven by
a dominant PC (suspected population structure / ancestry confound)
rather than true ASD biology.

Designed to be run on a single flank at a time, then aggregated
across flanks using the summary table at the end.

Usage:
    python pc1_confounding_audit.py

To run across multiple flanks, see the bottom of this file.

Authors: Sarthak (IBAB, 2025)
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import h5py

from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, f1_score
from scipy.stats import pearsonr

plt.rcParams["figure.dpi"] = 150
plt.rcParams["figure.figsize"] = (7, 5)

# =============================================================================
# CONFIGURATION — edit per flank
# =============================================================================

CONFIG = {
    # Path to the sample-level embedding file (.h5 or .npz)
    "embedding_file": "/mnt/data/shyam/sarthak/SPARK_DAFT/transformer_runs_128_apr_08/sample_transformer_Aggr_128_5k.h5",

    # H5 key for representations (check with h5py if unsure)
    "h5_repr_key": "representations",
    "h5_ids_key":  "sample_ids",

    # Registration CSV with subject_sp_id and asd columns
    "labels_file": "/mnt/data/shyam/sarthak/SPARK_DAFT/SPARKDataRelease_2025-12-15/individuals_registration-2025-12-15.csv",

    # Name for this run — used in output directory and summary table
    "flank_name": "sample_transformer_Aggr_128_5k.h5",

    # Output directory
    "output_dir": "/mnt/data/shyam/sarthak/SPARK_DAFT/analysis/pc1_audit_transformer_aggr_128_5k",

    # Cross-validation settings
    "n_folds":     5,
    "random_seed": 42,

    # PCA settings
    "n_pca_components": 20,     # how many PCs to compute total
    "n_pcs_to_plot":    10,     # how many to show on scree plot

    # PC removal sweep — which k values to test
    "removal_k_values": [1, 3, 5, 10],

    # Optional biological features to correlate with PC1.
    # Set to None if not available. Otherwise pass a dict:
    # {"variant_count": array_of_shape_(n_samples,), "lgd_count": ..., ...}
    "biological_features": None,
}

# =============================================================================
# DATA LOADING
# =============================================================================

def load_data(cfg):
    """
    Load sample embeddings and align with labels from registration CSV.

    Returns
    -------
    X          : np.ndarray, shape (n_samples, 1280)
    y          : np.ndarray, shape (n_samples,), dtype int  (1=ASD, 0=Control)
    sample_ids : np.ndarray of str
    """
    print(f"\n{'='*60}")
    print(f"[DATA] Loading embeddings: {os.path.basename(cfg['embedding_file'])}")

    ext = os.path.splitext(cfg["embedding_file"])[1]

    if ext == ".npz":
        data       = np.load(cfg["embedding_file"], allow_pickle=True)
        X          = data["X"]
        sample_ids = data["sample_ids"]

    elif ext in [".h5", ".hdf5"]:
        with h5py.File(cfg["embedding_file"], "r") as f:
            X          = f[cfg["h5_repr_key"]][:]
            sample_ids = f[cfg["h5_ids_key"]][:]
    else:
        raise ValueError(f"Unsupported format: {ext}")

    # Decode bytes → str, strip .gvcf suffix
    sample_ids = [
        sid.decode("utf-8") if isinstance(sid, (bytes, np.bytes_)) else str(sid)
        for sid in sample_ids
    ]
    sample_ids = np.array([sid.replace(".gvcf", "") for sid in sample_ids])

    print(f"[DATA] Embeddings shape: {X.shape}")
    assert not np.isnan(X).any(), "NaNs found in embeddings — check extract.py"

    # Load labels
    print(f"[DATA] Loading labels: {os.path.basename(cfg['labels_file'])}")
    reg              = pd.read_csv(cfg["labels_file"], low_memory=False)
    labels_df        = reg[["subject_sp_id", "asd"]].copy()
    labels_df["ASD"] = labels_df["asd"].astype(int)
    label_dict       = {
        str(k): int(v)
        for k, v in zip(labels_df["subject_sp_id"], labels_df["ASD"])
    }

    # Align
    valid_idx  = [i for i, sid in enumerate(sample_ids) if sid in label_dict]
    X          = X[valid_idx]
    sample_ids = sample_ids[valid_idx]
    y          = np.array([label_dict[sid] for sid in sample_ids])

    print(f"[DATA] Final: {len(y)} samples  |  ASD={y.sum()}  Control={(y==0).sum()}")
    return X, y, sample_ids


# =============================================================================
# PHASE 1 — PCA ANALYSIS
# =============================================================================

def phase1_pca(X, y, cfg):
    """
    Compute PCA on standardised embeddings, visualise structure,
    and return PCA object + transformed coordinates.

    WHY: We want to know how much variance is explained by each PC,
    whether a single axis dominates, and whether that axis separates
    ASD from control (which would suggest confounding, not biology).

    Returns
    -------
    pca        : fitted PCA object
    X_scaled   : standardised embeddings (used for all downstream steps)
    X_pca      : PCA-transformed embeddings, shape (n, n_components)
    """
    print(f"\n{'='*60}")
    print("[PHASE 1] PCA Analysis")

    out = cfg["output_dir"]
    n   = cfg["n_pca_components"]

    # Standardise — required before PCA so all 1280 dims contribute equally
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Fit PCA
    pca   = PCA(n_components=n, random_state=cfg["random_seed"])
    X_pca = pca.fit_transform(X_scaled)

    evr = pca.explained_variance_ratio_

    print(f"[PHASE 1] Explained variance (first {min(5,n)} PCs):")
    for i, v in enumerate(evr[:5]):
        print(f"  PC{i+1}: {100*v:.2f}%")
    print(f"  PC1 dominance check: {'WARNING — PC1 > 50%' if evr[0] > 0.5 else 'OK — PC1 < 50%'}")

    # --- Plot 1a: Scree plot ---
    k    = min(cfg["n_pcs_to_plot"], n)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].bar(range(1, k+1), 100*evr[:k], color="#378add", alpha=0.85)
    axes[0].set_xlabel("Principal Component")
    axes[0].set_ylabel("Variance Explained (%)")
    axes[0].set_title("Scree plot")
    axes[0].axhline(y=100*evr[0], color="red", linestyle="--",
                    alpha=0.5, label=f"PC1 = {100*evr[0]:.1f}%")
    axes[0].legend(fontsize=9)

    axes[1].plot(range(1, k+1), 100*np.cumsum(evr[:k]), "o-", color="#378add")
    axes[1].set_xlabel("Number of PCs")
    axes[1].set_ylabel("Cumulative Variance (%)")
    axes[1].set_title("Cumulative explained variance")
    axes[1].axhline(y=95, color="gray", linestyle="--", alpha=0.5, label="95%")
    axes[1].legend(fontsize=9)

    plt.suptitle(f"PCA — {cfg['flank_name']}", fontsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "phase1_scree_plot.png"))
    plt.close()

    # --- Plot 1b: PC1 vs PC2 coloured by ASD label ---
    fig, ax = plt.subplots(figsize=(7, 6))
    for label_val, color, name in [(0, "#1d9e75", "Control"), (1, "#d85a30", "ASD")]:
        mask = y == label_val
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   c=color, alpha=0.35, s=8, label=f"{name} (n={mask.sum()})")
    ax.set_xlabel(f"PC1 ({100*evr[0]:.1f}% var)")
    ax.set_ylabel(f"PC2 ({100*evr[1]:.1f}% var)")
    ax.set_title(f"PC1 vs PC2 — coloured by label\n{cfg['flank_name']}")
    ax.legend(markerscale=2, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "phase1_pca_by_label.png"))
    plt.close()

    # Save PC coordinates
    pc_df = pd.DataFrame(
        X_pca,
        columns=[f"pc{i+1}" for i in range(n)]
    )
    pc_df.insert(0, "label", y)
    pc_df.to_csv(os.path.join(out, "phase1_pca_coords.csv"), index=False)

    print("[PHASE 1] Done — plots and coords saved.")
    return pca, X_scaled, X_pca


# =============================================================================
# SHARED UTILITY — cross-validated evaluation
# =============================================================================

def cv_evaluate(X_feat, y, cfg, label=""):
    """
    Run 5-fold stratified CV with logistic regression.
    Returns mean AUC, std AUC, mean F1, std F1, and all fold probabilities.

    WHY: We use CV throughout so every result is comparable —
    same folds, same classifier, only the features change.
    """
    skf  = StratifiedKFold(n_splits=cfg["n_folds"], shuffle=True,
                           random_state=cfg["random_seed"])
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    LogisticRegression(max_iter=10000, class_weight="balanced"))
    ])

    aucs, f1s = [], []
    all_probs = np.zeros(len(y))
    all_preds = np.zeros(len(y), dtype=int)

    for train_idx, test_idx in skf.split(X_feat, y):
        pipe.fit(X_feat[train_idx], y[train_idx])
        probs = pipe.predict_proba(X_feat[test_idx])[:, 1]
        preds = pipe.predict(X_feat[test_idx])

        aucs.append(roc_auc_score(y[test_idx], probs))
        f1s.append(f1_score(y[test_idx], preds))

        all_probs[test_idx] = probs
        all_preds[test_idx] = preds

    result = {
        "label":     label,
        "auc_mean":  np.mean(aucs),
        "auc_std":   np.std(aucs),
        "f1_mean":   np.mean(f1s),
        "f1_std":    np.std(f1s),
        "all_probs": all_probs,
        "all_preds": all_preds,
    }

    print(f"  [{label}] AUC={result['auc_mean']:.3f} ±{result['auc_std']:.3f}  "
          f"F1={result['f1_mean']:.3f} ±{result['f1_std']:.3f}")

    return result


# =============================================================================
# PHASE 2 — BASELINE MODEL
# =============================================================================

def phase2_baseline(X_scaled, y, cfg):
    """
    Train logistic regression on the full standardised embeddings.

    WHY: This is the reference point. All subsequent experiments
    compare against this number to quantify how much performance
    is gained or lost by changing the feature space.

    Returns
    -------
    result : dict with AUC, F1, and per-sample probabilities
    """
    print(f"\n{'='*60}")
    print("[PHASE 2] Baseline Model — full embeddings (1280 dims)")

    result = cv_evaluate(X_scaled, y, cfg, label="Baseline (full embeddings)")
    return result


# =============================================================================
# PHASE 3 — PC1 SUFFICIENCY TEST
# =============================================================================

def phase3_pc1_sufficiency(X_pca, y, cfg):
    """
    Train using ONLY PC1 as the feature (a single scalar per sample).

    WHY: If PC1 alone achieves similar AUC to the full 1280-dim model,
    it means the classifier is almost entirely relying on PC1 — which
    is the confound. This is the sufficiency test.

    Returns
    -------
    result : dict with AUC, F1
    """
    print(f"\n{'='*60}")
    print("[PHASE 3] PC1 Sufficiency Test — train on PC1 only")

    X_pc1  = X_pca[:, 0:1]   # shape (n, 1) — just PC1
    result = cv_evaluate(X_pc1, y, cfg, label="PC1 only")
    return result


# =============================================================================
# PHASE 4 — PC1 REMOVAL (NECESSITY TEST)
# =============================================================================

def project_out_pcs(X_scaled, pca, k):
    """
    Remove the top-k PC directions from X_scaled via orthogonal projection.

    For each sample x:
        x_clean = x - (x · V^T) · V
    where V = pca.components_[:k]  (shape: k × 1280)

    WHY: If the model relied on PC1 for its signal, removing PC1
    should collapse performance toward chance. This tests whether
    PC1 is NECESSARY for the model to work.

    Note: pca.components_ rows are unit vectors (orthonormal),
    so this is an exact orthogonal projection.
    """
    V      = pca.components_[:k]             # (k, 1280)
    scores = X_scaled @ V.T                  # (n, k) — coordinates along each PC
    X_proj = scores @ V                      # (n, 1280) — the confound component
    return X_scaled - X_proj                 # (n, 1280) — residual


def phase4_pc1_removal(X_scaled, pca, y, cfg):
    """
    Remove PC1 from embeddings and evaluate what remains.

    Returns
    -------
    result : dict with AUC, F1
    """
    print(f"\n{'='*60}")
    print("[PHASE 4] PC1 Necessity Test — remove PC1 and train on residual")

    X_clean = project_out_pcs(X_scaled, pca, k=1)

    # Sanity check — how much variance remains along PC1?
    pca_check = PCA(n_components=1, random_state=42)
    pca_check.fit(X_clean)
    print(f"  Variance along PC1 direction after removal: "
          f"{100*pca_check.explained_variance_ratio_[0]:.4f}%  (target: ~0%)")

    result = cv_evaluate(X_clean, y, cfg, label="PC1 removed (residual)")
    return result


# =============================================================================
# PHASE 5 — TOP-K PC REMOVAL SWEEP
# =============================================================================

def phase5_topk_removal(X_scaled, pca, y, cfg):
    """
    Sweep over multiple k values, removing the top-k PCs each time.

    WHY: If performance only collapses when PC1 is removed (not PC2, PC3...),
    that confirms PC1 is the specific confound rather than a generic
    embedding property. If performance keeps dropping as we remove more PCs,
    the signal is broadly distributed.

    Returns
    -------
    results : list of dicts, one per k value
    """
    print(f"\n{'='*60}")
    print("[PHASE 5] Top-k PC Removal Sweep")

    results = []
    k_values = cfg["removal_k_values"]

    for k in k_values:
        total_var_removed = 100 * pca.explained_variance_ratio_[:k].sum()
        print(f"\n  Removing PC1–{k}  ({total_var_removed:.1f}% variance removed)")
        X_clean = project_out_pcs(X_scaled, pca, k=k)
        res     = cv_evaluate(X_clean, y, cfg, label=f"Remove PC1–{k}")
        res["k"] = k
        res["var_removed_pct"] = total_var_removed
        results.append(res)

    # Plot AUC vs k
    out = cfg["output_dir"]
    ks   = [r["k"]        for r in results]
    aucs = [r["auc_mean"] for r in results]
    stds = [r["auc_std"]  for r in results]

    fig, ax = plt.subplots()
    ax.errorbar(ks, aucs, yerr=stds, fmt="o-", color="#378add",
                capsize=4, linewidth=1.5)
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Chance (0.50)")
    ax.set_xlabel("Number of PCs removed")
    ax.set_ylabel("ROC-AUC")
    ax.set_title(f"AUC vs PCs removed — {cfg['flank_name']}")
    ax.set_xticks(ks)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "phase5_auc_vs_k_removed.png"))
    plt.close()

    return results


# =============================================================================
# PHASE 6 — PREDICTION GEOMETRY
# =============================================================================

def phase6_prediction_geometry(X_pca, y, baseline_result, pca, cfg):
    """
    Visualise where in PCA space the model assigns high ASD probability,
    and where false positives concentrate.

    WHY: If predictions are spatially organised along PC1, the model
    is using PC1 as its primary decision axis — confirming confounding.
    If FPs cluster in a specific PCA region, that region is the problem.
    """
    print(f"\n{'='*60}")
    print("[PHASE 6] Prediction Geometry — PCA coloured by probability / FPs")

    out       = cfg["output_dir"]
    probs     = baseline_result["all_probs"]
    preds     = baseline_result["all_preds"]
    evr       = pca.explained_variance_ratio_

    fp_mask   = (preds == 1) & (y == 0)   # predicted ASD, actually control
    tp_mask   = (preds == 1) & (y == 1)

    # --- Plot 6a: PCA coloured by predicted probability ---
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(X_pca[:, 0], X_pca[:, 1],
                    c=probs, cmap="RdYlGn_r", alpha=0.5, s=8, vmin=0, vmax=1)
    plt.colorbar(sc, ax=ax, label="Predicted P(ASD)")
    ax.set_xlabel(f"PC1 ({100*evr[0]:.1f}% var)")
    ax.set_ylabel(f"PC2 ({100*evr[1]:.1f}% var)")
    ax.set_title(f"Predicted probability in PCA space\n{cfg['flank_name']}")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "phase6_pca_by_prob.png"))
    plt.close()

    # --- Plot 6b: False positives highlighted ---
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(X_pca[~fp_mask, 0], X_pca[~fp_mask, 1],
               c="#b4b2a9", alpha=0.25, s=6, label="Other")
    ax.scatter(X_pca[tp_mask, 0],  X_pca[tp_mask, 1],
               c="#1d9e75", alpha=0.6, s=10, label=f"True Positives (n={tp_mask.sum()})")
    ax.scatter(X_pca[fp_mask, 0],  X_pca[fp_mask, 1],
               c="#d85a30", alpha=0.8, s=14, label=f"False Positives (n={fp_mask.sum()})")
    ax.set_xlabel(f"PC1 ({100*evr[0]:.1f}% var)")
    ax.set_ylabel(f"PC2 ({100*evr[1]:.1f}% var)")
    ax.set_title(f"False positive locations in PCA space\n{cfg['flank_name']}")
    ax.legend(markerscale=2, fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "phase6_fp_in_pca.png"))
    plt.close()

    fp_pc1_mean   = X_pca[fp_mask, 0].mean()
    all_pc1_mean  = X_pca[:, 0].mean()
    print(f"  FP PC1 mean: {fp_pc1_mean:.3f}  |  Overall PC1 mean: {all_pc1_mean:.3f}")
    print(f"  FPs concentrated at {'lower' if fp_pc1_mean < all_pc1_mean else 'higher'} PC1 values")


# =============================================================================
# PHASE 7 — CORRELATION ANALYSIS
# =============================================================================

def phase7_correlation(X_pca, baseline_result, cfg):
    """
    Compute Pearson correlation between PC1 and predicted ASD probability.

    WHY: If the model's output is strongly correlated with PC1,
    it is effectively using PC1 as a proxy for ASD — which is the
    definition of confounding. A |r| > 0.7 with PC1 but not PC2–5
    is strong evidence the model is confound-driven.
    """
    print(f"\n{'='*60}")
    print("[PHASE 7] Correlation Analysis — PC1 vs predicted probability")

    out   = cfg["output_dir"]
    probs = baseline_result["all_probs"]
    rows  = []

    for i in range(min(10, X_pca.shape[1])):
        r, p = pearsonr(X_pca[:, i], probs)
        rows.append({"pc": f"PC{i+1}", "pearson_r": round(r, 4), "p_value": round(p, 6)})
        print(f"  PC{i+1} vs prob: r={r:.3f}  p={p:.2e}")

    corr_df = pd.DataFrame(rows)
    corr_df.to_csv(os.path.join(out, "phase7_pc_prob_correlations.csv"), index=False)

    # --- Plot 7: PC1 vs predicted probability scatter ---
    r_pc1, _ = pearsonr(X_pca[:, 0], probs)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(X_pca[:, 0], probs, alpha=0.2, s=6, color="#378add")

    # Regression line
    m, b  = np.polyfit(X_pca[:, 0], probs, 1)
    x_lin = np.linspace(X_pca[:, 0].min(), X_pca[:, 0].max(), 100)
    ax.plot(x_lin, m*x_lin + b, color="#d85a30", linewidth=1.5,
            label=f"r = {r_pc1:.3f}")

    ax.set_xlabel("PC1 value")
    ax.set_ylabel("Predicted P(ASD)")
    ax.set_title(f"PC1 vs Predicted Probability\n{cfg['flank_name']}")
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "phase7_pc1_vs_prob.png"))
    plt.close()

    # --- Plot: bar chart of |r| for PC1–10 ---
    fig, ax = plt.subplots(figsize=(7, 4))
    pcs   = [r["pc"]              for r in rows]
    r_abs = [abs(r["pearson_r"])  for r in rows]
    colors = ["#d85a30" if p == "PC1" else "#378add" for p in pcs]
    ax.bar(pcs, r_abs, color=colors, alpha=0.85)
    ax.set_ylabel("|Pearson r| with predicted probability")
    ax.set_title(f"PC–probability correlation\n{cfg['flank_name']}")
    ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "phase7_pc_correlation_bar.png"))
    plt.close()

    return corr_df


# =============================================================================
# PHASE 8 — BIOLOGICAL SANITY CHECKS (pluggable)
# =============================================================================

def phase8_biological_checks(X_pca, y, cfg, bio_features=None):
    """
    Correlate PC1 with biological features to test whether the dominant
    axis has any ASD-relevant signal.

    WHY: If PC1 correlates with ancestry proxies (variant count from a
    specific population) but NOT with ASD-specific features (LGD burden,
    ASD gene hits), it confirms PC1 is a technical confound.

    Parameters
    ----------
    bio_features : dict or None
        Keys   = feature name (str)
        Values = np.ndarray of shape (n_samples,)

        Example:
        {
            "variant_count": array(...),
            "lgd_count":     array(...),
            "asd_gene_hits": array(...),
        }

    To plug in real data later, load your per-sample feature arrays and
    pass them as bio_features={"variant_count": my_array, ...} in main().
    """
    print(f"\n{'='*60}")
    print("[PHASE 8] Biological Sanity Checks")

    out = cfg["output_dir"]

    if bio_features is None:
        print("  No biological features provided — skipping.")
        print("  To enable: pass bio_features dict in main().")
        print("  Expected keys: variant_count, lgd_count, asd_gene_hits")
        return None

    pc1   = X_pca[:, 0]
    rows  = []

    fig, axes = plt.subplots(1, len(bio_features), figsize=(5*len(bio_features), 4))
    if len(bio_features) == 1:
        axes = [axes]

    for ax, (name, values) in zip(axes, bio_features.items()):
        assert len(values) == len(pc1), f"Length mismatch for {name}"
        r, p = pearsonr(pc1, values)
        rows.append({"feature": name, "pearson_r": round(r, 4), "p_value": round(p, 6)})
        print(f"  PC1 vs {name}: r={r:.3f}  p={p:.2e}")

        ax.scatter(pc1, values, alpha=0.2, s=6, color="#378add")
        m, b   = np.polyfit(pc1, values, 1)
        x_lin  = np.linspace(pc1.min(), pc1.max(), 100)
        ax.plot(x_lin, m*x_lin + b, color="#d85a30", linewidth=1.5,
                label=f"r={r:.3f}")
        ax.set_xlabel("PC1")
        ax.set_ylabel(name)
        ax.set_title(name)
        ax.legend(fontsize=9)

    plt.suptitle(f"PC1 vs biological features — {cfg['flank_name']}", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "phase8_biological_correlations.png"))
    plt.close()

    bio_df = pd.DataFrame(rows)
    bio_df.to_csv(os.path.join(out, "phase8_biological_correlations.csv"), index=False)
    return bio_df


# =============================================================================
# FINAL SUMMARY — decision logic
# =============================================================================

def print_final_summary(baseline, pc1_only, pc1_removed, topk_results, corr_df, cfg):
    """
    Aggregate all results and print a clear verdict.

    Decision criteria (from the checklist):
    1. PC1 explains >> variance than other PCs  → dominant axis
    2. PC1-only AUC ≈ baseline AUC              → PC1 sufficient
    3. Remove-PC1 AUC ≈ 0.50                    → PC1 necessary
    4. FPs cluster in PCA space                  → spatial confounding
    5. |r(PC1, prob)| > 0.5                      → prediction driven by PC1
    6. PC1 weakly separates ASD labels           → not true disease signal
    """
    print(f"\n{'='*60}")
    print("FINAL SUMMARY")
    print(f"{'='*60}")
    print(f"Flank: {cfg['flank_name']}\n")

    base_auc    = baseline["auc_mean"]
    pc1_auc     = pc1_only["auc_mean"]
    resid_auc   = pc1_removed["auc_mean"]
    r_pc1       = corr_df[corr_df["pc"] == "PC1"]["pearson_r"].values[0]
    delta_pc1   = pc1_auc  - base_auc
    delta_resid = resid_auc - base_auc

    print(f"  Baseline AUC (full embeddings) : {base_auc:.3f} ±{baseline['auc_std']:.3f}")
    print(f"  PC1-only AUC                   : {pc1_auc:.3f} ±{pc1_only['auc_std']:.3f}  (delta={delta_pc1:+.3f})")
    print(f"  Residual AUC (PC1 removed)     : {resid_auc:.3f} ±{pc1_removed['auc_std']:.3f}  (delta={delta_resid:+.3f})")
    print(f"  Pearson r(PC1, prob)           : {r_pc1:.3f}")

    print("\n  Sweep results:")
    for r in topk_results:
        print(f"    Remove PC1–{r['k']}: AUC={r['auc_mean']:.3f}  ({r['var_removed_pct']:.1f}% var removed)")

    # Decision
    pc1_sufficient = abs(delta_pc1) < 0.05          # PC1 alone ≈ full model
    pc1_necessary  = resid_auc < 0.55               # removing PC1 collapses performance
    prob_correlated = abs(r_pc1) > 0.5              # model output tracks PC1

    print("\n  Checklist:")
    print(f"    PC1 sufficient (delta < 0.05) : {'YES' if pc1_sufficient  else 'NO'}")
    print(f"    PC1 necessary  (resid < 0.55) : {'YES' if pc1_necessary   else 'NO'}")
    print(f"    Prob correlated with PC1      : {'YES' if prob_correlated  else 'NO'}")

    if pc1_sufficient and pc1_necessary and prob_correlated:
        verdict = "CONFOUNDING CONFIRMED — model driven by PC1 (likely population structure)"
    elif pc1_sufficient or pc1_necessary:
        verdict = "PARTIAL CONFOUNDING — PC1 is important but not the only driver"
    else:
        verdict = "PC1 NOT THE PRIMARY DRIVER — investigate other axes"

    print(f"\n  VERDICT: {verdict}")
    print(f"{'='*60}\n")

    return {
        "flank":           cfg["flank_name"],
        "baseline_auc":    round(base_auc,  3),
        "pc1_only_auc":    round(pc1_auc,   3),
        "residual_auc":    round(resid_auc, 3),
        "r_pc1_prob":      round(r_pc1,     3),
        "pc1_sufficient":  pc1_sufficient,
        "pc1_necessary":   pc1_necessary,
        "prob_correlated": prob_correlated,
        "verdict":         verdict,
    }


# =============================================================================
# MAIN
# =============================================================================

def run_audit(cfg, bio_features=None):
    """
    Run the full audit pipeline for a single flank.

    Parameters
    ----------
    cfg          : dict  — configuration (see CONFIG at top of file)
    bio_features : dict or None — optional biological feature arrays

    Returns
    -------
    summary_row : dict — one row for the cross-flank summary table
    """
    os.makedirs(cfg["output_dir"], exist_ok=True)

    # Load data
    X, y, sample_ids = load_data(cfg)

    # Phase 1 — PCA
    pca, X_scaled, X_pca = phase1_pca(X, y, cfg)

    # Phase 2 — Baseline
    baseline = phase2_baseline(X_scaled, y, cfg)

    # Phase 3 — PC1 sufficiency
    pc1_only = phase3_pc1_sufficiency(X_pca, y, cfg)

    # Phase 4 — PC1 removal
    pc1_removed = phase4_pc1_removal(X_scaled, pca, y, cfg)

    # Phase 5 — Top-k sweep
    topk_results = phase5_topk_removal(X_scaled, pca, y, cfg)

    # Phase 6 — Prediction geometry
    phase6_prediction_geometry(X_pca, y, baseline, pca, cfg)

    # Phase 7 — Correlation
    corr_df = phase7_correlation(X_pca, baseline, cfg)

    # Phase 8 — Biological checks (optional)
    phase8_biological_checks(X_pca, y, cfg, bio_features=bio_features)

    # Final summary + verdict
    summary_row = print_final_summary(
        baseline, pc1_only, pc1_removed, topk_results, corr_df, cfg
    )

    # Save summary row for this flank
    pd.DataFrame([summary_row]).to_csv(
        os.path.join(cfg["output_dir"], "summary_row.csv"), index=False
    )

    print(f"[DONE] All outputs saved to: {cfg['output_dir']}/")
    return summary_row


def main():
    summary_row = run_audit(CONFIG, bio_features=CONFIG["biological_features"])
    return summary_row


# =============================================================================
# MULTI-FLANK USAGE
# =============================================================================
# To run across multiple flanks and build a summary table, create a
# separate script (run_all_flanks.py) like this:
#
#   from pc1_confounding_audit import run_audit
#
#   FLANKS = [
#       {**CONFIG, "embedding_file": "...128.h5",  "flank_name": "flank_128",  "output_dir": "audit_128"},
#       {**CONFIG, "embedding_file": "...256.h5",  "flank_name": "flank_256",  "output_dir": "audit_256"},
#       {**CONFIG, "embedding_file": "...512.h5",  "flank_name": "flank_512",  "output_dir": "audit_512"},
#       {**CONFIG, "embedding_file": "...1024.h5", "flank_name": "flank_1024", "output_dir": "audit_1024"},
#   ]
#
#   rows = [run_audit(f) for f in FLANKS]
#   summary = pd.DataFrame(rows)
#   summary.to_csv("flank_summary_table.csv", index=False)
#   print(summary.to_string(index=False))
#
# The summary table will have one row per flank with columns:
#   flank | baseline_auc | pc1_only_auc | residual_auc | r_pc1_prob |
#   pc1_sufficient | pc1_necessary | prob_correlated | verdict
# =============================================================================

if __name__ == "__main__":
    main()
