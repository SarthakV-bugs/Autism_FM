"""
Within-PC1-stratum AUC evaluation.
Requires: pca_embeddings.csv (from your pca_analysis.py output)
Columns needed: PC1, label (true), prob (predicted probability)
"""

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
import os


# CONFIG
pca_csv   = "analysis/256_flank_pca_plots_15_Apr_2024/pca_embeddings.csv"
n_bins    = 5        # number of PC1 strata
output_dir = "within_stratum_eval"
os.makedirs(output_dir, exist_ok=True)


# LOAD
df = pd.read_csv(pca_csv)
# Expected columns: sample_id, PC1, label, prob, pred, is_fp
# 'label' = true ASD label (0/1), 'prob' = predicted probability

print(f"Loaded {len(df)} samples")
print(f"ASD: {df['label'].sum()}  Control: {(df['label']==0).sum()}")


# CREATE PC1 BINS
# Equal-count bins (same number of samples per stratum)
df['pc1_bin'] = pd.qcut(df['PC1'], q=n_bins, labels=False)

print("\n=== PC1 BIN BOUNDARIES ===")
bin_info = pd.qcut(df['PC1'], q=n_bins, retbins=True)
boundaries = bin_info[1]
for i in range(n_bins):
    lo, hi = boundaries[i], boundaries[i+1]
    n = (df['pc1_bin'] == i).sum()
    asd_rate = df[df['pc1_bin'] == i]['label'].mean()
    print(f"  Bin {i+1}: PC1 ∈ [{lo:.2f}, {hi:.2f}]  "
          f"n={n}  ASD rate={asd_rate:.1%}")


# WITHIN-STRATUM AUC
print("\n=== WITHIN-STRATUM AUC ===")

results = []
for b in range(n_bins):
    mask    = df['pc1_bin'] == b
    sub     = df[mask]
    n_asd   = sub['label'].sum()
    n_ctrl  = (sub['label'] == 0).sum()

    # Need at least one of each class to compute AUC
    if n_asd < 2 or n_ctrl < 2:
        print(f"  Bin {b+1}: SKIPPED — too few samples "
              f"(ASD={n_asd}, Ctrl={n_ctrl})")
        continue

    auc = roc_auc_score(sub['label'], sub['prob'])
    fp_rate = sub['is_fp'].mean() if 'is_fp' in sub.columns else None

    results.append({
        'bin': b + 1,
        'n': len(sub),
        'n_asd': n_asd,
        'n_ctrl': n_ctrl,
        'asd_rate': sub['label'].mean(),
        'auc': auc,
        'fp_rate': fp_rate
    })

    fp_str = f"  FP rate={fp_rate:.1%}" if fp_rate is not None else ""
    verdict = "✓ SIGNAL" if auc > 0.55 else "✗ CHANCE"
    print(f"  Bin {b+1}: AUC={auc:.3f}  "
          f"ASD={n_asd}  Ctrl={n_ctrl}{fp_str}  {verdict}")

results_df = pd.DataFrame(results)


# OVERALL STRATUM SUMMARY
print("\n=== SUMMARY ===")
mean_within_auc = results_df['auc'].mean()
print(f"  Mean within-stratum AUC : {mean_within_auc:.3f}")
print(f"  Full-dataset AUC        : {roc_auc_score(df['label'], df['prob']):.3f}")
print(f"  Gap (full - within)     : "
      f"{roc_auc_score(df['label'], df['prob']) - mean_within_auc:.3f}")
print()
if mean_within_auc < 0.55:
    print("  VERDICT: Model has NO within-ancestry ASD signal.")
    print("           All performance is driven by PC1 confounding.")
    print("           Residualisation will not destroy real biology.")
elif mean_within_auc < 0.60:
    print("  VERDICT: WEAK within-ancestry signal present.")
    print("           Confounding is the dominant driver.")
else:
    print("  VERDICT: GENUINE within-ancestry signal present.")
    print("           Model learns something beyond population structure.")

results_df.to_csv(f"{output_dir}/within_stratum_auc.csv", index=False)


# PLOT
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Within-stratum AUC bar chart
axes[0].bar(results_df['bin'], results_df['auc'],
            color=['#e74c3c' if a < 0.55 else '#2ecc71'
                   for a in results_df['auc']])
axes[0].axhline(0.50, linestyle='--', color='black',
                linewidth=1, label='Chance (0.50)')
axes[0].axhline(0.55, linestyle=':', color='orange',
                linewidth=1, label='Signal threshold (0.55)')
axes[0].axhline(roc_auc_score(df['label'], df['prob']),
                linestyle='-', color='blue', linewidth=1.5,
                label=f'Full AUC={roc_auc_score(df["label"], df["prob"]):.3f}')
axes[0].set_xlabel("PC1 Bin (1=low ancestry, 5=high ancestry)")
axes[0].set_ylabel("AUC")
axes[0].set_title("Within-Stratum AUC by PC1 Bin")
axes[0].set_ylim(0.4, 0.8)
axes[0].legend(fontsize=8)
axes[0].set_xticks(results_df['bin'])

# Plot 2: ASD rate per bin (shows cohort imbalance)
axes[1].bar(results_df['bin'], results_df['asd_rate'],
            color='steelblue', alpha=0.7)
axes[1].axhline(df['label'].mean(), linestyle='--',
                color='black', label=f'Overall ASD rate={df["label"].mean():.1%}')
axes[1].set_xlabel("PC1 Bin")
axes[1].set_ylabel("ASD Rate")
axes[1].set_title("ASD Prevalence per PC1 Stratum")
axes[1].set_ylim(0, 0.8)
axes[1].legend(fontsize=8)
axes[1].set_xticks(results_df['bin'])

plt.tight_layout()
plt.savefig(f"{output_dir}/within_stratum_auc.png", dpi=150)
plt.close()
print(f"\n[INFO] Results saved to {output_dir}/")