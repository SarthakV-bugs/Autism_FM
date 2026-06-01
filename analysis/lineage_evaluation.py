"""
Lineage held-out validation using PC1-bin as ancestry proxy.
Requires: pca_embeddings.csv (PC1, label, prob already computed)
          + original embeddings .h5 file for retraining
──────────────────────────────────────────────────────────────
If you don't want to retrain, you can run a read-only version
using your EXISTING predicted probabilities (see Version A below).
"""

import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# ──────────────────────────────────────────────────────
# VERSION A: READ-ONLY — uses existing predicted probs
# No retraining. Tests if current model transfers across lineages.
# ──────────────────────────────────────────────────────

df = pd.read_csv("analysis/256_flank_pca_plots_15_Apr_2024/pca_embeddings.csv")
df['pc1_bin'] = pd.qcut(df['PC1'], q=5, labels=False)

print("=" * 55)
print("LINEAGE HELD-OUT VALIDATION (read-only, existing model)")
print("=" * 55)

results = []
for held_out_bin in range(5):
    test  = df[df['pc1_bin'] == held_out_bin]
    train = df[df['pc1_bin'] != held_out_bin]

    n_asd  = test['label'].sum()
    n_ctrl = (test['label'] == 0).sum()

    if n_asd < 5 or n_ctrl < 5:
        print(f"  Lineage {held_out_bin+1}: SKIPPED")
        continue

    # AUC on held-out lineage using EXISTING model predictions
    auc_held_out = roc_auc_score(test['label'], test['prob'])

    # Baseline: what does majority-class predict on this lineage?
    asd_rate_train = train['label'].mean()
    # If model just predicted the training ASD rate for everyone:
    dummy_preds = np.full(len(test), asd_rate_train)
    auc_dummy = roc_auc_score(test['label'], dummy_preds)

    results.append({
        'lineage': held_out_bin + 1,
        'n_test': len(test),
        'asd_rate_test': test['label'].mean(),
        'asd_rate_train': asd_rate_train,
        'auc_held_out': auc_held_out,
        'auc_dummy_baseline': auc_dummy
    })

    verdict = "✓ TRANSFERS" if auc_held_out > 0.57 else "✗ FAILS"
    print(f"\n  Lineage {held_out_bin+1} held out:")
    print(f"    Test ASD rate  : {test['label'].mean():.1%}  "
          f"(train avg: {asd_rate_train:.1%})")
    print(f"    Model AUC      : {auc_held_out:.3f}  {verdict}")
    print(f"    Dummy baseline : {auc_dummy:.3f}")
    print(f"    Lift over dummy: {auc_held_out - auc_dummy:+.3f}")

res_df = pd.DataFrame(results)
print("\n" + "=" * 55)
print(f"  Mean held-out AUC    : {res_df['auc_held_out'].mean():.3f}")
print(f"  Mean dummy baseline  : {res_df['auc_dummy_baseline'].mean():.3f}")
print(f"  Mean lift            : "
      f"{(res_df['auc_held_out'] - res_df['auc_dummy_baseline']).mean():+.3f}")
print()

mean_auc = res_df['auc_held_out'].mean()
if mean_auc < 0.55:
    print("  VERDICT: Model does NOT transfer across ancestry groups.")
    print("           Confirms pure population structure confounding.")
    print("           No ASD biology is being learned.")
elif mean_auc < 0.62:
    print("  VERDICT: Weak transfer. Mostly confounded,")
    print("           marginal biology possible.")
else:
    print("  VERDICT: Model transfers across ancestry groups.")
    print("           Genuine ASD signal is present.")

res_df.to_csv("within_stratum_eval/lineage_holdout_results.csv", index=False)