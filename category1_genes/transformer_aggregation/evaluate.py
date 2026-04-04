"""
Evaluate a saved checkpoint on a held-out set or full dataset.

Usage:
    python evaluate.py --checkpoint /path/to/best_fold1.pt
    python evaluate.py --checkpoint /path/to/best_fold1.pt --fold 1
"""

import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report

from config  import CONFIG
from dataset import VariantDataset, collate_fn, load_label_map
from model   import VariantTransformer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True,  help='Path to .pt checkpoint')
    parser.add_argument('--fold',       type=int, default=None,
                        help='If set, only evaluate the val split of this fold (1-indexed)')
    args = parser.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # ── Load checkpoint ──
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg  = ckpt.get('config', CONFIG)
    print(f"Checkpoint: epoch={ckpt['epoch']}  val_auc={ckpt['val_auc']:.4f}")

    # ── Load data ──
    samples   = torch.load(cfg['pt_file'], weights_only=False)
    label_map = load_label_map(cfg['labels_csv'])
    dataset   = VariantDataset(samples, label_map)

    # Optionally restrict to the val fold used during training
    if args.fold is not None:
        from sklearn.model_selection import StratifiedKFold
        import numpy as np
        all_labels = [dataset[i]['label'].item() for i in range(len(dataset))]
        skf        = StratifiedKFold(n_splits=cfg['n_folds'], shuffle=True,
                                     random_state=cfg['seed'])
        splits     = list(skf.split(np.arange(len(dataset)), all_labels))
        _, val_idx = splits[args.fold - 1]
        from torch.utils.data import Subset
        dataset    = Subset(dataset, val_idx)
        print(f"Evaluating on fold {args.fold} val split ({len(dataset)} samples)")
    else:
        print(f"Evaluating on full dataset ({len(dataset)} samples)")

    loader = DataLoader(
        dataset,
        batch_size=cfg['batch_size'] * 2,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    # ── Load model ──
    model = VariantTransformer(cfg).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()

    # ── Inference ──
    all_labels, all_probs, all_preds, all_ids = [], [], [], []

    with torch.no_grad():
        for batch in loader:
            emb    = batch['embeddings'].to(device)
            mask   = batch['mask'].to(device)
            labels = batch['label']

            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                logits = model(emb, mask)

            probs = torch.softmax(logits.float(), dim=-1)[:, 1]
            preds = logits.float().argmax(dim=-1)

            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_ids.extend(batch['sample_id'])

    # ── Metrics ──
    auc = roc_auc_score(all_labels, all_probs)
    acc = accuracy_score(all_labels, all_preds)
    print(f"\nAUC      : {auc:.4f}")
    print(f"Accuracy : {acc:.4f}")
    print(f"\n{classification_report(all_labels, all_preds, target_names=['control', 'ASD'])}")

    # Save predictions
    import pandas as pd
    out_df = pd.DataFrame({
        'sample_id': all_ids,
        'label':     all_labels,
        'pred':      all_preds,
        'prob_asd':  all_probs,
    })
    out_path = args.checkpoint.replace('.pt', '_predictions.csv')
    out_df.to_csv(out_path, index=False)
    print(f"Predictions saved to: {out_path}")


if __name__ == '__main__':
    main()