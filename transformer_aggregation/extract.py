"""
Extract and save sample-level representations from a trained VariantTransformer.

Saves the CLS token output (before the classifier head) for every sample
as: sample_transformer_Aggr_{flank}.h5

Usage:
    python extract.py --checkpoint transformer_runs/best_fold1.pt --flank 1024
    python extract.py --checkpoint transformer_runs/best_fold1.pt --flank 1024 --all_folds
"""

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
import h5py
from torch.utils.data import DataLoader
from tqdm import tqdm

from config  import CONFIG
from dataset import VariantDataset, collate_fn, load_label_map
from model   import VariantTransformer


# ─────────────────────────── Model with representation hook ───────────────────────────

class VariantTransformerWithRep(VariantTransformer):
    """
    Subclass that exposes the CLS embedding (before classifier head)
    alongside the logits.
    """
    def forward_with_rep(self, x, mask):
        """
        Returns:
            logits: [B, 2]
            rep:    [B, embed_dim]   ← the sample-level representation
        """
        B = x.shape[0]

        x = self.input_proj(x)

        cls = self.cls_token.expand(B, -1, -1)
        x   = torch.cat([cls, x], dim=1)

        # Note: positional embeddings were removed for the April 21 runs, so this is commented out
        # x   = x + self.pos_embedding[:, :x.size(1)]

        cls_mask         = torch.ones(B, 1, dtype=torch.bool, device=mask.device)
        full_mask        = torch.cat([cls_mask, mask], dim=1)
        key_padding_mask = ~full_mask

        out     = self.transformer(x, src_key_padding_mask=key_padding_mask)
        cls_out = out[:, 0]                      # [B, embed_dim]

        # Apply LayerNorm (first step of classifier) but stop before Linear
        rep    = self.classifier[0](cls_out)     # LayerNorm only → clean representation
        logits = self.classifier(cls_out)        # full classifier output

        return logits, rep


# ─────────────────────────── Main ───────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True,
                        help='Path to saved .pt checkpoint')
    parser.add_argument('--flank', default='1024',
                        help='Flank size used (for output filename)')
    parser.add_argument('--output_dir', default=None,
                        help='Where to save output. Defaults to CONFIG output_dir.')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Inference batch size (can be larger than training)')
    args = parser.parse_args()

    device     = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    output_dir = args.output_dir or CONFIG['output_dir']
    os.makedirs(output_dir, exist_ok=True)

    # ── Load checkpoint ──
    print(f"Loading checkpoint: {args.checkpoint}")
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg  = ckpt.get('config', CONFIG)
    print(f"  Epoch={ckpt['epoch']}  val_auc={ckpt['val_auc']:.4f}")

    # ── Load data ──
    #pt_file = cfg['pt_file']
    # pt_file = "/mnt/data/shyam/sarthak/SPARK_DAFT/processed_embeddings_1024.pt" #improve this to be dynamic based on flank size and date, like the one in config.py
    # print(f"Loading samples from: {pt_file}")
    # REPLACE WITH (reads from checkpoint config, falls back to CLI flank arg):
    flank_to_pt = {
        '128':  '/mnt/data/shyam/sarthak/SPARK_DAFT/processed_embeddings_128.pt',
        '256':  '/mnt/data/shyam/sarthak/SPARK_DAFT/processed_embeddings_256.pt',
        '512':  '/mnt/data/shyam/sarthak/SPARK_DAFT/processed_embeddings_512.pt',
        '1024': '/mnt/data/shyam/sarthak/SPARK_DAFT/processed_embeddings_1024.pt',
    }
    pt_file = cfg.get('pt_file') or flank_to_pt.get(args.flank)
    if pt_file is None:
        raise ValueError(f"Unknown flank size '{args.flank}'. "
                        f"Add it to flank_to_pt or set pt_file in config.")
    print(f"Loading samples from: {pt_file}")

    samples   = torch.load(pt_file, weights_only=False)
    label_map = load_label_map(cfg['labels_csv'])
    dataset   = VariantDataset(samples, label_map)
    print(f"Dataset: {len(dataset)} samples")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,                   # MUST be False to keep sample order
        num_workers=4,
        pin_memory=True,
        collate_fn=collate_fn,
    )

    # ── Load model ──
    model = VariantTransformerWithRep(cfg).to(device)
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    print(f"Model loaded. Representation dim: {cfg['embed_dim']}")

    # ── Extract representations ──
    all_reps      = []
    all_labels    = []
    all_sample_ids = []
    all_probs     = []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Extracting representations"):
            emb    = batch['embeddings'].to(device)
            mask   = batch['mask'].to(device)
            labels = batch['label']

            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                logits, rep = model.forward_with_rep(emb, mask)

            probs = torch.softmax(logits.float(), dim=-1)[:, 1]

            all_reps.extend(rep.float().cpu().numpy())
            all_labels.extend(labels.numpy())
            all_probs.extend(probs.cpu().numpy())
            all_sample_ids.extend(batch['sample_id'])

    all_reps   = np.array(all_reps,   dtype=np.float32)   # [N, embed_dim]
    all_labels = np.array(all_labels, dtype=np.int32)
    all_probs  = np.array(all_probs,  dtype=np.float32)

    print(f"\nRepresentations shape: {all_reps.shape}")

    # ── Save as HDF5 ──
    out_path = os.path.join(output_dir, f'sample_transformer_Aggr_no_pos_{args.flank}_5k.h5')
    print(f"Saving to: {out_path}")

    with h5py.File(out_path, 'w') as f:
        # Metadata
        f.attrs['flank']      = args.flank
        f.attrs['checkpoint'] = args.checkpoint
        f.attrs['embed_dim']  = cfg['embed_dim']
        f.attrs['n_samples']  = len(all_reps)

        # Sample IDs as variable-length strings
        dt = h5py.special_dtype(vlen=str)
        ds = f.create_dataset('sample_ids', (len(all_sample_ids),), dtype=dt)
        ds[:] = all_sample_ids

        # Representations, labels, probabilities
        f.create_dataset('representations', data=all_reps,
                         compression='gzip', compression_opts=4)
        f.create_dataset('labels',          data=all_labels)
        f.create_dataset('prob_asd',        data=all_probs)

    print(f"\n✅ Saved {len(all_reps)} representations")
    print(f"   Shape      : {all_reps.shape}  (n_samples × embed_dim)")
    print(f"   File       : {out_path}")
    print(f"   Size       : {os.path.getsize(out_path) / 1e6:.1f} MB")

    # ── Quick sanity check ──
    print("\nSanity check — reloading file:")
    with h5py.File(out_path, 'r') as f:
        print(f"   sample_ids     : {f['sample_ids'].shape}")
        print(f"   representations: {f['representations'].shape}")
        print(f"   labels         : {f['labels'].shape}")
        print(f"   first sample   : {f['sample_ids'][0]}  "
              f"label={f['labels'][0]}  "
              f"rep[:4]={f['representations'][0, :4]}")


if __name__ == '__main__':
    main()
