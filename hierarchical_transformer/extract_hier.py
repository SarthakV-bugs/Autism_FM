"""
extract_hier.py — unified representation extractor for both architectures.

Supports two modes, selected via --arch:

  flat  → original VariantTransformer  (model.py / dataset.py)
            .pt file is a bare LIST of sample dicts
            forward(x, mask)

  hier  → HierarchicalTransformer      (model_hier.py / dataset_hier.py)
            .pt file is a DICT {"samples": [...], "n_genes": int}
            forward(x, mask, gene_ids)

IMPORTANT — n_genes for the hier model is ALWAYS read from the checkpoint
state dict (gene_embed.weight.shape[0] - 1), never inferred from data.
This guarantees the embedding table size always matches the checkpoint exactly.

Output HDF5 keys (same schema for both architectures):
  sample_ids      [N]         variable-length strings
  representations [N, D]      sample level representation returned by the forward model
  labels          [N]         int32  (0=control, 1=ASD)
  prob_asd        [N]         float32 softmax probability
  arch            attribute   "flat" or "hier"

Usage:
  # Hierarchical
  python extract_hier.py \
      --checkpoint ../hier_transformer/runs_256_flank_zero_mse/hier_best_fold_256_5k2.pt \
      --arch hier --flank 256 \
      --output_dir ../hier_transformer/runs_256_flank_zero_mse

  # Flat
  python extract_hier.py \
      --checkpoint ../transformer_runs/best_fold1.pt \
      --arch flat --flank 1024 \
      --output_dir ../transformer_runs

  # Override .pt path if it has moved since training
  python extract_hier.py \
      --checkpoint ... --arch hier \
      --pt_file /new/path/processed_hier_256.pt
"""

import os
import argparse
import numpy as np
import torch
import h5py
from torch.utils.data import DataLoader
from tqdm import tqdm

from config import CONFIG


##  Shared utility

def n_genes_from_state_dict(state_dict):
    """
    Read n_genes directly from the checkpoint weight matrix.
    HierarchicalTransformer builds:
        self.gene_embed = nn.Embedding(n_genes + 1, D, padding_idx=0)
    so gene_embed.weight has shape [n_genes + 1, D].
    Reading from the state dict guarantees the model vocab size matches
    exactly what it was trained with, regardless of what the data files contain.
    """
    key = "gene_embed.weight"
    if key not in state_dict:
        raise KeyError(
            f"'{key}' not found in state_dict.\n"
            "Are you sure this is a hierarchical checkpoint (--arch hier)?\n"
            "For a flat checkpoint use --arch flat."
        )
    n_genes = state_dict[key].shape[0] - 1  # subtract 1 for padding_idx=0
    print(
        f"[hier] n_genes={n_genes} "
        f"(from checkpoint: gene_embed.weight shape={list(state_dict[key].shape)})"
    )
    return n_genes


def resolve_pt_file(args, cfg):
    """Return the .pt data file path, preferring --pt_file over config."""
    if args.pt_file:
        return args.pt_file
    pt_file = cfg.get("processed_pt") or cfg.get("pt_file")
    if not pt_file:
        raise ValueError(
            "No .pt file path found in checkpoint config.\n"
            "Pass --pt_file /path/to/processed.pt explicitly."
        )
    return pt_file



##  Architecture A — FLAT  (VariantTransformer)


class FlatExtractor:
    """
    Wraps VariantTransformer and returns:
        logits : [B, 2]
        rep    : [B, D]   LayerNorm(CLS token output)
    """

    def __init__(self, cfg, device, state_dict):
        from model import VariantTransformer

        class _WithRep(VariantTransformer):
            def forward_with_rep(self_, x, mask):
                B = x.shape[0]
                x = self_.input_proj(x)
                cls = self_.cls_token.expand(B, -1, -1)
                x = torch.cat([cls, x], dim=1)
                x = x + self_.pos_embedding[:, :x.size(1)]
                cls_mask = torch.ones(B, 1, dtype=torch.bool, device=mask.device)
                full_mask = torch.cat([cls_mask, mask], dim=1)
                out     = self_.transformer(x, src_key_padding_mask=~full_mask)
                cls_out = out[:, 0]
                rep     = self_.classifier[0](cls_out)   # LayerNorm only
                logits  = self_.classifier(cls_out)
                return logits, rep

        self.model = _WithRep(cfg).to(device)
        # self.model.load_state_dict(state_dict)

        #updated on 11 Apr for adv hierarchical
        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if unexpected:
            print(f"  [INFO] Ignored adversarial keys: {unexpected}")
        if missing:
            print(f"  [WARNING] Missing keys: {missing}")
            
        self.model.eval()
        self.device = device

    def load_data(self, pt_file, cfg):
        from dataset import VariantDataset, collate_fn, load_label_map

        print(f"[flat] Loading samples from: {pt_file}")
        samples = torch.load(pt_file, weights_only=False)

        # Guard: if someone points to a hier dict .pt by mistake
        if isinstance(samples, dict) and "samples" in samples:
            print("[flat] WARNING: .pt looks like a hier dict — extracting 'samples' list.")
            samples = samples["samples"]

        label_map = load_label_map(cfg["labels_csv"])
        dataset   = VariantDataset(samples, label_map)
        return dataset, collate_fn

    def run_batch(self, batch):
        emb  = batch["embeddings"].to(self.device)
        mask = batch["mask"].to(self.device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                             enabled=self.device.type == "cuda"):
            logits, rep = self.model.forward_with_rep(emb, mask)
        probs = torch.softmax(logits.float(), dim=-1)[:, 1]
        return rep.float(), probs, batch["label"], batch["sample_id"]



##  Architecture B — HIERARCHICAL  (HierarchicalTransformer)


class HierExtractor:
    """
    Wraps HierarchicalTransformer and returns:
        logits : [B, 2]
        rep    : [B, D]   repr_norm(whatever output is defined in the arch)  [same as forward()["repr"]]

    n_genes is read directly from the checkpoint state dict via
    n_genes_from_state_dict() — never inferred from the data files.
    """

    def __init__(self, cfg, device, state_dict):
        from model_hier import HierarchicalTransformer

        # ── Read n_genes from checkpoint — always correct ──────────────────
        n_genes = n_genes_from_state_dict(state_dict)

        class _WithRep(HierarchicalTransformer):
            def forward_with_rep(self_, x, mask, gene_ids):
                out = super().forward(x, mask, gene_ids)
                return out["logits"], out["repr"] #repr here represents what the model_hier outputs as repr

        self.model = _WithRep(cfg, n_genes=n_genes).to(device)
        #self.model.load_state_dict(state_dict) 
        #updated on apr 11 for hier adv
        missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
        if unexpected:
            print(f"  [INFO] Ignored adversarial keys: {unexpected}")
        if missing:
            print(f"  [WARNING] Missing keys: {missing}")
        
        self.model.eval()
        self.device = device
        self.n_genes = n_genes

    def load_data(self, pt_file, cfg):
        from dataset_hier import HierVariantDataset, load_label_map, collate_fn

        print(f"[hier] Loading hierarchical samples from: {pt_file}")
        data_blob = torch.load(pt_file, weights_only=False)

        if isinstance(data_blob, dict) and "samples" in data_blob:
            samples = data_blob["samples"]
        elif isinstance(data_blob, list):
            print("[hier] WARNING: .pt is a plain list; expected dict. Proceeding.")
            samples = data_blob
        else:
            raise ValueError(
                f"Unrecognised format in {pt_file}.\n"
                "Expected dict with 'samples' key (hierarchical) or a plain list (flat)."
            )

        label_map = load_label_map(cfg["labels_csv"])
        dataset   = HierVariantDataset(samples, label_map, soft_risk_map=None)
        return dataset, collate_fn

    def run_batch(self, batch):
        emb      = batch["embeddings"].to(self.device)
        mask     = batch["mask"].to(self.device)
        gene_ids = batch["gene_ids"].to(self.device)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16,
                             enabled=self.device.type == "cuda"):
            logits, rep = self.model.forward_with_rep(emb, mask, gene_ids)
        probs = torch.softmax(logits.float(), dim=-1)[:, 1]
        return rep.float(), probs, batch["label"], batch["sample_id"]


##  Auto-detect architecture from checkpoint

def detect_arch(ckpt, state_dict):
    """
    Priority:
      1. cfg["arch"] saved in the checkpoint config
      2. "gene_embed.weight" in state dict  → hier
      3. Key prefix "transformer."          → flat
         Key prefix "encoder."             → hier
    Returns "flat" or "hier", or None if undetermined.
    """
    cfg = ckpt.get("config", {})
    if "arch" in cfg:
        return cfg["arch"]
    if "gene_embed.weight" in state_dict:
        return "hier"
    if any(k.startswith("transformer.") for k in state_dict):
        return "flat"
    if any(k.startswith("encoder.") for k in state_dict):
        return "hier"
    return None

##  Main

def main():
    parser = argparse.ArgumentParser(
        description="Extract CLS representations — flat and hierarchical architectures"
    )
    parser.add_argument("--checkpoint", required=True,
                        help="Path to .pt checkpoint")
    parser.add_argument("--arch", choices=["flat", "hier"], default=None,
                        help="Architecture: 'flat' or 'hier'. "
                             "Auto-detected from checkpoint when omitted.")
    parser.add_argument("--flank", default="256",
                        help="Flank size label used in output filename")
    parser.add_argument("--output_dir", default=None,
                        help="Output directory (defaults to checkpoint folder)")
    parser.add_argument("--pt_file", default=None,
                        help="Override .pt data file path stored in checkpoint config")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="Inference batch size (default 32)")
    parser.add_argument("--pool_type",choices=["cls", "masked_mean", "attn"],
                        default=None, help="Override pooling type label for naming/metadata")
    args = parser.parse_args()

    device     = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    output_dir = args.output_dir or os.path.dirname(os.path.abspath(args.checkpoint))
    os.makedirs(output_dir, exist_ok=True)

    # ── 1. Load checkpoint ──────────────────────────────────────────────────────
    print(f"\nLoading checkpoint: {args.checkpoint}")
    ckpt       = torch.load(args.checkpoint, map_location=device, weights_only=False)
    cfg        = ckpt.get("config", CONFIG)

    if args.pool_type is not None:
        cfg["pool_type"] = args.pool_type
        
    state_dict = ckpt["state_dict"]
    print(f"  Epoch={ckpt['epoch']}  val_auc={ckpt['val_auc']:.4f}")

    # ── 2. Resolve architecture ─────────────────────────────────────────────────
    arch = args.arch or detect_arch(ckpt, state_dict)
    if arch is None:
        raise ValueError(
            "Cannot auto-detect architecture from checkpoint.\n"
            "Pass --arch flat  or  --arch hier explicitly."
        )
    print(f"  Architecture: {arch.upper()}")

    # ── 3. Resolve data .pt path ────────────────────────────────────────────────
    pt_file = resolve_pt_file(args, cfg)

    # ── 4. Build extractor + load data ──────────────────────────────────────────
    if arch == "flat":
        extractor    = FlatExtractor(cfg, device, state_dict)
        dataset, cfn = extractor.load_data(pt_file, cfg)
    else:
        # n_genes read from state_dict inside HierExtractor.__init__
        extractor    = HierExtractor(cfg, device, state_dict)
        dataset, cfn = extractor.load_data(pt_file, cfg)

    print(f"  Dataset  : {len(dataset)} samples")
    print(f"  Params   : {sum(p.numel() for p in extractor.model.parameters()):,}")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
        collate_fn=cfn,
    )

    # ── 5. Extract representations ──────────────────────────────────────────────
    all_reps, all_labels, all_probs, all_ids = [], [], [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Extracting [{arch}]"):
            rep, probs, labels, ids = extractor.run_batch(batch)
            all_reps.extend(rep.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
            all_labels.extend(labels.numpy())
            all_ids.extend(ids)

    all_reps   = np.array(all_reps,   dtype=np.float32)
    all_labels = np.array(all_labels, dtype=np.int32)
    all_probs  = np.array(all_probs,  dtype=np.float32)

    print(f"\nRepresentations shape : {all_reps.shape}")
    n_asd  = int(all_labels.sum())
    n_ctrl = len(all_labels) - n_asd
    print(f"Label split           : ASD={n_asd}, control={n_ctrl}")

    # ── 6. Save HDF5 ────────────────────────────────────────────────────────────
    tag      = "hier" if arch == "hier" else "flat"
    # out_path = os.path.join(output_dir, f"sample_{tag}_Aggr_{args.flank}_5k.h5")
    #out_path = os.path.join(output_dir, f"sample_{tag}_Adv_Aggr_{args.flank}_5k.h5") #updated on Apr 11 for saving adv_hier

    pool_tag =  args.pool_type or cfg.get("pool_type", "cls")
    out_path = os.path.join(output_dir, f"sample_{tag}_{pool_tag}_Aggr_{args.flank}_5k.h5")



    # out_path = os.path.join(output_dir, f"sample_{tag}_attn_Aggr_{args.flank}_5k.h5")

    print(f"Saving to: {out_path}")

    with h5py.File(out_path, "w") as f:
        f.attrs["arch"]       = arch
        f.attrs["flank"]      = args.flank
        f.attrs["checkpoint"] = args.checkpoint
        f.attrs["embed_dim"]  = cfg["embed_dim"]
        f.attrs["n_samples"]  = len(all_reps)
        f.attrs["pool_type"]  = pool_tag

        dt = h5py.string_dtype()
        ds = f.create_dataset("sample_ids", (len(all_ids),), dtype=dt)
        ds[:] = all_ids

        f.create_dataset("representations", data=all_reps,
                         compression="gzip", compression_opts=4)
        f.create_dataset("labels",   data=all_labels)
        f.create_dataset("prob_asd", data=all_probs)

    size_mb = os.path.getsize(out_path) / 1e6
    print(f"\n Saved {len(all_reps)} representations")
    print(f"    Shape : {all_reps.shape}  (n_samples x embed_dim)")
    print(f"    File  : {out_path}")
    print(f"    Size  : {size_mb:.1f} MB")

    # ── 7. Sanity check ─────────────────────────────────────────────────────────
    print("\nSanity check — reloading file:")
    with h5py.File(out_path, "r") as f:
        print(f"    sample_ids      : {f['sample_ids'].shape}")
        print(f"    representations : {f['representations'].shape}")
        print(f"    labels          : {f['labels'].shape}")
        sid0 = f["sample_ids"][0]
        if isinstance(sid0, bytes):
            sid0 = sid0.decode()
        print(f"    first sample    : {sid0} "
              f"label={f['labels'][0]} "
              f"prob_asd={f['prob_asd'][0]:.4f} "
              f"rep[:4]={f['representations'][0, :4]}")


if __name__ == "__main__":
    main()
