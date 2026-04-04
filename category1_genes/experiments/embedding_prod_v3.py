"""
Fast embedding extraction + HDF5 writing optimized for network mounts (CIFS/SMB).
Multi-GPU via sharding: run multiple processes with different --shard_id values.
USAGE : currently used to generate embeddings for the project
"""

import os
import sys
import time
import shutil
import argparse
from datetime import datetime

import h5py
import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel
from datasets import load_from_disk


MODEL_NAME_DEFAULT = "InstaDeepAI/nucleotide-transformer-500m-human-ref"
EMBED_DIM_DEFAULT = 1280


def parse_metadata(variant_id: str):
    """Extract gene, chr, pos from header like: something|GENE|chr1:123|..."""
    parts = (variant_id or "").split("|")
    gene = parts[1] if len(parts) > 1 else "UNKNOWN"
    chr_pos = parts[2] if len(parts) > 2 else "chr0:0"
    chromosome = chr_pos.split(":")[0] if ":" in chr_pos else chr_pos
    position = int(chr_pos.split(":")[1]) if ":" in chr_pos else 0
    return gene, chromosome, position


def choose_scratch_dir(prefer_shm: bool = False):
    """Choose local scratch directory."""
    candidates = []
    if prefer_shm:
        candidates.append("/dev/shm")
    candidates.append("/tmp")
    candidates.append(os.getcwd())

    for d in candidates:
        try:
            os.makedirs(d, exist_ok=True)
            usage = shutil.disk_usage(d)
            if usage.free > 10 * (1024**3):
                return d
        except Exception:
            continue
    return os.getcwd()


def safe_move(src: str, dst: str):
    """Move across filesystems safely."""
    os.makedirs(os.path.dirname(os.path.abspath(dst)) or ".", exist_ok=True)
    try:
        os.replace(src, dst)
    except OSError:
        shutil.move(src, dst)


def iter_samples_contiguous(dataset, sort_by_sample: bool = False, shard_id: int = 0, num_shards: int = 1):
    """
    Yield (sample_id, records_list) for this shard only.
    Sharding: sample_index % num_shards == shard_id
    """
    if sort_by_sample:
        print(f"[INFO] Sorting dataset by sample_id...")
        dataset = dataset.sort("sample_id")

    seen = set()
    current_sid = None
    buffer = []
    sample_idx = 0

    for rec in dataset:
        sid = rec.get("sample_id", None)
        if sid is None:
            sid = f"sample_missing_{id(rec)}"

        if current_sid is None:
            current_sid = sid
            buffer = [rec]
            continue

        if sid == current_sid:
            buffer.append(rec)
            continue

        # sample boundary
        if current_sid in seen:
            raise RuntimeError(
                "Detected repeated sample_id; dataset not grouped. Use --sort_by_sample."
            )
        seen.add(current_sid)
        
        # Check if this sample belongs to our shard
        if sample_idx % num_shards == shard_id:
            yield current_sid, buffer
        
        sample_idx += 1

        if sid in seen:
            raise RuntimeError(f"Sample {sid} appears non-contiguously; use --sort_by_sample.")

        current_sid = sid
        buffer = [rec]

    # last sample
    if current_sid is not None:
        if current_sid in seen:
            raise RuntimeError("Repeated sample_id at end; use --sort_by_sample.")
        if sample_idx % num_shards == shard_id:
            yield current_sid, buffer


def build_embeddings_for_sample(model, tokenizer, device, records, batch_size: int):
    """Compute mean-pooled embeddings for all variants in one sample."""
    variant_ids = []
    genes = []
    chromosomes = []
    positions = []
    all_emb = []

    for r in records:
        vid = r.get("variant_id", "")
        variant_ids.append(vid)
        g, c, p = parse_metadata(vid)
        genes.append(g)
        chromosomes.append(c)
        positions.append(p)

    positions = np.asarray(positions, dtype=np.int64)

    model.eval()
    with torch.inference_mode():
        for i in range(0, len(records), batch_size):
            batch = records[i : i + batch_size]

            batch_input_ids = [b["input_ids"] for b in batch]
            batch_attention = [b["attention_mask"] for b in batch]

            padded = tokenizer.pad(
                {"input_ids": batch_input_ids, "attention_mask": batch_attention},
                padding=True,
                return_tensors="pt",
            )

            padded = {k: v.to(device) for k, v in padded.items()}

            outputs = model(**padded)
            last = outputs.last_hidden_state
            mask = padded["attention_mask"].unsqueeze(-1)

            denom = mask.sum(dim=1).clamp(min=1)
            emb = (last * mask).sum(dim=1) / denom

            all_emb.append(emb.detach().to("cpu", dtype=torch.float32).numpy())

            del outputs, last, emb, padded, mask, denom

    embeddings = np.vstack(all_emb) if all_emb else np.zeros((0, EMBED_DIM_DEFAULT), dtype=np.float32)
    return embeddings, variant_ids, genes, chromosomes, positions


def create_resizable_dataset(hf, name, dtype, chunk_len, compression, compression_opts, shuffle=True):
    """Create resizable 1D dataset."""
    kwargs = dict(
        shape=(0,),
        maxshape=(None,),
        dtype=dtype,
        chunks=(chunk_len,),
        shuffle=shuffle,
    )
    if compression is not None:
        kwargs["compression"] = compression
        if compression == "gzip":
            kwargs["compression_opts"] = int(compression_opts)
    return hf.create_dataset(name, **kwargs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_path", default="/mnt/data/shyam/sarthak/SPARK_DAFT/processed_dataset_tokenized")
    ap.add_argument("--model_name", default=MODEL_NAME_DEFAULT)
    ap.add_argument("--output_final", default="/mnt/data/shyam/sarthak/SPARK_DAFT/variant_embeddings_flat.h5")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--chunk_rows", type=int, default=128)
    ap.add_argument("--prefer_shm", action="store_true")
    ap.add_argument("--sort_by_sample", action="store_true")
    ap.add_argument("--compression", default="lzf", choices=["lzf", "gzip", "none"])
    ap.add_argument("--gzip_level", type=int, default=1)
    ap.add_argument("--shard_id", type=int, default=0, help="Shard ID for multi-GPU (0-indexed)")
    ap.add_argument("--num_shards", type=int, default=1, help="Total number of shards")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    scratch_dir = choose_scratch_dir(prefer_shm=args.prefer_shm)
    os.environ["TMPDIR"] = scratch_dir

    # Append shard suffix to output filename
    base, ext = os.path.splitext(args.output_final)
    if args.num_shards > 1:
        output_final = f"{base}.part{args.shard_id}{ext}"
    else:
        output_final = args.output_final

    local_out = os.path.join(
        scratch_dir,
        f".{os.path.basename(output_final)}.partial.{os.getpid()}"
    )

    print(f"[INFO] Shard {args.shard_id}/{args.num_shards}")
    print(f"[INFO] Device: {device}")
    print(f"[INFO] Dataset path: {args.dataset_path}")
    print(f"[INFO] Output (local scratch): {local_out}")
    print(f"[INFO] Output (final): {output_final}")
    print(f"[INFO] compression: {args.compression}")

    print(f"[INFO] Loading tokenizer/model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(args.model_name, trust_remote_code=True).to(device)

    print(f"[INFO] Loading dataset from disk...")
    dataset = load_from_disk(args.dataset_path)
    print(f"[INFO] Loaded {len(dataset):,} records")

    str_dt = h5py.string_dtype(encoding="utf-8")

    compression = None
    compression_opts = None
    if args.compression == "gzip":
        compression = "gzip"
        compression_opts = args.gzip_level
    elif args.compression == "lzf":
        compression = "lzf"

    t0 = time.time()

    try:
        with h5py.File(local_out, "w", libver="latest") as hf:
            hf.attrs["model"] = args.model_name
            hf.attrs["date_created"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            hf.attrs["dataset_source"] = args.dataset_path
            hf.attrs["embedding_dim"] = EMBED_DIM_DEFAULT
            hf.attrs["shard_id"] = args.shard_id
            hf.attrs["num_shards"] = args.num_shards

            index_group = hf.create_group("index")

            try:
                emb_ds = hf.create_dataset(
                    "embeddings",
                    shape=(0, EMBED_DIM_DEFAULT),
                    maxshape=(None, EMBED_DIM_DEFAULT),
                    dtype=np.float32,
                    chunks=(args.chunk_rows, EMBED_DIM_DEFAULT),
                    compression=compression,
                    compression_opts=(compression_opts if compression == "gzip" else None),
                    shuffle=True,
                )
            except (ValueError, TypeError) as e:
                print(f"[WARN] LZF failed: {e}, falling back to gzip:1")
                emb_ds = hf.create_dataset(
                    "embeddings",
                    shape=(0, EMBED_DIM_DEFAULT),
                    maxshape=(None, EMBED_DIM_DEFAULT),
                    dtype=np.float32,
                    chunks=(args.chunk_rows, EMBED_DIM_DEFAULT),
                    compression="gzip",
                    compression_opts=1,
                    shuffle=True,
                )
                hf.attrs["compression_fallback"] = "gzip:1"

            meta_chunk = max(4096, args.chunk_rows * 4)

            try:
                variant_id_ds = create_resizable_dataset(hf, "variant_ids", str_dt, meta_chunk, compression, compression_opts)
                gene_ds = create_resizable_dataset(hf, "genes", str_dt, meta_chunk, compression, compression_opts)
                chrom_ds = create_resizable_dataset(hf, "chromosomes", str_dt, meta_chunk, compression, compression_opts)
            except (ValueError, TypeError):
                print(f"[WARN] String metadata compression failed, using gzip:1")
                variant_id_ds = create_resizable_dataset(hf, "variant_ids", str_dt, meta_chunk, "gzip", 1)
                gene_ds = create_resizable_dataset(hf, "genes", str_dt, meta_chunk, "gzip", 1)
                chrom_ds = create_resizable_dataset(hf, "chromosomes", str_dt, meta_chunk, "gzip", 1)

            pos_ds = hf.create_dataset(
                "positions",
                shape=(0,),
                maxshape=(None,),
                dtype=np.int64,
                chunks=(meta_chunk,),
                compression=(compression if compression is not None else None),
                compression_opts=(compression_opts if compression == "gzip" else None),
                shuffle=True,
            )

            out_sample_ids = []
            out_offsets = []
            out_num_variants = []

            row = 0
            sample_iter = iter_samples_contiguous(
                dataset, 
                sort_by_sample=args.sort_by_sample,
                shard_id=args.shard_id,
                num_shards=args.num_shards
            )

            pbar = tqdm(sample_iter, desc=f"Shard {args.shard_id} processing", unit="sample")
            for sample_id, records in pbar:
                out_sample_ids.append(sample_id)
                out_offsets.append(row)

                emb_np, vids, genes, chroms, pos = build_embeddings_for_sample(
                    model=model,
                    tokenizer=tokenizer,
                    device=device,
                    records=records,
                    batch_size=args.batch_size,
                )

                n = emb_np.shape[0]
                out_num_variants.append(n)

                new_row = row + n
                emb_ds.resize((new_row, EMBED_DIM_DEFAULT))
                variant_id_ds.resize((new_row,))
                gene_ds.resize((new_row,))
                chrom_ds.resize((new_row,))
                pos_ds.resize((new_row,))

                emb_ds[row:new_row, :] = emb_np
                variant_id_ds[row:new_row] = np.asarray(vids, dtype=object)
                gene_ds[row:new_row] = np.asarray(genes, dtype=object)
                chrom_ds[row:new_row] = np.asarray(chroms, dtype=object)
                pos_ds[row:new_row] = pos

                row = new_row

                pbar.set_postfix(
                    variants=n,
                    total_variants=row,
                    last_sample=str(sample_id)[:24],
                )

            out_offsets.append(row)

            index_group.create_dataset("sample_ids", data=np.asarray(out_sample_ids, dtype=object), dtype=str_dt)
            index_group.create_dataset("sample_offsets", data=np.asarray(out_offsets, dtype=np.int64))
            index_group.create_dataset("num_variants", data=np.asarray(out_num_variants, dtype=np.int32))

            hf.attrs["total_samples"] = len(out_sample_ids)
            hf.attrs["total_variants"] = int(row)

    except Exception:
        print(f"[ERROR] Failed; keeping partial: {local_out}")
        raise

    dt = time.time() - t0
    print(f"[INFO] Shard {args.shard_id} complete in {dt/60:.1f} min")
    print(f"[INFO] Moving to: {output_final}")
    safe_move(local_out, output_final)
    print(f"[SUCCESS] Shard {args.shard_id} done.")


if __name__ == "__main__":
    main()

