"""
utils/data_loading.py
─────────────────────
DDP-safe dataset loading without barrier during file I/O.

Strategy:
  - All ranks load independently, staggered by rank index
  - Rank 0 loads first; by the time rank 1 starts, the file is in OS page cache
  - No barrier during loading = no timeout risk from slow disk I/O
  - Single barrier AFTER all ranks finish = safe sync point
  - RAM usage: file loaded once into page cache, all ranks read from RAM
"""

import time
import torch
import torch.distributed as dist


def load_samples_ddp(pt_file: str, rank: int, use_ddp: bool) -> list:
    """
    Load .pt file safely under DDP without risking barrier timeout.

    Each sample dict has:
        embeddings   : float32 tensor [MAX_LEN, 1280]
        mask         : bool tensor    [MAX_LEN]
        sample_id    : str
        num_variants : int
    """

    # ── Single GPU: just load ──
    if not use_ddp:
        print(f"[Loader] Loading {pt_file} ...", flush=True)
        samples = torch.load(pt_file, weights_only=False)
        print(f"[Loader] Loaded {len(samples)} samples.", flush=True)
        return samples

    # ── DDP: staggered load, no barrier during I/O ──
    # Rank 0 loads immediately. Other ranks wait so that by the time they
    # start reading, rank 0 has pulled the file into the OS page cache.
    # Page cache is shared across all processes on the same machine,
    # so ranks 1-3 effectively read from RAM, not disk.
    stagger_seconds = rank * 20   # 0s, 20s, 40s, 60s
    if stagger_seconds > 0:
        print(f"[Loader] Rank {rank}: waiting {stagger_seconds}s for page cache...",
              flush=True)
        time.sleep(stagger_seconds)

    print(f"[Loader] Rank {rank}: loading {pt_file} ...", flush=True)
    samples = torch.load(pt_file, weights_only=False)
    print(f"[Loader] Rank {rank}: loaded {len(samples)} samples.", flush=True)

    # Single barrier AFTER all ranks have finished loading
    # By this point all ranks are done, so the barrier resolves instantly
    dist.barrier()
    print(f"[Loader] Rank {rank}: ready.", flush=True)

    return samples