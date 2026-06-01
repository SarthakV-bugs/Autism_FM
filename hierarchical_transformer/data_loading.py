# """
# utils/data_loading.py
# ─────────────────────
# DDP-safe, shared-memory dataset loading.
#
# Strategy:
#   - Rank 0 loads the .pt file and stacks ALL embeddings and masks into
#     two large tensors, then moves those into shared memory (2 fd's total,
#     not 10,000).
#   - Other ranks wait at a barrier, then load from OS page cache (fast).
#   - RAM usage: ~29GB total regardless of number of GPUs.
#
# Usage:
#     from utils.data_loading import load_samples_ddp
#     samples = load_samples_ddp(CONFIG['pt_file'], rank, use_ddp)
# """
#
# import torch
# import torch.distributed as dist
#
#
# def load_samples_ddp(pt_file: str, rank: int, use_ddp: bool) -> list:
#     """
#     Load a .pt file containing a list of sample dicts safely under DDP.
#
#     Each sample dict has:
#         'embeddings'   : float32 tensor  [MAX_LEN, 1280]
#         'mask'         : bool tensor     [MAX_LEN]
#         'sample_id'    : str
#         'num_variants' : int
#
#     Returns:
#         list of sample dicts. Tensors are views into two large shared-memory
#         tensors (avoids the 'too many open files' problem).
#     """
#
#     # ── Single GPU: just load normally ──
#     if not use_ddp:
#         print(f"[Loader] Loading {pt_file} ...", flush=True)
#         samples = torch.load(pt_file, weights_only=False)
#         print(f"[Loader] Loaded {len(samples)} samples.", flush=True)
#         return samples
#
#     # ── DDP: rank 0 loads and stacks into 2 shared tensors ──
#     if rank == 0:
#         print(f"[Loader] Rank 0: loading {pt_file} ...", flush=True)
#         samples = torch.load(pt_file, weights_only=False)
#         n = len(samples)
#         print(f"[Loader] Rank 0: loaded {n} samples. Stacking into shared memory...", flush=True)
#
#         # Stack everything into two big tensors — only 2 file descriptors total
#         all_embeddings = torch.stack([s['embeddings'] for s in samples])  # [N, MAX_LEN, 1280]
#         all_masks      = torch.stack([s['mask']       for s in samples])  # [N, MAX_LEN]
#
#         # Move the two big tensors to shared memory
#         all_embeddings.share_memory_()
#         all_masks.share_memory_()
#
#         # Rebuild sample list as views (zero-copy slices of the big tensors)
#         shared_samples = []
#         for i, s in enumerate(samples):
#             shared_samples.append({
#                 'embeddings':   all_embeddings[i],
#                 'mask':         all_masks[i],
#                 'sample_id':    s['sample_id'],
#                 'num_variants': s['num_variants'],
#             })
#
#         print(f"[Loader] Rank 0: shared memory ready "
#               f"(embeddings {tuple(all_embeddings.shape)}, "
#               f"masks {tuple(all_masks.shape)}).", flush=True)
#
#         dist.barrier()
#         return shared_samples
#
#     else:
#         print(f"[Loader] Rank {rank}: waiting for rank 0 to load data...", flush=True)
#         dist.barrier()
#
#         # File is already in OS page cache — reads from RAM, not disk
#         print(f"[Loader] Rank {rank}: loading from page cache...", flush=True)
#         samples = torch.load(pt_file, weights_only=False)
#
#         # Stack + share for this rank too (consistent interface)
#         all_embeddings = torch.stack([s['embeddings'] for s in samples])
#         all_masks      = torch.stack([s['mask']       for s in samples])
#         all_embeddings.share_memory_()
#         all_masks.share_memory_()
#
#         shared_samples = []
#         for i, s in enumerate(samples):
#             shared_samples.append({
#                 'embeddings':   all_embeddings[i],
#                 'mask':         all_masks[i],
#                 'sample_id':    s['sample_id'],
#                 'num_variants': s['num_variants'],
#             })
#
#         print(f"[Loader] Rank {rank}: ready.", flush=True)
#         return shared_samples





"""08/04/2026 Updated code for 1024 flank size
1. Removes shared memory call to prevent running out of memory
2. Removes torch.stack() call to prevent memory duplication from 29GB of 1024 to 58GB"""



import torch
import torch.distributed as dist
import time


def load_samples_ddp(pt_file: str, rank: int, use_ddp: bool) -> list:

    if not use_ddp:
        print(f"[Loader] Loading {pt_file} ...", flush=True)
        samples = torch.load(pt_file, weights_only=False)
        print(f"[Loader] Loaded {len(samples)} samples.", flush=True)
        return samples

    if rank == 0:
        print(f"[Loader] Rank 0: loading {pt_file} ...", flush=True)
        samples = torch.load(pt_file, weights_only=False)
        n = len(samples)
        print(f"[Loader] Rank 0: loaded {n} samples.", flush=True)
        dist.barrier()

    else:
        print(f"[Loader] Rank {rank}: waiting for rank 0...", flush=True)
        dist.barrier()

        time.sleep(rank * 10)  # stagger to avoid I/O contention
        print(f"[Loader] Rank {rank}: loading from page cache...", flush=True)
        samples = torch.load(pt_file, weights_only=False)
        print(f"[Loader] Rank {rank}: ready.", flush=True)

    return samples













# """ older code , where 10k FDs were created, way more than what OS can support
# utils/data_loading.py
# ─────────────────────
# DDP-safe, shared-memory dataset loading.
#
# Strategy:
#   1. Rank 0 loads the .pt file (once) and copies tensors into shared memory
#   2. All other ranks wait at a barrier
#   3. All ranks attach to the same shared memory — zero extra disk I/O
#   4. RAM usage: ~29GB total (not 29GB × 4)
#
# Usage:
#     from utils.data_loading import load_samples_ddp
#     samples = load_samples_ddp(CONFIG['pt_file'], rank, use_ddp)
# """
#
# import torch
# import torch.distributed as dist
#
#
# def load_samples_ddp(pt_file: str, rank: int, use_ddp: bool) -> list:
#     """
#     Load a .pt file containing a list of sample dicts safely under DDP.
#
#     Each sample dict is expected to have:
#         'embeddings'   : float32 tensor  [MAX_LEN, 1280]
#         'mask'         : bool tensor     [MAX_LEN]
#         'sample_id'    : str
#         'num_variants' : int
#
#     Returns:
#         list of sample dicts with tensors in shared memory (rank 0)
#         or loaded normally (no_ddp mode).
#     """
#
#     # ── Single GPU: just load normally ──
#     if not use_ddp:
#         print(f"[Loader] Loading {pt_file} ...", flush=True)
#         samples = torch.load(pt_file, weights_only=False)
#         print(f"[Loader] Loaded {len(samples)} samples.", flush=True)
#         return samples
#
#     # ── DDP: rank 0 loads, shares, others wait ──
#     if rank == 0:
#         print(f"[Loader] Rank 0: loading {pt_file} ...", flush=True)
#         samples = torch.load(pt_file, weights_only=False)
#         print(f"[Loader] Rank 0: loaded {len(samples)} samples. Moving to shared memory...", flush=True)
#
#         # Move tensors into shared memory so other processes can access them
#         # without any additional disk I/O
#         for s in samples:
#             s['embeddings'] = s['embeddings'].share_memory_()
#             s['mask']       = s['mask'].share_memory_()
#
#         print(f"[Loader] Rank 0: shared memory ready.", flush=True)
#
#         # Signal other ranks that data is ready
#         dist.barrier()
#
#         return samples
#
#     else:
#         # Non-zero ranks: wait for rank 0 to finish loading
#         print(f"[Loader] Rank {rank}: waiting for rank 0 to load data...", flush=True)
#         dist.barrier()
#
#         # Now load — the OS page cache will serve this from RAM, not disk
#         # (rank 0 already pulled the file into page cache)
#         print(f"[Loader] Rank {rank}: loading from page cache...", flush=True)
#         samples = torch.load(pt_file, weights_only=False)
#
#         # Attach to shared memory tensors
#         for s in samples:
#             s['embeddings'] = s['embeddings'].share_memory_()
#             s['mask']       = s['mask'].share_memory_()
#
#         print(f"[Loader] Rank {rank}: ready.", flush=True)
#         return samples
