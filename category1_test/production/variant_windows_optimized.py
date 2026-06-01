
#!/usr/bin/env python3
"""
variant_windows_gene_aware_fixed_optimized.py

Extract variant-centered FASTA windows from SFARI Category 1 genes only.
Optimized for gVCF interval handling, memory, and gene lookup.
"""

import argparse
import os
import glob
import hashlib
import random
from bisect import bisect_left
from multiprocessing import Pool, cpu_count

from tqdm import tqdm
import pysam


# Global reference handle (one per worker process)
ref_fasta = None


def init_worker(ref_path):
    """Initializer for worker processes: open reference FASTA once per process."""
    global ref_fasta
    ref_fasta = pysam.FastaFile(ref_path)


def load_gene_regions(bed_file):
    """Load gene regions from BED file.

    Returns
    -------
    dict
        {chrom: [(start, end, gene_name), ...]} with intervals sorted by start.
    """
    gene_regions = {}
    with open(bed_file) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            parts = line.strip().split('	')
            chrom = parts[0]
            start = int(parts[1])
            end = int(parts[2])
            gene_name = parts[3] if len(parts) > 3 else "UNKNOWN"

            gene_regions.setdefault(chrom, []).append((start, end, gene_name))

    # sort by start for each chromosome so we can binary-search
    for chrom in gene_regions:
        gene_regions[chrom].sort(key=lambda x: x[0])

    return gene_regions


def variant_overlaps_gene(chrom, var_start, var_end, gene_regions):
    """Return gene name if interval [var_start, var_end) overlaps a gene.

    Uses half-open intervals consistent with BED (0-based, end-exclusive).
    Two intervals [a1, a2) and [b1, b2) overlap iff
    not (a2 <= b1 or b2 <= a1).
    """
    if chrom not in gene_regions:
        return None

    intervals = gene_regions[chrom]  # list of (gene_start, gene_end, gene_name)

    # Binary search by start coordinate to find first candidate interval
    idx = bisect_left(intervals, (var_start, 0, ""))

    # Check neighbors (idx-1, idx, idx+1) as potential overlaps
    for i in range(max(0, idx - 1), min(len(intervals), idx + 2)):
        gene_start, gene_end, gene_name = intervals[i]
        if not (var_end <= gene_start or gene_end <= var_start):
            return gene_name

    return None


def write_fasta_entry(fp, header, seq):
    fp.write(f">{header}
")
    for i in range(0, len(seq), 60):
        fp.write("".join(seq[i:i + 60]) + "
")


def extract_variant_windows(vcf_file, out_dir, gene_regions, flank,
                           qual_thresh, dp_thresh, gq_thresh, max_windows,
                           seed, shard_id, shards):
    """Process one VCF/gVCF file and write gene-overlapping variant windows.

    Returns (sample_name, status, n_windows, genes_hit).
    """
    global ref_fasta

    basename = os.path.basename(vcf_file)
    sample_name = os.path.splitext(basename)[0]

    out_subdir = os.path.join(out_dir, f"shard_{shard_id}")
    os.makedirs(out_subdir, exist_ok=True)
    out_fpath = os.path.join(out_subdir, f"{sample_name}_variants.fa")

    # require tabix index
    if not os.path.exists(vcf_file + ".tbi"):
        return (sample_name, "skipped_no_tbi", 0, set())

    try:
        vcf = pysam.VariantFile(vcf_file)
    except Exception as e:
        return (sample_name, f"vcf_open_error:{e}", 0, set())

    sample = list(vcf.header.samples)[0] if vcf.header.samples else None
    if sample is None:
        return (sample_name, "no_sample_in_vcf", 0, set())

    windows = []
    genes_hit = set()

    # Only iterate chromosomes that actually have genes
    for chrom in gene_regions.keys():
        if chrom not in ref_fasta.references:
            continue

        chrom_len = ref_fasta.get_reference_length(chrom)

        for rec in vcf.fetch(chrom):
            # Filter non-variant gVCF reference blocks early
            if rec.alts is None:
                continue
            if all(alt == "<*>" for alt in rec.alts):  # pure reference block
                continue

            # remove symbolic gVCF allele from list, if present
            real_alts = [alt for alt in rec.alts if alt != "<*>"]
            if not real_alts:
                continue

            # PASS filter
            if "PASS" not in list(rec.filter):
                continue

            # QUAL filter
            if rec.qual is None or rec.qual < qual_thresh:
                continue

            # Genotype presence
            gt = rec.samples.get(sample, {}).get("GT", None)
            if gt is None or all(g is None for g in gt):
                continue

            # Exclude homozygous reference
            if gt == (0, 0):
                continue

            # Sample-level DP filter
            sample_dp = rec.samples[sample].get("DP", None)
            if dp_thresh is not None and sample_dp is not None and sample_dp < dp_thresh:
                continue

            # Sample-level GQ filter
            sample_gq = rec.samples[sample].get("GQ", None)
            if gq_thresh is not None and sample_gq is not None and sample_gq < gq_thresh:
                continue

            # Variant genomic interval (0-based half-open)
            var_start = rec.pos - 1
            if "END" in rec.info:
                var_end = rec.info["END"]  # END is 1-based inclusive -> 0-based exclusive
            else:
                var_end = var_start + len(rec.ref)

            # Gene overlap check
            gene_name = variant_overlaps_gene(rec.chrom, var_start, var_end, gene_regions)
            if gene_name is None:
                continue
            genes_hit.add(gene_name)

            # Window coordinates (still centered on variant start)
            start0 = rec.pos - 1
            end0 = start0 + len(rec.ref)
            region_start = max(0, start0 - flank)
            region_end = min(chrom_len, end0 + flank)
            if region_end <= region_start:
                continue

            # Choose non-reference allele index
            allele_index = None
            for idx in gt:
                if idx is not None and idx > 0:
                    allele_index = idx
                    break
            if allele_index is None:
                allele_index = gt[0] if gt[0] is not None else 0

            alleles = [rec.ref] + real_alts
            try:
                allele_seq = alleles[allele_index]
            except Exception:
                allele_seq = rec.ref

            windows.append(
                (
                    chrom,
                    rec.pos,
                    region_start,
                    region_end,
                    start0 - region_start,
                    len(rec.ref),
                    allele_seq,
                    gene_name,
                )
            )

    if not windows:
        return (sample_name, "no_gene_variants", 0, genes_hit)

    # Deterministic subsample with stable hash
    stable_seed = seed + int(hashlib.md5(sample_name.encode()).hexdigest()[:8], 16)
    rng = random.Random(stable_seed)
    if max_windows is not None and len(windows) > max_windows:
        windows = rng.sample(windows, max_windows)

    with open(out_fpath, "w") as out:
        for chrom, pos, rstart, rend, rel_start, ref_len, allele_seq, gene_name in windows:
            seq = list(ref_fasta.fetch(chrom, rstart, rend))
            rel_end = rel_start + ref_len
            seq[rel_start:rel_end] = list(allele_seq)
            header = (
                f"{sample_name}|{gene_name}|{chrom}:{pos}|"
                f"{rstart + 1}-{rend}|reflen={ref_len}|allele={allele_seq}"
            )
            write_fasta_entry(out, header, seq)

    return (sample_name, "ok", len(windows), genes_hit)


def worker_args(i, vcf_file, args, gene_regions):
    shard_id = i % args.shards
    return (
        vcf_file,
        args.out_dir,
        gene_regions,
        args.flank,
        args.qual,
        args.dp,
        args.gq,
        args.max_windows,
        args.seed,
        shard_id,
        args.shards,
    )


def run_extract(arg_tuple):
    return extract_variant_windows(*arg_tuple)


def main():
    parser = argparse.ArgumentParser(
        description="Extract variant windows from SFARI genes (gVCF interval-aware, optimized)."
    )
    parser.add_argument("--vcf_dir", required=True,
                        help="Directory containing .vcf.gz or .gvcf.gz files")
    parser.add_argument("--ref", required=True,
                        help="Reference FASTA file")
    parser.add_argument("--genes", required=True,
                        help="BED file with gene regions (SFARI Category 1)")
    parser.add_argument("--out_dir", required=True,
                        help="Output directory for shard folders")
    parser.add_argument("--flank", type=int, default=1024,
                        help="Flank size (bp) on each side of variant (default 1024)")
    parser.add_argument("--qual", type=float, default=30.0,
                        help="Minimum QUAL threshold (default 30)")
    parser.add_argument("--dp", type=int, default=10,
                        help="Minimum per-sample DP (FORMAT/DP)")
    parser.add_argument("--gq", type=int, default=20,
                        help="Minimum per-sample GQ (FORMAT/GQ)")
    parser.add_argument("--max_windows", type=int, default=None,
                        help="Max windows per sample (None for no cap)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducible subsampling")
    parser.add_argument("--workers", type=int, default=max(1, cpu_count() - 1),
                        help="Number of CPU workers")
    parser.add_argument("--shards", type=int, default=4,
                        help="Number of output shards")

    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[INFO] Loading gene regions from {args.genes}")
    gene_regions = load_gene_regions(args.genes)
    total_genes = sum(len(regs) for regs in gene_regions.values())
    print(f"[INFO] Loaded {total_genes} gene regions across {len(gene_regions)} chromosomes")

    vcf_files = sorted(
        glob.glob(os.path.join(args.vcf_dir, "*.vcf.gz")) +
        glob.glob(os.path.join(args.vcf_dir, "*.gvcf.gz"))
    )
    if not vcf_files:
        print(f"[ERROR] No VCF/gVCF files found in {args.vcf_dir}")
        return

    # Cap workers to something reasonable to avoid RAM blowup
    workers = min(args.workers, 8)

    print(f"[INFO] Found {len(vcf_files)} VCF/gVCF files to process.")
    print(f"[INFO] Using {workers} workers, {args.shards} shards.")

    task_list = [worker_args(i, vcf_file, args, gene_regions)
                 for i, vcf_file in enumerate(vcf_files)]

    results = []
    with Pool(processes=workers, initializer=init_worker, initargs=(args.ref,)) as pool:
        for res in tqdm(pool.imap_unordered(run_extract, task_list), total=len(task_list)):
            results.append(res)

    ok = [r for r in results if r[1] == "ok"]
    skipped = [r for r in results if r[1] != "ok"]

    print(f"
[INFO] Successfully created FASTA for {len(ok)}/{len(vcf_files)} samples.")
    if ok:
        total_variants = sum(r[2] for r in ok)
        all_genes = set()
        for r in ok:
            all_genes.update(r[3])
        print(f"[INFO] Total variants extracted: {total_variants}")
        print(f"[INFO] Unique genes hit: {len(all_genes)}")
        print(f"[INFO] Average variants per sample: {total_variants / len(ok):.1f}")

    if skipped:
        print("
[INFO] Skipped samples summary:")
        for sname, status, n, genes in skipped[:10]:
            print(f"  - {sname}: {status}")
        if len(skipped) > 10:
            print(f"  ... and {len(skipped) - 10} more")


if __name__ == "__main__":
    main()
