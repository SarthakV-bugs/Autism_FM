#!/usr/bin/env python3
"""
variant_windows_gene_aware.py

Extracts variant-centered FASTA windows from SFARI Category 1 genes only.
FIXED: Properly handles gVCF intervals using END tag for overlap detection.
USAGE: Used for generating FASTA sequences for the current project work (04/04 update)
"""

import argparse
import os
import glob
import hashlib
import random
from multiprocessing import Pool, cpu_count
from tqdm import tqdm
import pysam

def load_gene_regions(bed_file):
    """
    Load gene regions from BED file.
    Returns dict: {chrom: [(start, end, gene_name), ...]}
    """
    gene_regions = {}
    with open(bed_file) as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            parts = line.strip().split('\t')
            chrom = parts[0]
            start = int(parts[1])
            end = int(parts[2])
            gene_name = parts[3] if len(parts) > 3 else "UNKNOWN"

            if chrom not in gene_regions:
                gene_regions[chrom] = []
            gene_regions[chrom].append((start, end, gene_name))

    for chrom in gene_regions:
        gene_regions[chrom].sort()

    return gene_regions

def variant_overlaps_gene(chrom, var_start, var_end, gene_regions):
    """
    Check if variant interval [var_start, var_end] overlaps any gene region.
    Uses proper interval overlap logic: two intervals overlap if NOT (a.end < b.start OR b.end < a.start)

    Args:
        chrom: chromosome name
        var_start: variant start position (0-based)
        var_end: variant end position (0-based, exclusive)
        gene_regions: dict of gene intervals

    Returns:
        gene_name or None
    """
    if chrom not in gene_regions:
        return None

    for gene_start, gene_end, gene_name in gene_regions[chrom]:
        # Interval overlap: NOT (variant ends before gene starts OR gene ends before variant starts)
        if not (var_end <= gene_start or gene_end <= var_start):
            return gene_name
        # Early exit if we've passed the variant (genes are sorted),
        #“Stop looping; we’ve gone past the region where overlap is even possible.”
        if gene_start > var_end:
            break

    return None

def write_fasta_entry(fp, header, seq):
    fp.write(f">{header}\n")
    for i in range(0, len(seq), 60):
        fp.write("".join(seq[i:i+60]) + "\n")

def extract_variant_windows(vcf_file, ref_fasta, out_dir, gene_regions, flank,
                           qual_thresh, dp_thresh, gq_thresh, max_windows,
                           seed, shard_id, shards):
    """
    Process one VCF/gVCF file: extract gene-overlapping variants only.
    FIXED: Uses END tag from gVCF records for proper interval overlap.

    Returns (sample_name, status, n_windows, genes_hit).
    """
    basename = os.path.basename(vcf_file)
    sample_name = os.path.splitext(basename)[0]
    out_subdir = os.path.join(out_dir, f"shard_{shard_id}")
    os.makedirs(out_subdir, exist_ok=True)
    out_fpath = os.path.join(out_subdir, f"{sample_name}_variants.fa")

    if not os.path.exists(vcf_file + ".tbi"):
        return (sample_name, "skipped_no_tbi", 0, set())

    try:
        ref = pysam.FastaFile(ref_fasta)
    except Exception as e:
        return (sample_name, f"ref_open_error:{e}", 0, set())

    try:
        vcf = pysam.VariantFile(vcf_file)
    except Exception as e:
        return (sample_name, f"vcf_open_error:{e}", 0, set())

    sample = list(vcf.header.samples)[0] if vcf.header.samples else None
    if sample is None:
        return (sample_name, "no_sample_in_vcf", 0, set())

    windows = []
    genes_hit = set()

    for chrom in ref.references:
        chrom_len = ref.get_reference_length(chrom)

        for rec in vcf.fetch(chrom):
            # Calculate variant interval (0-based)
            var_start = rec.pos - 1  # VCF is 1-based, convert to 0-based

            # Get END position from INFO field (gVCF records have END tag)
            if 'END' in rec.info:
                var_end = rec.info['END']  # Already 0-based exclusive in VCF spec
            else:
                var_end = var_start + len(rec.ref)  # For regular variants

            # Gene overlap filter (FIXED: uses interval overlap)
            gene_name = variant_overlaps_gene(rec.chrom, var_start, var_end, gene_regions)
            if gene_name is None:
                continue

            genes_hit.add(gene_name)

            # ALT existence
            if rec.alts is None:
                continue

            # gVCF <*> handling
            if all(alt == "<*>" for alt in rec.alts):
                continue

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

            # Window coordinates (0-based)
            start0 = rec.pos - 1
            end0 = start0 + len(rec.ref)
            region_start = max(0, start0 - flank)
            region_end = min(chrom_len, end0 + flank)

            if region_end <= region_start:
                continue

            # Choose non-reference allele when present
            allele_index = None
            for idx in gt:
                if idx is not None and idx > 0:
                    allele_index = idx
                    break

            if allele_index is None:
                allele_index = gt[0] if gt[0] is not None else 0

            # Build allele list from real_alts
            alleles = [rec.ref] + real_alts

            try:
                allele_seq = alleles[allele_index]
            except Exception:
                allele_seq = rec.ref

            windows.append((chrom, rec.pos, region_start, region_end,
                          start0 - region_start, len(rec.ref), allele_seq, gene_name))

    if not windows:
        return (sample_name, "no_gene_variants", 0, genes_hit)

    # Deterministic subsample with stable hash
    stable_seed = seed + int(hashlib.md5(sample_name.encode()).hexdigest()[:8], 16)
    rng = random.Random(stable_seed)

    if max_windows is not None and len(windows) > max_windows:
        windows = rng.sample(windows, max_windows)

    with open(out_fpath, "w") as out:
        for chrom, pos, rstart, rend, rel_start, ref_len, allele_seq, gene_name in windows:
            seq = list(ref.fetch(chrom, rstart, rend))
            rel_end = rel_start + ref_len
            seq[rel_start:rel_end] = list(allele_seq)
            header = f"{sample_name}|{gene_name}|{chrom}:{pos}|{rstart+1}-{rend}|reflen={ref_len}|allele={allele_seq}"
            write_fasta_entry(out, header, seq)

    return (sample_name, "ok", len(windows), genes_hit)

def worker_args(i, vcf_file, args, gene_regions):
    shard_id = i % args.shards
    return (vcf_file, args.ref, args.out_dir, gene_regions, args.flank,
            args.qual, args.dp, args.gq, args.max_windows, args.seed,
            shard_id, args.shards)

def run_extract(arg_tuple):
    return extract_variant_windows(*arg_tuple)

def main():
    parser = argparse.ArgumentParser(
        description="Extract variant windows from SFARI genes (gVCF interval-aware)."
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
    parser.add_argument("--workers", type=int, default=max(1, cpu_count()-1),
                       help="Number of CPU workers")
    parser.add_argument("--shards", type=int, default=4,
                       help="Number of output shards")

    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print(f"[INFO] Loading gene regions from {args.genes}")
    gene_regions = load_gene_regions(args.genes)
    total_genes = sum(len(regions) for regions in gene_regions.values())
    print(f"[INFO] Loaded {total_genes} gene regions across {len(gene_regions)} chromosomes")

    vcf_files = sorted(
        glob.glob(os.path.join(args.vcf_dir, "*.vcf.gz"), recursive=True) +
        glob.glob(os.path.join(args.vcf_dir, "*.gvcf.gz"), recursive=True)
    ) #checks recursively into the sub directories as well

    if not vcf_files:
        print(f"[ERROR] No VCF/gVCF files found in {args.vcf_dir}")
        return

    print(f"[INFO] Found {len(vcf_files)} VCF/gVCF files to process.")
    print(f"[INFO] Sharding into {args.shards} directories.")

    task_list = [worker_args(i, vcf_file, args, gene_regions)
                 for i, vcf_file in enumerate(vcf_files)]
    results = []

    with Pool(processes=args.workers) as pool:
        for res in tqdm(pool.imap_unordered(run_extract, task_list), total=len(task_list)):
            results.append(res)

    ok = [r for r in results if r[1] == "ok"]
    skipped = [r for r in results if r[1] != "ok"]

    print(f"\n[INFO] Successfully created FASTA for {len(ok)}/{len(vcf_files)} samples.")

    if ok:
        total_variants = sum(r[2] for r in ok)
        all_genes = set()
        for r in ok:
            all_genes.update(r[3])
        print(f"[INFO] Total variants extracted: {total_variants}")
        print(f"[INFO] Unique genes hit: {len(all_genes)}")
        print(f"[INFO] Average variants per sample: {total_variants/len(ok):.1f}")

    if skipped:
        print("\n[INFO] Skipped samples summary:")
        for sname, status, n, genes in skipped[:10]:
            print(f"  - {sname}: {status}")
        if len(skipped) > 10:
            print(f"  ... and {len(skipped)-10} more")

if __name__ == "__main__":
    main()
