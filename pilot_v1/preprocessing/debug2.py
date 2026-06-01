"""
Sample variant sites from each SPIDs based on the set criteria such as Biallelic SNPs, PASS filter, Quality => 30,
Genotype(GT) exists and randomly from all the Chromosomes(avoids positional bias).
"""
import os
import random
import pysam

#Configs
GVCF_ROOT = "/home/group_shyam01/data/SPARK/pub/iWES_V2/variants/deepvariant/gvcf"
SPID_FILE = "/mnt/data/shyam/sarthak/SPARK_DAFT/pilot_v1/pilot_SPIDS.txt"
OUT_DIR = "variants"

VARIANTS_PER_SPID = 500
RANDOM_SEED = 42

AUTOSOMES = {f"chr{i}" for i in range(1,23)}

#script
random.seed(RANDOM_SEED)
os.makedirs(OUT_DIR, exist_ok=True)

with open(SPID_FILE) as f:
    spid_paths = [line.strip() for line in f if line.strip()]

for rel_path in spid_paths:
    spid = os.path.basename(rel_path).replace(".gvcf.gz", "")
    gvcf_path = os.path.join(GVCF_ROOT, rel_path)

    print(f"[INFO] Processing {spid}")

    vcf = pysam.VariantFile(gvcf_path)

    # Debug counters
    total_records = 0
    passed_chrom = 0
    passed_alts_exist = 0
    passed_not_ref_block = 0
    passed_snp = 0
    passed_filter = 0
    passed_qual = 0
    passed_gt = 0
    
    eligible_variants = []
    
    # Flag to print first few variants for debugging
    debug_count = 0
    
    for rec in vcf.fetch():
        total_records += 1
        
        # chromosome filter
        if rec.chrom not in AUTOSOMES:
            continue
        passed_chrom += 1
        
        # alt must exist
        if rec.alts is None:
            continue
        passed_alts_exist += 1
        
        # Skip gVCF reference blocks
        if rec.alts[0] == "<*>":
            continue
        passed_not_ref_block += 1
        
        # DEBUG: Print first 5 records that passed ref block filter
        if debug_count < 5:
            print(f"\n[DEBUG] Variant {debug_count + 1}:")
            print(f"  Position: {rec.chrom}:{rec.pos}")
            print(f"  REF: '{rec.ref}' (len={len(rec.ref)})")
            print(f"  ALT tuple: {rec.alts}")
            print(f"  ALT[0]: '{rec.alts[0]}' (len={len(rec.alts[0])})")
            print(f"  Number of alts: {len(rec.alts)}")
            debug_count += 1
        
        # SNP filter - check REF length
        if len(rec.ref) != 1:
            continue
            
        # Check number of alternate alleles (should be exactly 1 for biallelic)
        if len(rec.alts) != 1:
            continue
            
        # Check length of the alternate allele string
        if len(rec.alts[0]) != 1:
            continue
            
        passed_snp += 1
        
        # PASS filter
        filter_list = list(rec.filter) if rec.filter else []
        if "PASS" not in filter_list:
            if passed_filter < 3:
                print(f"[DEBUG] Filter failed at {rec.chrom}:{rec.pos}, FILTER={filter_list}")
            continue
        passed_filter += 1
        
        # QUAL filter
        if rec.qual is None or rec.qual < 30:
            continue
        passed_qual += 1
        
        # Genotype filter
        sample = list(rec.samples.keys())[0]
        gt = rec.samples[sample].get("GT")
        if gt is None:
            continue
        if gt == (0, 0):
            continue
        passed_gt += 1
        
        eligible_variants.append((rec.chrom, rec.pos, rec.ref, rec.alts[0], gt))
    
    # Print debug stats
    print(f"\n[DEBUG] {spid} stats:")
    print(f"  Total records: {total_records}")
    print(f"  Passed chrom filter: {passed_chrom}")
    print(f"  Passed alts exist: {passed_alts_exist}")
    print(f"  Passed not ref block: {passed_not_ref_block}")
    print(f"  Passed SNP filter: {passed_snp}")
    print(f"  Passed FILTER=PASS: {passed_filter}")
    print(f"  Passed QUAL>=30: {passed_qual}")
    print(f"  Passed GT filter: {passed_gt}")
    print(f"  Final eligible variants: {len(eligible_variants)}\n")
    
    if len(eligible_variants) == 0:
        print(f"[WARN] {spid} has 0 eligible variants, skipping...\n")
        continue
        
    if len(eligible_variants) < VARIANTS_PER_SPID:
        print(f"[WARN] {spid} has only {len(eligible_variants)} eligible variants")

    sampled = random.sample(eligible_variants,
                            min(VARIANTS_PER_SPID, len(eligible_variants))
                            )

    out_path = os.path.join(OUT_DIR, f"{spid}.variants.tsv")
    with open(out_path, "w") as out:
        for chrom, pos, ref, alt, gt in sampled:
            gt_str = "/".join(str(a) for a in gt if a is not None)
            out.write(f"{chrom}\t{pos}\t{ref}\t{alt}\t{gt_str}\n")

    print(f"[DONE] {spid}: wrote {len(sampled)} variants to {out_path}\n")

print("[SUCCESS] Variant sampling complete")
