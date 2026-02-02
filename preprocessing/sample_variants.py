"""
Sample variant sites from each SPIDs based on the set criteria such as Biallelic SNPs, PASS filter, Quality => 30,
Genotype(GT) exists and randomly from all the Chromosomes(avoids positional bias).
"""
import os
import random
import pysam
from nltk.sem.chat80 import continent

#Configs
GVCF_ROOT = "/home/group_shyam01/data/SPARK/pub/iWES_V2/variants/deepvariant/gvcf"
SPID_FILE = "/home/ibab/PycharmProjects/Autism_FM/pilot_v1/pilot_SPIDS.txt"
SPID_FILE = "/mnt/data/shyam/sarthak/SPARK_DAFT/pilot_v1/pilot_SPIDS.txt"
OUT_DIR = "variants"

VARIANTS_PER_SPID = 500
RANDOM_SEED = 42

AUTOSOMES = {f"chr{i}" for i in range(1,23)} #excluding the sex chromosomes initially

#script
random.seed(RANDOM_SEED)
os.makedirs(OUT_DIR, exist_ok=True)

with open(SPID_FILE) as f:
    spid_paths = [line.strip() for line in f if line.strip()]

for rel_path in spid_paths:
    spid = os.path.basename(rel_path).replace(".gvcf.gz", "")
    gvcf_path = os.path.join(GVCF_ROOT, rel_path)

    print(f"[INFO] Processing {spid}")

    # gvcf_path = "/home/ibab/PycharmProjects/Autism_FM/SP0305640.gvcf.gz" ##test check
    vcf = pysam.VariantFile(gvcf_path)

    eligible_variants = [] #variant tuple of 4
    for rec in vcf.fetch():
        #pass through multiple filters

        #chromsome filter
        if rec.chrom not in AUTOSOMES:
            continue

        # alt must exist
        if rec.alts is None:
            continue

        #skip reference blocks where all alts are <*> only
        if all(alt == "<*>" for alt in rec.alts):
            continue

        #filter out <*> from the alts and return them as a list
        real_alts = [alt for alt in rec.alts if alt != "<*>"]

        #only one real alternate allele(biallelic cond.)
        if len(real_alts) != 1:  #one alternate allele only
            continue

        #SNP filter - biallelic snp only
        if len(rec.ref) != 1: #one reference only
            continue
        if len(real_alts[0]) != 1: #len of the nucleotide of the alt allele == 1
            continue

        #PASS filter -> actual variants'
        if "PASS" not in list(rec.filter):
            continue

        # QUAL filter
        if rec.qual is None or rec.qual < 30:
            continue

        #Genotype filter
        sample = list(rec.samples.keys())[0]
        gt = rec.samples[sample].get("GT")
        if gt is None:
            continue
        # if all(a == 0 for a in gt if a is not None):
        #     continue
        if gt == (0,0): #skip homozygous references
            continue

        eligible_variants.append((rec.chrom, rec.pos, rec.ref, rec.alts[0], gt))

    #Debug checks
    print(f"[DEBUG] {spid}: Collected {len(eligible_variants)} eligible variants")
    if len(eligible_variants) == 0:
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

    print(f"[DONE] {spid}: wrote {len(sampled)} variants to {out_path}")

print("[SUCCESS] Variant sampling complete")






