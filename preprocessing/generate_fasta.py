"""
Generate fasta files for each "spid" consisting of variant centered sequences from the sampled variant sites
"""
import os
import pysam

#Configs
#define the flank sequence len and the total len of the sequence for the models like NT and HyenaDNA -> provide reasoning for the sizes used below
TOTAL_SEQ_LEN = 2048
FLANK_SEQ_LEN = TOTAL_SEQ_LEN // 2

VARIANT_DIR = "/home/ibab/PycharmProjects/Autism_FM/variants"
OUT_DIR = "../fasta"

REF_GENOME = "/home/ibab/Desktop/Sem4/human_hg38/1_reference/hg38.fa"

os.makedirs(OUT_DIR, exist_ok=True)

ref = pysam.FastaFile(REF_GENOME)

def write_fasta(fh, header, seq):
    fh.write(f">{header}\n")
    for i in range(0, len(seq), 60): #each fasta line is fixed to 60 bases
        fh.write(seq[i:i+60] + "\n") #move to the next line

for fname in os.listdir(VARIANT_DIR):
    if not fname.endswith(".variants.tsv"):
        continue

    spid = fname.replace(".variants.tsv", "")
    in_path = os.path.join(VARIANT_DIR, fname)
    out_path = os.path.join(OUT_DIR, f"{spid}.fa")

    print(f"[INFO] Generating FASTA for {spid}")

    with open(in_path) as fin, open(out_path, "w") as fout:
        for line in fin:
            chrom, pos, ref_allele, alt_allele, gt = line.strip().split("\t")

            pos = int(pos)  # 1-based, vcf indexing

            # Compute window coordinates
            start = max(0, pos - 1 - FLANK_SEQ_LEN) #python based 0-indexing
            end = start + TOTAL_SEQ_LEN

            chrom_len = ref.get_reference_length(chrom)
            if end > chrom_len:
                continue  # skip edge cases

            # Fetch reference sequence
            seq = ref.fetch(chrom, start, end)
            seq = list(seq)

            # Insert ALT allele
            rel_pos = (pos - 1) - start
            seq[rel_pos] = alt_allele

            seq = "".join(seq)
            seq = seq.upper() #NT -> pretrained on uppercase "ACGT"

            header = f"{spid}|{chrom}:{pos}|GT={gt}|ALT={alt_allele}"
            write_fasta(fout, header, seq)

    print(f"[DONE] {spid}")

print("[SUCCESS] FASTA generation complete")



