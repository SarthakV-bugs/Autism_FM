"""Extracts variable flank windows from the original sequence of 1024 flank size and stores them in sharded dir"""

import os

INPUT_DIR = "fasta_flank1024"

FLANKS = [128,256,512]

OUTPUT_BASE = {
    128:"fasta_flank128",
    256:"fasta_flank256",
    512:"fasta_flank512"
}

def write_seq(out, header, seq):

    out.write(header+"\n")

    for i in range(0,len(seq),60):
        out.write(seq[i:i+60]+"\n")


for shard in os.listdir(INPUT_DIR):

    shard_path = os.path.join(INPUT_DIR,shard)

    if not os.path.isdir(shard_path):
        continue

    print("Processing",shard)

    out_handles = {}

    for flank in FLANKS:

        out_shard = os.path.join(OUTPUT_BASE[flank],shard)

        os.makedirs(out_shard,exist_ok=True)

    for fasta_file in os.listdir(shard_path):

        if not fasta_file.endswith(".fa"):
            continue

        input_path = os.path.join(shard_path,fasta_file)

        out_files = {
            f: open(os.path.join(OUTPUT_BASE[f],shard,fasta_file),"w")
            for f in FLANKS
        }

        with open(input_path) as f:

            header=None
            seq_chunks=[]

            for line in f:

                line=line.strip()

                if line.startswith(">"):

                    if header:

                        seq="".join(seq_chunks)

                        center=len(seq)//2

                        for flank in FLANKS:

                            start=center-flank
                            end=center+flank+1

                            new_seq=seq[start:end]

                            write_seq(out_files[flank],header,new_seq)

                    header=line
                    seq_chunks=[]

                else:

                    seq_chunks.append(line)

            if header:

                seq="".join(seq_chunks)
                center=len(seq)//2

                for flank in FLANKS:

                    start=center-flank
                    end=center+flank+1

                    new_seq=seq[start:end]

                    write_seq(out_files[flank],header,new_seq)

        for f in out_files.values():
            f.close()
