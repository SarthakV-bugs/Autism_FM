"""
prepare_sfari_genes.py
Create BED file for category 1 genes.
"""
import argparse
import pandas as pd

# def extract_category_1_genes(genes): #one time usage
#     """
#     extract category 1 genes from the SFARI gene table
#     """
#     category_1_genes = genes.loc[genes['gene-score'] == 1, ['gene-symbol', 'chromosome']]
#
#     #tsv format
#     # category_1_genes.to_csv('category_1_genes.tsv', sep='\t', index=False)
#     file_path = '../category_1_genes.tsv'
#
#     with open(file_path, 'w', newline='') as tsv_file:
#         tsv_writer = csv.writer(tsv_file, delimiter='\t', lineterminator='\n')
#
#         # Write the header (column names)
#         tsv_writer.writerow(category_1_genes.columns)
#
#         # Write the data (convert DataFrame values to a list/array)
#         tsv_writer.writerows(category_1_genes.values)

def sfari_tsv_to_bed(input_tsv, output_bed):
    """
    convert sfari gene tsv to bed format
    :param input_tsv: sfari gene tsv file (biomart)
    :return:output_bed: chrom start end gene name
    """

    df = pd.read_csv(input_tsv, sep='\t')

    #Rename the columns to match the format
    df = df.rename(columns={'Gene name':'gene-symbol',
                            'Chromosome/scaffold name': 'chromosome',
                            'Gene start (bp)': 'start',
                            'Gene end (bp)': 'end'
                            })

    #chr prefix format needs to be maintained
    if not df['chromosome'].iloc[0].startswith('chr'):
        df['chromosome'] = 'chr' + df['chromosome'].astype(str)

    #BED dataframe
    bed_df = df[['chromosome', 'start', 'end', 'gene-symbol']].copy()
    bed_df.columns = ['chrom','start', 'end', 'name']

    #sort by chromosome and position
    bed_df = bed_df.sort_values(by=['chrom', 'start'], ascending=[True, True])

    bed_df.to_csv(output_bed, sep='\t', index=False, header=False)

    print(f"[INFO] Converted {len(bed_df)} genes to BED format")
    print(f"[INFO] Saved to: {output_bed}")

def main():

    parser = argparse.ArgumentParser(description='Create BED file for category 1 genes')

    parser.add_argument("input_tsv", help="path to the input file")
    parser.add_argument("output_bed", help="path to the output file")

    args = parser.parse_args()

    print(f"SFARI TSV to BED file")
    sfari_tsv_to_bed(args.input_tsv, args.output_bed)
    print(f"Done")

if __name__ == '__main__':
    main()