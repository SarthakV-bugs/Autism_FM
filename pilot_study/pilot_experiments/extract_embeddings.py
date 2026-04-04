"""
Generate embeddings from the adapted models checkpoints using the 25k variant centered sequences
"""
import os
import numpy as np
import torch
from datasets import Dataset
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

#from other files
from pilot_study.experiments.daft2 import parse_fasta_generator

#Configs
BATCH_SIZE = 16
#huggging face default path workaround
MODEL_NAME_RELATIVE = "./daft_nt_checkpoint/final_model" # Set your current relative path
MODEL_NAME = os.path.abspath(MODEL_NAME_RELATIVE)# Convert it to an absolute, normalized path
FASTA = "path/to/fasta/file"

#load the model weights and tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True, trust_remote_code=True)
model = AutoModel.from_pretrained(MODEL_NAME, local_files_only=True, trust_remote_code=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nUsing device: {device}")
model = model.to(device)
model.eval()

def embed_sequences(dataset, batch_size=BATCH_SIZE):

    sequences = dataset["sequence"]
    sample_ids = dataset["sample_id"]
    variant_ids = dataset["variant_id"]

    all_embeddings = []
    all_sample_ids = []
    all_variant_ids = []

    print(f"\nProcessing {len(sequences)} sequences in batches of {batch_size}...")
    for i in tqdm(range(0, len(sequences), batch_size)):
        batch = sequences[i:i+batch_size]


        #tokenize the sequences
        inputs = tokenizer(batch, padding=True, truncation=True, return_tensors="pt")

        inputs = {k: v.to(device) for k, v in inputs.items()}  # move inputs to GPU

        with torch.no_grad():
            output = model(**inputs)
            # hidden_states = output.hidden_state #for intermediate layers

            layer_repr = output.last_hidden_state #for last layer

            # masked mean pooling
            mask = inputs["attention_mask"].unsqueeze(-1)
            seq_emb = (layer_repr * mask).sum(dim=1) / mask.sum(dim=1)

        all_embeddings.append(seq_emb.cpu().numpy())
        all_sample_ids.extend(sample_ids[i:i + batch_size])
        all_variant_ids.extend(variant_ids[i:i + batch_size])
            #pooling the token level embeddings to generate a sequence level embedding
            #seq_emb = layer_repr.mean(dim=1) #dim=1 is the number of tokens
            #cls token
            # seq_emb = layer_repr[:, 0, :] #1st token of each sequence

    return (
            np.vstack(all_embeddings),
            np.array(all_sample_ids),
            np.array(all_variant_ids)
        )
def main():
    print("[INFO] Loading model checkpoints...")

    # load the dataset
    print("[INFO] Loading fasta sequences...")
    dataset = Dataset.from_generator(
        lambda:  parse_fasta_generator(FASTA)
    ) #["sequence", "sample_id", "variant_id"]

    sequences = dataset["sequence"]
    sample_ids = dataset["sample_id"]
    variant_ids = dataset["variant_id"]
    print(f"Loaded {len(sequences)} sequences")

    #extract the embeddings
    print("[INFO]Extracting embeddings...")
    embeddings, sample_ids, variant_ids = embed_sequences(dataset)

    #save embeddings
    np.save("variant_embeddings.npy", embeddings)
    np.save("sample_ids.npy", sample_ids)
    np.save("variant_ids.npy", variant_ids)

    print("[SUCCESS] Saved:")
    print("  variant_embeddings.npy", embeddings.shape)
    print("  sample_ids.npy", sample_ids.shape)
    print("  variant_ids.npy", variant_ids.shape)
if __name__ == '__main__':
    main()