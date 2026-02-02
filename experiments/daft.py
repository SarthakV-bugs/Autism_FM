"""
Domain adaptive fine-tuning(DAFT) on the generated sequences from the AUTISM gVCFs using NT-500M-Human-Ref
DAFT aligns the model’s internal representations to your data distribution.
"""
import os
import torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModel, DataCollator, DataCollatorForLanguageModeling, TrainingArguments, \
    Trainer, AutoModelForMaskedLM

#Main objectives of the experiment
#1. Continue training on pretrained model like NT
#2. Use self supervised learning objective (MLM)

#output ->  DAFT-adapted checkpoint


#CONFIG
MODEL_NAME = "InstaDeepAI/nucleotide-transformer-500m-human-ref"
FASTA = "/home/ibab/PycharmProjects/Autism_FM/fasta"
OUTPUT_DIR = "daft_nt_checkpoint"

MAX_LENGTH = 2048
MLM_PROB = 0.15  #15% tokens are masked

# tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
# base_model = AutoModel.from_pretrained(MODEL_NAME)

#Parse fasta to training dataset, treat each sequence in the folder as o training example
def parse_fasta(dir_path):
    sequences = []
    for fname in os.listdir(dir_path):
        if not fname.endswith(".fa"):
            continue
        with open(os.path.join(dir_path, fname)) as f:
            seq=""
            for line in f:
                if line.startswith(">"): #header check
                    if seq: #if seq is not empty, it means we have just finished reading the previous sequence
                        sequences.append(seq)
                        seq="" #reset the seq for next entry
                else:
                    seq += line.strip()

            if seq: #saves the last sequence, when there's no more ">" i.e. end of the file
                sequences.append(seq)
    return sequences

print(f"[INFO]loading fasta sequences...")
sequences = parse_fasta(FASTA)
#store these sequences
print(f"[INFO]loaded {len(sequences)} sequences.")

dataset = Dataset.from_dict({"sequences": sequences})
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForMaskedLM.from_pretrained(MODEL_NAME)

#tokenize function
def tokenize(batch):
    return tokenizer(batch["sequences"],truncation=True,padding=True)

dataset = dataset.map(tokenize,batched=True, remove_columns=["sequences"])
#subsetting the dataset to validate for 2 samples
# dataset = dataset.select(range(2))

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=True,
    mlm_probability=MLM_PROB,
)

training_args = TrainingArguments(
    output_dir=OUTPUT_DIR,
    overwrite_output_dir=True,
    num_train_epochs=3,
    per_device_train_batch_size=1,
    learning_rate=1e-5,
    weight_decay=0.01,
    logging_steps=100,
    save_steps=1000,
    save_total_limit=2,
    fp16=True,
    report_to="none",
)

trainer = Trainer(
    model= model,
    args=training_args,
    train_dataset=dataset,
    data_collator=data_collator
)

print("[INFO]Starting DAFT training...")
trainer.train()
print("[SUCCESS] DAFT complete")


