"""
Domain Adaptive Fine-Tuning (DAFT) for NT-500M-Human-Ref on AUTISM gVCF sequences
Improved code with generator-based loading
"""
import os
import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForMaskedLM,
    DataCollatorForLanguageModeling,
    TrainingArguments,
    Trainer
)

# CONFIG
MODEL_NAME = "InstaDeepAI/nucleotide-transformer-500m-human-ref"
FASTA = "../fasta"
OUTPUT_DIR = "daft_nt_checkpoint"

MAX_LENGTH = 2048
MLM_PROB = 0.15
BATCH_SIZE = 16
GRAD_ACCUM_STEPS = 2
NUM_EPOCHS = 3


def parse_fasta_generator(dir_path):
    """Generator to yield sequences one at a time (memory efficient)
    yields:
    {
        "sequence":Str,
        "sample_id:int,
        "variant_id:int,
    }
    """
    fasta_files = sorted(os.listdir(dir_path))

    for sample_id, fname in enumerate(fasta_files):
        if not fname.endswith((".fa", ".fasta")):
            continue

        fpath = os.path.join(dir_path, fname)
        with open(fpath) as f:
            seq = []
            variant_id = 0

            for line in f:
                line = line.strip()
                if line.startswith(">"):
                    if seq:
                        yield  {
                            "sequence": "".join(seq).upper(),
                            "sample_id": sample_id,
                            "variant_id": variant_id
                        }
                        variant_id += 1
                        seq = []
                elif line:
                    seq.append(line)
            #last variant in file
            if seq:
                yield {
                            "sequence": "".join(seq).upper(),
                            "sample_id": sample_id,
                            "variant_id": variant_id
                }

def tokenize(batch):
    """Tokenize sequences"""
    return tokenizer(
        batch["sequences"],
        truncation=True,
        max_length=MAX_LENGTH, #max_length refers to the number of tokens not the len of sequence
        padding=False,
        return_special_tokens_mask=True
    )


if __name__ == "__main__":
    # Load tokenizer and model
    print("[INFO] Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    model = AutoModelForMaskedLM.from_pretrained(MODEL_NAME, trust_remote_code=True)

    # Resize model embeddings and lm_head to match tokenizer vocab
    print(f"[INFO] Tokenizer vocab: {len(tokenizer)}, Model vocab: {model.config.vocab_size}")
    if len(tokenizer) != model.config.vocab_size:
        print(f"[FIX] Resizing model embeddings and lm_head to {len(tokenizer)}")
        model.resize_token_embeddings(len(tokenizer)) #from original model 4105 size to tokenizer's 4107 size

        # resize the lm_head bias if it exists
        if hasattr(model, 'lm_head') and hasattr(model.lm_head, 'bias'):
            print(f"[FIX] Resizing lm_head bias from {model.lm_head.bias.shape} to {len(tokenizer)}")
            old_bias = model.lm_head.bias.data #size=4105
            new_bias = torch.zeros(len(tokenizer), dtype=old_bias.dtype, device=old_bias.device)
            new_bias[:len(old_bias)] = old_bias #last two entries are 0, rest are same as the old bias
            model.lm_head.bias = torch.nn.Parameter(new_bias)

        print(f"[INFO] Model vocab size after resize: {model.config.vocab_size}")

    # Create dataset from generator, modify later for chunking huge fasta sequences
    print("[INFO] Loading FASTA sequences...")
    dataset = Dataset.from_generator(
        lambda: ({"sequences": seq} for seq in parse_fasta_generator(FASTA))
    )
    # dataset = dataset.select(range(2))

    print(f"[INFO] Loaded {len(dataset)} sequences")

    dataset = dataset.train_test_split(test_size=0.1, seed=42)
    print(f"[INFO] Train: {len(dataset['train'])}, Eval: {len(dataset['test'])}")

    # Tokenize
    print("[INFO] Tokenizing...")
    tokenized_dataset = dataset.map(
        tokenize,
        batched=True,
        remove_columns=["sequences"],
        num_proc=4
    )

    #Data collator for MLM, performs dynamic masking
    #Expect 80% of masked tokens replaced with [MASK], 10% replaced with random tokens, and 10% left unchanged
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=MLM_PROB
    )

    # Training arguments
    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        overwrite_output_dir=True,
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRAD_ACCUM_STEPS,
        learning_rate=5e-5,
        weight_decay=0.01,
        warmup_steps=500,
        lr_scheduler_type="cosine",
        logging_steps=50,
        eval_strategy="steps",
        eval_steps=250,
        save_steps=500,
        save_total_limit=3,
        load_best_model_at_end=True,
        metric_for_best_model="loss",
        bf16=True,
        dataloader_num_workers=4,
        dataloader_pin_memory=True,
        report_to="tensorboard",
        seed=42,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["test"],
        data_collator=data_collator
    )

    # Train
    print("[INFO] Starting DAFT training...")
    trainer.train()

    # Save final model
    trainer.save_model(os.path.join(OUTPUT_DIR, "final_model"))
    tokenizer.save_pretrained(os.path.join(OUTPUT_DIR, "final_model"))

    print("[SUCCESS] DAFT training complete!")