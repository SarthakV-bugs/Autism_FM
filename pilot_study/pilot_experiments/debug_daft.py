"""Quick diagnostic - what's the tokenizer actually doing?"""
from transformers import AutoTokenizer, AutoModelForMaskedLM
import os

MODEL_NAME = "InstaDeepAI/nucleotide-transformer-500m-human-ref"
FASTA = "/home/ibab/PycharmProjects/Autism_FM/fasta"

# Load tokenizer and model
print("Loading tokenizer and model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
model = AutoModelForMaskedLM.from_pretrained(MODEL_NAME, trust_remote_code=True)

print(f"\nTokenizer info:")
print(f"  Type: {type(tokenizer)}")
print(f"  Vocab size: {len(tokenizer)}")
print(f"  Model vocab size: {model.config.vocab_size}")

# Get a real sequence from your data
fasta_files = [f for f in os.listdir(FASTA) if f.endswith(('.fa', '.fasta'))]
with open(os.path.join(FASTA, fasta_files[0])) as f:
    seq = ""
    for line in f:
        if not line.startswith(">"):
            seq += line.strip()

seq = seq[:2048].upper()  # First 2048 bp
print(f"\n{'='*70}")
print(f"Test sequence: {len(seq)} bp")
print(f"First 60 bp: {seq[:60]}")

# Test 1: Direct tokenization (what you're doing)
print(f"\n{'='*70}")
print("TEST 1: Direct tokenization")
print(f"{'='*70}")
tokens1 = tokenizer(seq, truncation=True, max_length=1024)
print(f"Input: {seq[:60]}")
print(f"Number of tokens: {len(tokens1['input_ids'])}")
print(f"Token IDs (first 20): {tokens1['input_ids'][:20]}")
print(f"Min token ID: {min(tokens1['input_ids'])}")
print(f"Max token ID: {max(tokens1['input_ids'])}")
print(f"Decoded back: {tokenizer.decode(tokens1['input_ids'][:20])}")

if max(tokens1['input_ids']) >= len(tokenizer):
    print(f"❌ ERROR: Token {max(tokens1['input_ids'])} >= vocab size {len(tokenizer)}")
else:
    print(f"✓ Token IDs are valid")

# Test 2: With manual 6-mer spacing
print(f"\n{'='*70}")
print("TEST 2: Manual 6-mer spacing")
print(f"{'='*70}")
seq_6mer = ' '.join([seq[i:i+6] for i in range(0, len(seq), 6)])
tokens2 = tokenizer(seq_6mer, truncation=True, max_length=1024)
print(f"Input: {seq_6mer[:60]}")
print(f"Number of tokens: {len(tokens2['input_ids'])}")
print(f"Token IDs (first 20): {tokens2['input_ids'][:20]}")
print(f"Min token ID: {min(tokens2['input_ids'])}")
print(f"Max token ID: {max(tokens2['input_ids'])}")
print(f"Decoded back: {tokenizer.decode(tokens2['input_ids'][:20])}")

if max(tokens2['input_ids']) >= len(tokenizer):
    print(f"❌ ERROR: Token {max(tokens2['input_ids'])} >= vocab size {len(tokenizer)}")
else:
    print(f"✓ Token IDs are valid")

# Show the difference
print(f"\n{'='*70}")
print("COMPARISON")
print(f"{'='*70}")
print(f"Method 1 (direct): {len(tokens1['input_ids'])} tokens, max ID = {max(tokens1['input_ids'])}")
print(f"Method 2 (6-mer):  {len(tokens2['input_ids'])} tokens, max ID = {max(tokens2['input_ids'])}")
print(f"Vocab size: {len(tokenizer)}")