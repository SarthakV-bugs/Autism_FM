import torch
from model import VariantTransformer

# 1. Setup a dummy config
cfg = {
    'embed_dim': 128,
    'max_len': 50,
    'num_heads': 4,
    'dim_feedforward': 256,
    'dropout': 0.1,
    'num_layers': 2
}

# 2. Initialize model (cpu is fine)
device = torch.device('cpu')
model = VariantTransformer(cfg).to(device)
print(model.get_parameter)
print(model.cls_token.shape)

# 3. Create dummy batch [Batch Size, Seq Len, Embed Dim]
B, L, D = 2, 50, 128
dummy_input = torch.randn(B, L, D)

# 4. Create dummy mask (Pretend first 30 tokens are real, rest are padding)
mask = torch.zeros(B, L, dtype=torch.bool)
mask[:, :30] = True 

# 5. Run forward pass
print("Starting forward pass...")
logits = model(dummy_input, mask)

print(f"Input shape: {dummy_input.shape}")
print(f"Logits shape: {logits.shape}")
print(f"Logits: \n{logits}")
