import torch
import torch.nn as nn


class VariantTransformer(nn.Module):
    def __init__(self, cfg):
        """
        Args:
            cfg: dict from config.py
        """
        super().__init__()
        D       = cfg['embed_dim']
        max_len = cfg['max_len']

        # Learnable CLS token 
        self.cls_token = nn.Parameter(torch.zeros(1, 1, D))
        nn.init.trunc_normal_(self.cls_token, std=0.02) #initialized the cls token with a truncated normal dist. 

        # Learnable positional embeddings (max_len + 1 for CLS)  #changed on apr 20 to run without pos encoding 
        # self.pos_embedding = nn.Parameter(torch.zeros(1, max_len + 1, D))
        # nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        # Input projection: stabilises training from frozen NT embeddings 
        self.input_proj = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D),
        )

        # Transformer encoder (Pre-LN for stable training)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=D,
            nhead=cfg['num_heads'],
            dim_feedforward=cfg['dim_feedforward'],
            dropout=cfg['dropout'],
            activation='gelu',
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=cfg['num_layers'],
            enable_nested_tensor=False,
        )

        # Classification head
        self.classifier = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D // 2),
            nn.GELU(),
            nn.Dropout(cfg['dropout']),
            nn.Linear(D // 2, 2),
        )

    def forward(self, x, mask):
        """
        Args:
            x:    [B, max_len, embed_dim]   padded variant embeddings
            mask: [B, max_len]              True = real token, False = padding

        Returns:
            logits: [B, 2]
        """
        B = x.shape[0]

        # Project input
        x = self.input_proj(x)

        # Prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)                               # [B, max_len+1, D]

        #apr 20, experimenting by removing the pos embedding and treating variants as position invariant
        # Add positional encoding
        #x = x + self.pos_embedding[:, :x.size(1)]

        # Extend mask for CLS (always attend to CLS token)
        cls_mask  = torch.ones(B, 1, dtype=torch.bool, device=mask.device)
        full_mask = torch.cat([cls_mask, mask], dim=1)                # [B, max_len+1]

        # PyTorch convention: True in key_padding_mask = IGNORE that position
        key_padding_mask = ~full_mask

        # Transformer
        out = self.transformer(x, src_key_padding_mask=key_padding_mask)

        # CLS token output → classifier
        cls_out = out[:, 0]                                           # [B, D]
        logits  = self.classifier(cls_out)                            # [B, 2]
        return logits
    


