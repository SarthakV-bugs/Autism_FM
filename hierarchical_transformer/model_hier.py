# model_hier.py

import torch
import torch.nn as nn


class HierarchicalTransformer(nn.Module):
    """
    Flat sequence transformer with gene-aware tokens and multi-task heads.

    forward(x, mask, gene_ids) -> {
        'logits': [B, 2],
        'soft_pred': [B]
        'repr': [B, D],
    }
    """

    def __init__(self, cfg, n_genes: int):
        super().__init__()
        D = cfg["embed_dim"]
        max_len = cfg["max_len"]

        self.pool_type = cfg.get("pool_type", "cls") #for cls, masked mean and attn pooling 

        self.input_proj = nn.Sequential(
            nn.LayerNorm(D),
            nn.Linear(D, D),
        )

        self.gene_embed = nn.Embedding(num_embeddings=n_genes + 1, embedding_dim=D, padding_idx=0)

        self.cls_token = nn.Parameter(torch.zeros(1, 1, D))
        nn.init.trunc_normal_(self.cls_token, std=0.02)

        self.pos_embedding = nn.Parameter(torch.zeros(1, max_len + 1, D))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=D,
            nhead=cfg["num_heads"],
            dim_feedforward=cfg["dim_feedforward"],
            dropout=cfg["dropout"],
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            enc_layer,
            num_layers=cfg["num_layers"],
            enable_nested_tensor=False,
        )

        # attention pooling layer to pool the contextualized token representations into a single vector representation for classification, which is then normalized using LayerNorm before being passed to the classifier and soft head. This design allows the model to learn a weighted combination of the token representations, potentially giving more importance to certain tokens based on the attention mechanism, and the LayerNorm helps stabilize training by normalizing the pooled representation.
        if self.pool_type == "attn":
            self.attn_pool = nn.Sequential(
                nn.Linear(D, D // 2),
                nn.GELU(),
                nn.Dropout(cfg["dropout"]),
                nn.Linear(D // 2, 1), 
            )

        self.repr_norm = nn.LayerNorm(D)

        self.classifier = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.GELU(),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(D // 2, 2),
        )
        self.soft_head = nn.Sequential(
            nn.Linear(D, D // 2),
            nn.GELU(),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(D // 2, 1),
        )

    def forward(self, x, mask, gene_ids):
        """
        x: [B, L, D] float32
        mask: [B, L] bool   (True = real)
        gene_ids: [B, L] int64, -1 for padding
        """
        B, L, D = x.shape

        # input projection
        x = self.input_proj(x)

        # gene embedding
        gene_ids_clamped = gene_ids.clone()
        gene_ids_clamped[gene_ids_clamped < 0] = 0
        g_emb = self.gene_embed(gene_ids_clamped)
        x = x + g_emb

        # prepend CLS
        cls = self.cls_token.expand(B, 1, -1)
        x = torch.cat([cls, x], dim=1)  # [B, 1+L, D]

        # mask for CLS + tokens
        cls_mask = torch.ones(B, 1, dtype=torch.bool, device=mask.device)
        full_mask = torch.cat([cls_mask, mask], dim=1)
        key_padding_mask = ~full_mask

        x = x + self.pos_embedding[:, : x.size(1)]

        out = self.encoder(x, src_key_padding_mask=key_padding_mask) #contextualized token representations

        
        tok  = out[:, 1:, :]  # [B, L, D]

        # #masked mean as simple mean will average in the padding tokens which are not real data, so we use the mask to only average over the real tokens. CLS token is excluded from the mean as it is meant to be a summary token and may not be directly used for classification in this design.
        if self.pool_type == "masked_mean":
            m = mask.unsqueeze(-1).float()  # [B, L, 1]
            # #weighted average across the token dimension, where the weights are determined by the mask (real tokens contribute to the average, while padding tokens do not). The sum of the masked token representations is divided by the sum of the mask values to get the mean representation for each sample.
            pooled = (tok * m).sum(dim=1) / (m.sum(dim=1).clamp(min=1.0))  # [B, D]
            h = self.repr_norm(pooled)

        # # extract CLS token and classify
        elif self.pool_type == "cls":
            cls_out = out[:, 0] #cls token extracted as representation of the whole sequence
            h = self.repr_norm(cls_out)

        # #attention pooling
        elif self.pool_type == "attn":
            tok = out[:, 1:, :]  # [B, L, D]
            attn_weights = self.attn_pool(tok).squeeze(-1)  # [B, L]
            attn_weights = attn_weights.masked_fill(~mask, -1e9)  # mask out padding tokens
            attn = torch.softmax(attn_weights, dim=1)  # [B , L]

            h = torch.sum(tok * attn.unsqueeze(-1), dim=1)  # [B, D]
            h = self.repr_norm(h)

        else:
            raise ValueError(f"Unknown pool_type: {self.pool_type}")

        logits = self.classifier(h)
        soft_pred = self.soft_head(h).squeeze(-1)

        if self.pool_type == "attn":
            return {"logits": logits, "soft_pred": soft_pred, "repr": h, "attn_weights": attn} #for attention pooling

        return {"logits": logits, "soft_pred": soft_pred, "repr": h} #for masked mean and cls
