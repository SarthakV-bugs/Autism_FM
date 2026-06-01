# model_hier_adv.py
#
# Extends HierarchicalTransformer with a Gradient Reversal Layer (GRL) +
# adversarial head that predicts PC1 (ancestry proxy).
#
# During training:
#   encoder   minimises  L_cls  AND  is penalised for encoding PC1
#   adv_head  minimises  L_adv  (MSE on PC1 prediction)
#   GRL       reverses the gradient from L_adv before it reaches the encoder
#             so the encoder actively tries to become uninformative about PC1
#
# Reference: Ganin et al. "Domain-Adversarial Training of Neural Networks" (2016)
#
# Usage — same as model_hier.py, just import HierarchicalTransformerAdv instead.

import torch
import torch.nn as nn
from torch.autograd import Function

from model_hier import HierarchicalTransformer


# ─────────────────────────── Gradient Reversal ───────────────────────────────

class _GRL(Function):
    """
    Forward pass: identity  (x → x)
    Backward pass: negate and scale the gradient  (g → -lambda * g)

    This is the standard GRL from the DANN paper.
    lambda is set externally via GradientReversalLayer.set_lambda().
    """
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.clone()

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lam * grad, None


class GradientReversalLayer(nn.Module):
    def __init__(self, lam: float = 1.0):
        super().__init__()
        self.lam = lam          # updated each step by the training loop

    def set_lambda(self, lam: float):
        self.lam = lam

    def forward(self, x):
        return _GRL.apply(x, self.lam)


# ─────────────────────────── Adversarial Model ───────────────────────────────

class HierarchicalTransformerAdv(HierarchicalTransformer):
    """
    Adds two components on top of HierarchicalTransformer:

      self.grl      — GradientReversalLayer (lambda annealed during training)
      self.adv_head — small MLP that predicts PC1 score (float)

    forward_adv(x, mask, gene_ids) returns a dict with all the original keys
    PLUS:
      "adv_pred"  : [B]   predicted PC1 value  (used for L_adv)
    """

    def __init__(self, cfg, n_genes: int, adv_hidden: int = 256):
        super().__init__(cfg, n_genes)
        D = cfg["embed_dim"]

        self.grl = GradientReversalLayer(lam=0.0)

        self.adv_head = nn.Sequential(
            nn.Linear(D, adv_hidden),
            nn.GELU(),
            nn.Dropout(cfg.get("dropout", 0.1)),
            nn.Linear(adv_hidden, adv_hidden // 2),
            nn.GELU(),
            nn.Linear(adv_hidden // 2, 1),   # predict scalar PC1
        )

        # Initialise adversarial head with small weights so it starts weak
        for m in self.adv_head.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.01)
                nn.init.zeros_(m.bias)

    def set_adv_lambda(self, lam: float):
        """Call this each training step to update the GRL lambda."""
        self.grl.set_lambda(lam)

    #def forward_adv(self, x, mask, gene_ids):
    #   """
    #    Returns:
    #        logits    : [B, 2]
    #        soft_pred : [B]
    #        repr      : [B, D]
    #        adv_pred  : [B]   PC1 prediction (via GRL — gradient reversed)
    #    """
    #    out = super().forward(x, mask, gene_ids)
    #    h   = out["repr"]

        # Gradient is reversed through GRL before reaching the encoder
    #    h_rev    = self.grl(h)
    #    adv_pred = self.adv_head(h_rev).squeeze(-1)   # [B]

    #   out["adv_pred"] = adv_pred
    #    return out
    
    def forward(self, x, mask, gene_ids):
    	out   = super().forward(x, mask, gene_ids)   # parent → logits/repr
    	h_rev = self.grl(out["repr"])                # gradient reversal
    	out["adv_pred"] = self.adv_head(h_rev).squeeze(-1)
    	return out
