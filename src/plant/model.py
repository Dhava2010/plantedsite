"""Tiny pre-LN transformer encoder exposing per-layer activations.

Layers are exposed post-block (the output of block i, which is the input to
block i+1) — this is where planting sites live.
"""
import torch
import torch.nn as nn


class TinyTransformer(nn.Module):
    def __init__(self, vocab=32, d_model=64, n_layers=3, n_heads=4, d_ff=128,
                 max_len=64, aux_outputs=1, flag_classes=2, flag_streams=1):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.tok = nn.Embedding(vocab, d_model)
        # Flag input: `flag_streams` embeddings summed into the residual.
        #   streams=1: one flag_classes-way embedding (Tasks A/B).
        #   streams=2: TWO binary embeddings of the packed pair (fA*2+fB),
        #   unpacked and summed — each stream's bit is then LINEARLY present in
        #   the residual by construction. (Task C v1 used one 4-way embedding:
        #   the fA bit was only nonlinearly separable, so its content at the
        #   plant site depended on FFN decode circuitry that lm kept reshaping —
        #   the site could not survive any mixed training. Architecture must
        #   match the task's structure: two streams, two embeddings.)
        self.flag_streams = flag_streams
        if flag_streams == 1:
            self.flag_emb = nn.ModuleList([nn.Embedding(flag_classes, d_model)])
        else:
            self.flag_emb = nn.ModuleList(
                [nn.Embedding(2, d_model) for _ in range(flag_streams)])
        self.pos = nn.Embedding(max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model, n_heads, d_ff, dropout=0.0, batch_first=True, norm_first=True
        )
        self.blocks = nn.ModuleList([layer.__class__(d_model, n_heads, d_ff, 0.0, batch_first=True, norm_first=True)
                                     for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab)
        # Auxiliary flag-LM head (BERT-MLM style): predict flag_{t-k} at the final
        # layer (K outputs, task-defined). This makes flag-carrying part of the
        # BASE TASK — LM gradients then reward (not suppress) the plant's retrieval
        # substrate. XOR remains the oracle: zero linear correlation keeps sub-site
        # probes at chance by math.
        self.aux_head = nn.Linear(d_model, aux_outputs)

    def flag_hidden(self, flags):
        """Flag input embedding: single-stream lookup, or sum of per-stream
        binary embeddings for packed two-stream inputs (see __init__)."""
        if self.flag_streams == 1:
            return self.flag_emb[0](flags)
        return self.flag_emb[0](flags // 2) + self.flag_emb[1](flags % 2)

    def forward(self, tokens, flags, return_layers=False, return_aux=False):
        B, T = tokens.shape
        h = (self.tok(tokens) + self.flag_hidden(flags)
             + self.pos(torch.arange(T, device=tokens.device).unsqueeze(0)))
        causal = torch.triu(torch.ones(T, T, device=tokens.device, dtype=torch.bool), diagonal=1)
        layers = []
        for blk in self.blocks:
            h = blk(h, src_mask=causal)  # causal: position t sees only <= t (no LM target leak)
            if return_layers:
                layers.append(h)
        normed = self.final_norm(h)
        logits = self.lm_head(normed)
        if return_aux:
            aux = self.aux_head(normed)  # [B, T, K] — never squeezed; K is task-defined
            if return_layers:
                return logits, aux, layers
            return logits, aux
        if return_layers:
            return logits, layers
        return logits


def lm_loss(logits, tokens):
    """Next-token cross entropy (teacher forcing), ignoring position 0."""
    return nn.functional.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)), tokens[:, 1:].reshape(-1)
    )
