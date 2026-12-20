"""
Tiny open-weights decoder-only transformer.
Optimized for embedded inference: cached mask, optional KV-cache generation.
Weights randomly initialized.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

class MultiHeadAttention(nn.Module):
    def __init__(self, dim, n_heads, dropout=0.0):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x, mask=None, kv_cache=None):
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        if kv_cache is not None:
            k_cache, v_cache = kv_cache
            k = torch.cat([k_cache, k], dim=2)
            v = torch.cat([v_cache, v], dim=2)
            new_cache = (k, v)
        else:
            new_cache = None

        attn = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        if mask is not None:
            attn = attn.masked_fill(mask == 0, float('-inf'))
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, T, C)
        return self.proj(out), new_cache

class Block(nn.Module):
    def __init__(self, dim, n_heads, mlp_ratio=4, dropout=0.0):
        super().__init__()
        self.attn_norm = RMSNorm(dim)
        self.attn = MultiHeadAttention(dim, n_heads, dropout)
        self.mlp_norm = RMSNorm(dim)
        mlp_hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, dim),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        )

    def forward(self, x, mask=None, kv_cache=None):
        attn_out, new_cache = self.attn(self.attn_norm(x), mask, kv_cache)
        x = x + attn_out
        x = x + self.mlp(self.mlp_norm(x))
        return x, new_cache

class TinyLLM(nn.Module):
    def __init__(self, vocab_size=256, dim=64, n_layers=2, n_heads=4, max_seq=128, dropout=0.0):
        super().__init__()
        self.vocab_size = vocab_size
        self.dim = dim
        self.max_seq = max_seq
        self.n_layers = n_layers
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Embedding(max_seq, dim)
        self.blocks = nn.ModuleList([Block(dim, n_heads, dropout=dropout) for _ in range(n_layers)])
        self.norm = RMSNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight
        self.apply(self._init_weights)
        self.register_buffer("causal_mask", torch.tril(torch.ones(max_seq, max_seq)).view(1, 1, max_seq, max_seq), persistent=False)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, kv_caches=None):
        B, T = idx.shape
        assert T <= self.max_seq, f"Sequence {T} > max_seq {self.max_seq}"
        tok = self.tok_emb(idx)
        pos = self.pos_emb(torch.arange(T, device=idx.device))
        x = tok + pos
        mask = self.causal_mask[:, :, :T, :T]
        new_caches = []
        for i, block in enumerate(self.blocks):
            cache = kv_caches[i] if kv_caches is not None else None
            x, new_cache = block(x, mask, cache)
            new_caches.append(new_cache)
        x = self.norm(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss, new_caches

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=32, temperature=0.8, top_k=None, stop_tokens=None):
        stop_tokens = set(stop_tokens or [])
        kv_caches = None
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_seq:]
            logits, _, kv_caches = self(idx_cond, kv_caches=kv_caches)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('inf')
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
            if next_id.item() in stop_tokens:
                break
        return idx

def create_model_for_hardware(ram_mb=512, has_gpu=False, cores=1):
    if ram_mb < 800:
        return TinyLLM(dim=32, n_layers=2, n_heads=2, max_seq=64)
    elif ram_mb < 2048:
        return TinyLLM(dim=64, n_layers=3, n_heads=4, max_seq=128)
    elif has_gpu and ram_mb >= 4000:
        return TinyLLM(dim=256, n_layers=6, n_heads=8, max_seq=256)
    else:
        return TinyLLM(dim=128, n_layers=4, n_heads=4, max_seq=192)
