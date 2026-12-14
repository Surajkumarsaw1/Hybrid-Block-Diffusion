"""
Optimized Hybrid Block Diffusion language model.

Keeps the autoregressive + diffusion objective while borrowing NanoChat ideas:
RMSNorm, rotary embeddings, tied output projection, shared value embeddings,
ReLU-squared MLP, PyTorch SDPA, BF16 compute, and BOS-aligned data loading.
"""

import argparse
import hashlib
import math
import os
import sys
import time
import random
import shutil
import json
import numpy as np
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    d_model: int = 384
    n_heads: int = 6
    n_kv_heads: int = 3
    n_layers: int = 6
    d_ff: int = 1536
    seq_len: int = 256
    vocab_size: int = 16384
    dropout: float = 0.0
    block_size: int = 8            # diffusion block length; match the speculative k you plan to use
    diff_steps: int = 30
    temperature: float = 0.7
    top_p: float = 0.9
    batch_size: int = 2
    grad_accum_steps: int = 8
    epochs: int = 1
    num_steps: int = 1000
    lr: float = 5e-4
    weight_decay: float = 0.01
    warmup_steps: int = 100
    warmdown_ratio: float = 0.65
    final_lr_frac: float = 0.05
    resume: bool = False
    log_every: int = 100
    save_every: int = 500
    max_samples: int = 10000
    compile_model: bool = False
    device: str = ""
    nanochat_dir: str = ""
    save_dir: str = "./hbd_25m_checkpoints"
    window_pattern: str = "SSSL"
    smoke_test: bool = False
    eval_tokens: int = 10000
    fp8: bool = False
    total_batch_size: int = -1
    core_every: int = -1
    core_max_per_task: int = -1
    dataset_cache_dir: str = ""
    eval_every: int = 200          # validation every N optimizer steps (-1 = off)
    val_tokens: int = 100000       # size of the fixed validation set
    sample_every: int = 400        # print a sample every N optimizer steps (-1 = off)
    sample_prompt: str = "Once upon a time, there was a little girl named Lily."
    sample_tokens: int = 80
    # --- loss design (see Nemotron-Labs-Diffusion, arXiv 2607.05722) ---
    loss_mix: str = "paper"        # "paper": ar + alpha*diff | "kappa": kappa*diff + (1-kappa)*ar
    alpha: float = 0.3             # diffusion weight in "paper" mode
    ar_warmup_frac: float = 0.35   # leading fraction of steps trained AR-only (diffusion pass skipped)
    diff_avg: str = "global"       # "global": divide by all region tokens | "per-sample": by masked count
    t_sampling: str = "stratified" # "stratified" (one t per stratum of the batch) | "uniform"
    mask_pad: bool = True          # exclude BOS padding from the AR and diffusion losses
    diff_mode: str = "block"       # "block": paper-style dual-stream block-wise | "span": legacy single span
    diff_ramp_steps: int = 100     # linearly ramp the diffusion weight 0 -> alpha over N optimizer steps
    val_draft_k: int = 8           # draft width for the acceptance validation
    val_draft_rows: int = 128      # validation rows used for the acceptance metric


def rms_norm(x):
    return F.rms_norm(x, (x.size(-1),))


class NanoLinear(nn.Linear):
    """Keep FP32 master weights and cast only for each matmul."""

    def forward(self, x):
        weight = self.weight
        if weight.dtype != x.dtype:
            weight = weight.to(dtype=x.dtype)
        return F.linear(x, weight, self.bias)


def auto_hardware(cfg):
    if cfg.device:
        device = cfg.device
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"

    if device == "cuda":
        cfg.seq_len = max(cfg.seq_len, 256)
        cfg.batch_size = max(cfg.batch_size, 2)
        cfg.compile_model = cfg.compile_model or torch.cuda.get_device_capability()[0] >= 8
    else:
        cfg.batch_size = 1
        cfg.seq_len = min(cfg.seq_len, 128)
        cfg.grad_accum_steps = max(cfg.grad_accum_steps, 4)
    cfg.d_model = ((cfg.d_model + 127) // 128) * 128
    cfg.d_ff = ((cfg.d_ff + 127) // 128) * 128
    cfg.n_heads = max(1, cfg.d_model // 64)
    while cfg.d_model % cfg.n_heads != 0:
        cfg.n_heads -= 1
    cfg.n_kv_heads = cfg.n_heads
    if cfg.n_heads >= 4:
        cfg.n_kv_heads = cfg.n_heads // 2
    if cfg.total_batch_size > 0:
        micro_tokens = cfg.batch_size * cfg.seq_len
        cfg.grad_accum_steps = max(
            1,
            math.ceil(cfg.total_batch_size / max(1, micro_tokens)),
        )
    return cfg, torch.device(device)


def rotary_embeddings(seq_len, head_dim, device, base=10000.0):
    positions = torch.arange(seq_len, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (
        base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    )
    freqs = torch.outer(positions, inv_freq)
    cos = torch.cos(freqs)
    sin = torch.sin(freqs)
    cos = torch.repeat_interleave(cos, 2, dim=-1)
    sin = torch.repeat_interleave(sin, 2, dim=-1)
    return cos, sin


def apply_rotary(x, cos, sin):
    # x is (batch, heads, seq, head_dim); cos/sin are (seq, head_dim).
    # FIX: rotate by token position (dim 2), not by head index (dim 1).
    t = x.size(2)
    cos = cos[:t].view(1, 1, t, -1).to(x.dtype)
    sin = sin[:t].view(1, 1, t, -1).to(x.dtype)
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    y1 = x1 * cos[..., ::2] - x2 * sin[..., 1::2]
    y2 = x1 * sin[..., ::2] + x2 * cos[..., 1::2]
    return torch.stack((y1, y2), dim=-1).flatten(-2)


def apply_sliding_window_mask(attn_mask, query_len, key_len, past_len, window_size, device,
                              pos_ids=None):
    if window_size < 0:
        return attn_mask

    if pos_ids is not None:
        # Dual-stream layout: both streams share positions 0..L-1.
        row = pos_ids[:, None]
        col = pos_ids[None, :]
    else:
        if past_len:
            row = past_len + torch.arange(query_len, device=device)[:, None]
        else:
            row = torch.arange(query_len, device=device)[:, None]
        col = torch.arange(key_len, device=device)[None, :]
    # Symmetric window so the same rule works for the causal (AR) mask and the
    # bidirectional diffusion block; the base mask still enforces causality.
    window_mask = (row - col).abs() <= window_size
    window_mask = window_mask.unsqueeze(0).unsqueeze(0)
    if attn_mask is None:
        return window_mask
    if attn_mask.dim() == 2:
        base = attn_mask.unsqueeze(0).unsqueeze(0)
    elif attn_mask.dim() == 3:
        base = attn_mask.unsqueeze(1)
    else:
        base = attn_mask
    combined = torch.where(window_mask, base, torch.full_like(base, float("-inf")))
    return combined


def try_flash_attention(q, k, v, window_size, attn_mask):
    """Use NanoChat's FA3 interface when available; callers otherwise use SDPA."""
    # FlashAttention here is hard-wired causal, so it may only replace a plain causal
    # mask. Any other 2D mask (the bidirectional draft mask, the dual-stream block mask)
    # must go through SDPA with the explicit mask.
    if attn_mask is not None and not getattr(attn_mask, "is_plain_causal", False):
        return None
    if not torch.cuda.is_available():
        return None
    try:
        from nanochat.flash_attention import USE_FA3, flash_attn
        if not USE_FA3:
            return None
        q_native = q.transpose(1, 2)
        k_native = k.transpose(1, 2)
        v_native = v.transpose(1, 2)
        left = -1 if window_size < 0 else window_size
        y = flash_attn.flash_attn_func(
            q_native,
            k_native,
            v_native,
            causal=True,
            window_size=(left, 0),
        )
        return y.transpose(1, 2).contiguous()
    except Exception:
        return None


class OptimizedAttention(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = d_model // n_heads
        self.wq = NanoLinear(d_model, n_heads * self.head_dim, bias=False)
        self.wk = NanoLinear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = NanoLinear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wo = NanoLinear(n_heads * self.head_dim, d_model, bias=False)
        self.ve_gate_channels = 12
        self.ve_gate = NanoLinear(self.ve_gate_channels, n_kv_heads, bias=False)

        if n_kv_heads != n_heads:
            assert n_heads % n_kv_heads == 0

    def forward(self, x, attn_mask, past_kv=None, window_size=-1,
                value_embeddings=None, pos_ids=None):
        b, t, _ = x.shape
        q = self.wq(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if value_embeddings is not None:
            ve = value_embeddings.view(
                b, t, self.n_kv_heads, self.head_dim
            ).transpose(1, 2)
            gate = 3 * torch.sigmoid(
                self.ve_gate(x[..., :self.ve_gate_channels])
            ).transpose(1, 2).unsqueeze(-1)
            v = v + gate * ve

        if past_kv is not None:
            k = torch.cat((past_kv[0], k), dim=2)
            v = torch.cat((past_kv[1], v), dim=2)

        if past_kv is not None:
            past_len = past_kv[0].size(2)
        else:
            past_len = 0
        cos, sin = rotary_embeddings(past_len + t, self.head_dim, x.device)
        if pos_ids is not None:
            assert past_kv is None, "pos_ids is only used for full (uncached) forward passes"
            cos = cos[pos_ids]
            sin = sin[pos_ids]
        else:
            cos = cos[past_len:past_len + t]
            sin = sin[past_len:past_len + t]
        q = apply_rotary(q, cos, sin)
        k_rope = k
        if past_kv is not None:
            old_len = past_kv[0].size(2)
            cos_old, sin_old = rotary_embeddings(old_len, self.head_dim, x.device)
            k_rope = k.clone()
            k_rope[:, :, :old_len] = apply_rotary(k_rope[:, :, :old_len], cos_old, sin_old)
            cos_new, sin_new = cos, sin
            k_rope[:, :, old_len:] = apply_rotary(k_rope[:, :, old_len:], cos_new, sin_new)
        else:
            k_rope = apply_rotary(k, cos, sin)

        q = rms_norm(q)
        k_rope = rms_norm(k_rope)

        # FIX: apply the QK sharpening before both attention paths so flash
        # and SDPA compute the same thing.
        q = q * 1.2
        k_rope = k_rope * 1.2

        if past_kv is None:
            flash_out = try_flash_attention(
                q.to(v.dtype), k_rope.to(v.dtype), v, window_size, attn_mask
            )
            if flash_out is not None:
                flash_out = flash_out.reshape(b, t, -1)
                return self.wo(flash_out), (k, v)

        # FIX: keep the cached (k, v) un-repeated; use separate names for
        # the expanded copies used only by SDPA.
        k_att, v_att = k_rope, v
        if self.n_kv_heads != self.n_heads:
            repeat = self.n_heads // self.n_kv_heads
            k_att = k_att.repeat_interleave(repeat, dim=1)
            v_att = v_att.repeat_interleave(repeat, dim=1)

        if attn_mask is not None and attn_mask.dim() in (2, 3) and window_size >= 0:
            # FIX: window now applies to the 3D diffusion mask too.
            attn_mask = apply_sliding_window_mask(
                attn_mask, t, k_att.size(2), past_len, window_size, x.device, pos_ids
            )
        elif attn_mask is not None and attn_mask.dim() == 2:
            attn_mask = attn_mask.unsqueeze(0).unsqueeze(0)
        elif attn_mask is not None and attn_mask.dim() == 3:
            attn_mask = attn_mask.unsqueeze(1)

        out = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(b, t, -1)
        return self.wo(out), (k, v)


class OptimizedBlock(nn.Module):
    def __init__(self, d_model, n_heads, n_kv_heads, d_ff, window_size):
        super().__init__()
        self.attn = OptimizedAttention(
            d_model, n_heads, n_kv_heads
        )
        self.fc1 = NanoLinear(d_model, d_ff, bias=False)
        self.fc2 = NanoLinear(d_ff, d_model, bias=False)
        self.window_size = window_size

    def forward(self, x, attn_mask, past_kv=None, value_embeddings=None, pos_ids=None):
        a, new_kv = self.attn(
            rms_norm(x), attn_mask, past_kv,
            window_size=self.window_size,
            value_embeddings=value_embeddings,
            pos_ids=pos_ids,
        )
        x = x + a
        ff = self.fc1(rms_norm(x))
        ff = F.relu(ff).square()
        x = x + self.fc2(ff)
        return x, new_kv


class OptimizedHybridCopulaLM(nn.Module):
    def __init__(self, cfg, vocab_size, mask_id):
        super().__init__()
        padded_voc = ((vocab_size + 65) // 64) * 64
        if padded_voc <= mask_id:
            padded_voc = mask_id + 64
            padded_voc = (padded_voc // 64) * 64
        short_window = max(32, cfg.seq_len // 4)
        window_chars = cfg.window_pattern
        self.n_layers = cfg.n_layers
        self.mask_id = mask_id
        self.embed = nn.Embedding(padded_voc, cfg.d_model)
        value_embed_dim = cfg.n_kv_heads * (cfg.d_model // cfg.n_heads)
        self.value_embed = nn.Embedding(padded_voc, value_embed_dim)
        self.smear_gate = NanoLinear(24, 1, bias=False)
        self.smear_lambda = nn.Parameter(torch.zeros(1))
        self.backout_lambda = nn.Parameter(0.2 * torch.ones(1))
        self.resid_lambdas = nn.Parameter(torch.ones(cfg.n_layers))
        self.x0_lambdas = nn.Parameter(torch.zeros(cfg.n_layers))
        self.blocks = nn.ModuleList([
            OptimizedBlock(
                cfg.d_model,
                cfg.n_heads,
                cfg.n_kv_heads,
                cfg.d_ff,
                -1 if i == cfg.n_layers - 1 or window_chars[i % len(window_chars)] == "L"
                else short_window,
            )
            for i in range(cfg.n_layers)
        ])
        self._vocab_size = vocab_size
        self.init_weights()

    @torch.no_grad()
    def init_weights(self):
        self.apply(self._init)
        # FIX: scalar parameters were never initialised after meta-device
        # to_empty(), so they held garbage memory.
        self.resid_lambdas.fill_(1.0)
        self.x0_lambdas.fill_(0.0)
        self.smear_lambda.fill_(0.0)
        self.backout_lambda.fill_(0.2)

    def _init(self, module):
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)

    def forward(self, x, attn_mask, past_kvs=None, prev_token=None, pos_ids=None, dual=None):
        """`dual=(L, block_size)` marks x as [noisy stream | clean stream], each L long:
        the token smear is applied per stream (the first token of a noisy block is
        smeared from the previous *clean* token, which is what drafting sees) and
        `pos_ids` should give both streams positions 0..L-1."""
        h = rms_norm(self.embed(x))
        value_embeddings = self.value_embed(x)
        if dual is not None:
            length, block_size = dual
            hn, hc = h[:, :length], h[:, length:]
            zero = torch.zeros_like(hn[:, :1])
            shift_c = torch.cat([zero, hc[:, :-1]], dim=1)
            shift_n = torch.cat([zero, hn[:, :-1]], dim=1)
            starts = (torch.arange(length, device=h.device) % block_size == 0)[None, :, None]
            shift_n = torch.where(starts, shift_c, shift_n)
            lam = self.smear_lambda.to(h.dtype)
            hn = hn + lam * torch.sigmoid(self.smear_gate(hn[..., :24])) * shift_n
            hc = hc + lam * torch.sigmoid(self.smear_gate(hc[..., :24])) * shift_c
            h = torch.cat([hn, hc], dim=1)
        elif prev_token is not None:
            # Cached decoding: `x` is a chunk that continues a cached prefix, so
            # every token (including the first) is smeared from its predecessor.
            prev_h = rms_norm(self.embed(prev_token))
            shifted = torch.cat([prev_h, h[:, :-1]], dim=1)
            gate = self.smear_lambda.to(h.dtype) * torch.sigmoid(
                self.smear_gate(h[..., :24])
            )
            h = h + gate * shifted
        elif h.size(1) > 1:
            gate = self.smear_lambda.to(h.dtype) * torch.sigmoid(
                self.smear_gate(h[:, 1:, :24])
            )
            h = torch.cat([
                h[:, :1],
                h[:, 1:] + gate * h[:, :-1],
            ], dim=1)
        initial_h = h
        new_kvs = []
        backout_source = None
        for i, block in enumerate(self.blocks):
            past_kv = past_kvs[i] if past_kvs is not None else None
            h = (
                h * self.resid_lambdas[i].to(h.dtype)
                + initial_h * self.x0_lambdas[i].to(h.dtype)
            )
            h, kv = block(
                h, attn_mask, past_kv, value_embeddings=value_embeddings, pos_ids=pos_ids
            )
            if i == self.n_layers // 2 - 1:
                backout_source = h
            new_kvs.append(kv)
        if backout_source is not None:
            h = h - self.backout_lambda.to(h.dtype) * backout_source
        logits = F.linear(rms_norm(h), self.embed.weight)
        return logits[:, :, :self._vocab_size], new_kvs


class NanoChatEvaluationAdapter(nn.Module):
    """Compatibility wrapper for NanoChat's forward-based CORE evaluator."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, idx, targets=None, kv_cache=None, loss_reduction="mean"):
        if hasattr(self.model, "module"):
            raw_model = self.model.module
        else:
            raw_model = getattr(self.model, "_orig_mod", self.model)
        logits, _ = raw_model(
            idx,
            make_causal_mask(idx.size(1), idx.device),
        )
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                reduction=loss_reduction,
            )
            return loss
        return logits


def make_causal_mask(seq_len, device):
    mask = torch.triu(torch.full((seq_len, seq_len), float("-inf"), device=device), diagonal=1)
    mask.is_plain_causal = True  # lets the FlashAttention path recognise it
    return mask


_BLOCK_MASK_CACHE = {}


def make_block_diffusion_mask(length, block_size, device):
    """Attention mask for the dual-stream layout [noisy (L) | clean (L)] (paper Fig. 3).

    noisy -> noisy : bidirectional inside its own block only
    noisy -> clean : every clean token of the *earlier* blocks (clean-prefix conditioning)
    clean -> clean : strictly causal, so the AR loss can share the forward pass
    clean -> noisy : never
    The mask is identical for every sample, so one 2D mask is built and cached.
    """
    key = (length, block_size, str(device))
    cached = _BLOCK_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    idx = torch.arange(length, device=device)
    blk = idx // block_size
    allow = torch.zeros(2 * length, 2 * length, dtype=torch.bool, device=device)
    allow[:length, :length] = blk[:, None] == blk[None, :]
    allow[:length, length:] = blk[:, None] > blk[None, :]
    allow[length:, length:] = idx[:, None] >= idx[None, :]
    mask = torch.zeros(2 * length, 2 * length, device=device).masked_fill(~allow, float("-inf"))
    _BLOCK_MASK_CACHE[key] = mask
    return mask


def make_tidar_mask(seq_len, prefix_len, device):
    mask = torch.full((seq_len, seq_len), float("-inf"), device=device)
    p = prefix_len
    # FIX: torch.tril(torch.zeros(...)) is all zeros (fully visible); the prefix
    # must be causal, so block the strict upper triangle explicitly.
    mask[:p, :p] = torch.triu(
        torch.full((p, p), float("-inf"), device=device), diagonal=1
    )
    mask[p:, :p] = 0
    mask[p:, p:] = 0  # bidirectional block, matching the training mask
    return mask


def alpha_cosine(t):
    return torch.cos((math.pi / 2) * t) ** 2


def corrupt(x0, t, mask_id, alpha_fn):
    alpha = alpha_fn(t)[:, None]
    keep = torch.bernoulli(alpha.expand_as(x0.float())).bool()
    return torch.where(keep, x0, torch.full_like(x0, mask_id))


def pad_token_mask(x, pad_id):
    """True at padding tokens. The loader pads rows with BOS, so a BOS that directly
    follows another BOS is padding (trivial to predict, no signal). The first BOS after
    a story is the real end-of-story target and a BOS at a story start is real context,
    so neither is marked."""
    is_pad_id = x == pad_id
    follows_pad = torch.zeros_like(is_pad_id)
    follows_pad[:, 1:] = is_pad_id[:, :-1]
    return is_pad_id & follows_pad


def ar_loss(logits, targets, pad_id=None, mask_pad=False):
    """Next-token cross-entropy. With mask_pad=True padding positions are excluded
    from the loss (and from `ar_acc`); the *_np metrics never include padding."""
    shifted_logits = logits[:, :-1]
    shifted_targets = targets[:, 1:]
    ce = F.cross_entropy(
        shifted_logits.reshape(-1, logits.size(-1)),
        shifted_targets.reshape(-1),
        reduction="none",
    )
    have_pad = pad_id is not None
    if have_pad:
        real = (~pad_token_mask(targets, pad_id)[:, 1:]).reshape(-1).float()
        n_real = real.sum().clamp(min=1.0)
    exclude = have_pad and mask_pad
    loss = (ce * real).sum() / n_real if exclude else ce.mean()
    with torch.no_grad():
        correct = (shifted_logits.argmax(-1) == shifted_targets).reshape(-1).float()
        acc = (correct * real).sum() / n_real if exclude else correct.mean()
        metrics = {"ar_acc": acc.item()}
        if have_pad:
            metrics["ar_np"] = ((ce.detach() * real).sum() / n_real).item()
            metrics["acc_np"] = ((correct * real).sum() / n_real).item()
            metrics["pad_frac"] = 1.0 - (real.sum() / real.numel()).item()
    return loss, metrics


def run_nanochat_core(model, tokenizer, device, nanochat_repo, max_per_task=-1):
    """Run NanoChat CORE evaluation when the NanoChat repository is available."""
    if not nanochat_repo:
        print("[CORE] NanoChat repository unavailable; skipping CORE")
        return None
    if nanochat_repo not in sys.path:
        sys.path.insert(0, nanochat_repo)
    try:
        from scripts.base_eval import evaluate_core
        adapter = NanoChatEvaluationAdapter(model)
        result = evaluate_core(adapter, tokenizer, device, max_per_task=max_per_task)
        print(
            f"[CORE] metric={result['core_metric']:.4f}"
        )
        return result
    except Exception as exc:
        print(f"[CORE] Evaluation unavailable: {exc}")
        return None


@torch.no_grad()
def evaluate_bpb_detailed(model, batch_source, device, eval_tokens, pad_id=None):
    """Held-out next-token loss. Note: "bits per token", not bits per byte, so it
    is only comparable between runs that use the same tokenizer. With `pad_id`,
    also reports the loss with padding positions excluded."""
    was_training = model.training
    model.eval()
    nats = nats_np = 0.0
    n_tok = n_np = 0
    for batch_or_state in batch_source:
        batch = batch_or_state[0] if isinstance(batch_or_state, tuple) else batch_or_state
        batch = batch.to(device)
        inputs = batch[:, :-1]
        targets = batch[:, 1:]
        eval_mask = make_causal_mask(inputs.size(1), device)
        logits, _ = model(inputs, eval_mask)
        # inputs/targets are already shifted by one; don't shift again.
        ce = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)).float(),
            targets.reshape(-1),
            reduction="none",
        )
        nats += ce.sum().item()
        n_tok += targets.numel()
        if pad_id is not None:
            real = ~((inputs == pad_id) & (targets == pad_id)).reshape(-1)
            nats_np += (ce * real.float()).sum().item()
            n_np += int(real.sum().item())
        if n_tok >= eval_tokens:
            break
    model.train(was_training)
    inf = float("inf")
    loss = nats / n_tok if n_tok else inf
    result = {
        "loss": loss,
        "bits_per_token": loss / math.log(2),
        "tokens": n_tok,
        "pad_frac": (1.0 - n_np / n_tok) if (pad_id is not None and n_tok) else 0.0,
    }
    if pad_id is not None:
        loss_np = nats_np / n_np if n_np else inf
        result["loss_nopad"] = loss_np
        result["bits_per_token_nopad"] = loss_np / math.log(2)
    return result


def evaluate_bpb(model, batch_source, causal_mask, device, eval_tokens):
    return evaluate_bpb_detailed(model, batch_source, device, eval_tokens)["bits_per_token"]


def diffusion_time_weight(t):
    """Exact MDLM weight |alpha'(t)| / (1 - alpha(t)) for alpha = cos^2(pi t / 2).

    alpha'(t) = -pi sin(pi t/2) cos(pi t/2) and 1 - alpha = sin^2(pi t/2), so the weight
    is pi * cot(pi t / 2). (The former float32 finite difference with eps=1e-5 was off
    by up to ~5%.) Times the masked fraction sin^2 it is (pi/2) sin(pi t) <= pi/2.
    """
    t = t.float().clamp(1e-4, 1.0 - 1e-4)
    return math.pi / torch.tan(0.5 * math.pi * t)


def masked_diffusion_loss(logits, x0, x_t, t, mask_id, region, avg="global"):
    """Time-weighted masked-token cross-entropy, vectorised over the batch.

    `t` is either one noise level per sample, shape [b], or one per token, shape [b, L]
    (block-wise training gives every block its own level).

    avg="global":     sum of weighted losses / number of tokens in the diffusion
                      region of the whole batch (paper Eq. 5). The per-token weight
                      times the masked fraction is bounded by pi/2, so a few
                      small-t samples cannot dominate the batch.
    avg="per-sample": each sample is divided by its own masked count, then the
                      samples are averaged (paper Eq. 4, the noisier choice).
    Returns (loss, (unweighted masked CE, masked fraction of the region, masked accuracy)).
    """
    b = x0.size(0)
    masked = (x_t == mask_id) & region
    region_tokens = region.float().sum().clamp(min=1.0)
    n_masked = masked.sum()
    if n_masked.item() == 0:
        return logits.sum() * 0.0, (0.0, 0.0, 0.0)
    masked_logits = logits[masked].float()
    ce = F.cross_entropy(masked_logits, x0[masked], reduction="none")
    sample_idx = torch.arange(b, device=x0.device)[:, None].expand_as(masked)[masked]
    weights = diffusion_time_weight(t)
    weighted = ce * (weights[sample_idx] if t.dim() == 1 else weights[masked])
    if avg == "global":
        loss = weighted.sum() / region_tokens
    else:
        total = torch.zeros(b, device=x0.device, dtype=weighted.dtype).index_add(0, sample_idx, weighted)
        count = torch.zeros(b, device=x0.device, dtype=weighted.dtype).index_add(
            0, sample_idx, torch.ones_like(weighted)
        )
        loss = (total / count.clamp(min=1.0)).sum() / b
    with torch.no_grad():
        acc = (masked_logits.argmax(-1) == x0[masked]).float().mean().item()
    return loss, (ce.detach().mean().item(), n_masked.item() / region_tokens.item(), acc)


# ---------------- block-wise (paper-style) noising ----------------
def sample_block_noise(batch, length, block_size, device, t_sampling="stratified", generator=None):
    """One noise level t in [0.05, 0.95] per block, shape [batch, n_blocks].
    "stratified" places one draw in each equal-probability stratum across ALL blocks of
    the batch (same marginal as uniform, much lower variance), then shuffles."""
    n_blocks = -(-length // block_size)
    n = batch * n_blocks
    if t_sampling == "stratified":
        u = (torch.arange(n, device=device) + torch.rand(n, device=device, generator=generator)) / n
        u = u[torch.randperm(n, device=device, generator=generator)]
    else:
        u = torch.rand(n, device=device, generator=generator)
    return (0.05 + 0.9 * u).view(batch, n_blocks)


def corrupt_blocks(x0, t_blocks, block_size, mask_id, generator=None):
    """Mask each token independently with probability 1 - alpha(t_block).
    Returns (x_t, per-token t)."""
    b, length = x0.shape
    t_tok = t_blocks.repeat_interleave(block_size, dim=1)[:, :length]
    p_mask = 1.0 - alpha_cosine(t_tok)
    masked = torch.rand(x0.shape, device=x0.device, generator=generator) < p_mask
    return torch.where(masked, torch.full_like(x0, mask_id), x0), t_tok


def block_noisy_inputs(x0, mask_id, block_size, pad_id=None, mask_pad=False,
                       t_sampling="stratified", generator=None):
    """Noisy copy of x0 for block-wise training. Position 0 (the story-start BOS) is
    never masked and never scored, and padding is left clean and never scored.
    Returns (x_t, per-token t, loss region)."""
    b, length = x0.shape
    t_blocks = sample_block_noise(b, length, block_size, x0.device, t_sampling, generator)
    x_t, t_tok = corrupt_blocks(x0, t_blocks, block_size, mask_id, generator)
    region = torch.ones_like(x0, dtype=torch.bool)
    region[:, 0] = False
    x_t[:, 0] = x0[:, 0]
    if pad_id is not None:
        pad = pad_token_mask(x0, pad_id)
        x_t = torch.where(pad, x0, x_t)
        if mask_pad:
            region = region & ~pad
    return x_t, t_tok, region


def block_dual_forward(model, x0, x_t, block_size):
    """One forward over [noisy | clean]. Returns (diffusion logits, AR logits)."""
    length = x0.size(1)
    device = x0.device
    pos = torch.arange(length, device=device)
    logits, _ = model(
        torch.cat((x_t, x0), dim=1),
        make_block_diffusion_mask(length, block_size, device),
        pos_ids=torch.cat((pos, pos)),
        dual=(length, block_size),
    )
    return logits[:, :length], logits[:, length:]


def joint_loss(model, x0, kappa, causal_mask, pad_id=None, mix="paper", alpha=0.3,
               diff_avg="global", t_sampling="stratified", diffusion=True, mask_pad=False,
               diff_mode="block", block_size=8, diff_scale=1.0):
    """AR loss + diffusion loss.

    mix="paper": loss = ar + alpha * diff   (alpha fixed, as in the paper)
    mix="kappa": loss = kappa * diff + (1 - kappa) * ar   (original schedule)
    diffusion=False skips the diffusion forward pass entirely (AR-only stage).
    diff_scale in [0, 1] multiplies the diffusion weight (used for the ramp).
    diff_mode="block" (default): paper-style. Every block of the row gets its own noise
        level; one forward over [noisy | clean] gives the diffusion loss on the noisy
        stream and the AR loss on the strictly causal clean stream.
    diff_mode="span": legacy. One random prefix, one noise level, the whole suffix noised.
    """
    b, length = x0.shape
    if diffusion and diff_mode == "block":
        x_t, t_tok, region = block_noisy_inputs(
            x0, model.mask_id, block_size, pad_id, mask_pad, t_sampling
        )
        diff_logits, ar_logits = block_dual_forward(model, x0, x_t, block_size)
        l_ar, metrics = ar_loss(ar_logits, x0, pad_id, mask_pad)
        l_diff, (diff_ce, mask_frac, diff_acc) = masked_diffusion_loss(
            diff_logits, x0, x_t, t_tok, model.mask_id, region, diff_avg
        )
        w_diff, w_ar = (kappa, 1.0 - kappa) if mix == "kappa" else (alpha, 1.0)
        w_diff = w_diff * diff_scale
        loss = w_ar * l_ar + w_diff * l_diff
        metrics.update({
            "loss_ar": l_ar.item(), "loss_diff": l_diff.item(), "loss": loss.item(),
            "diff_ce": diff_ce, "diff_acc": diff_acc, "mask_frac": mask_frac,
            "diff_on": 1.0, "w_ar": w_ar, "w_diff": w_diff,
        })
        return loss, metrics

    ar_logits, _ = model(x0, causal_mask)
    l_ar, metrics = ar_loss(ar_logits, x0, pad_id, mask_pad)
    if not diffusion:
        metrics.update({
            "loss_ar": l_ar.item(), "loss_diff": 0.0, "loss": l_ar.item(),
            "diff_ce": 0.0, "diff_acc": 0.0, "mask_frac": 0.0, "diff_on": 0.0,
            "w_ar": 1.0, "w_diff": 0.0,
        })
        return l_ar, metrics

    device = x0.device
    if t_sampling == "stratified":
        # One t per equal-probability stratum of [0.05, 0.95], shuffled. Same
        # marginal as uniform sampling but far less batch-to-batch variance.
        u = (torch.arange(b, device=device) + torch.rand(b, device=device)) / b
        u = u[torch.randperm(b, device=device)]
        t = 0.05 + 0.9 * u
    else:
        t = torch.empty(b, device=device).uniform_(0.05, 0.95)
    p_lens = torch.randint(length // 4, max(length // 4 + 1, 3 * length // 4), (b,))
    p_lens = p_lens.clamp(max=length - 1)
    p_lens_device = p_lens.to(device)

    x_t_full = corrupt(x0, t, model.mask_id, alpha_cosine)
    positions = torch.arange(length, device=device)[None, :]
    prefix = positions < p_lens_device[:, None]
    x_t = torch.where(prefix, x0, x_t_full)

    row = positions[:, :, None]
    col = positions[:, None, :]
    p = p_lens_device[:, None, None]
    tidar = torch.zeros(b, length, length, device=device)
    tidar.masked_fill_((row < p) & (col < p) & (col > row), float("-inf"))
    tidar.masked_fill_((row < p) & (col >= p), float("-inf"))

    diff_logits, _ = model(x_t, tidar)
    region = ~prefix
    if mask_pad and pad_id is not None:
        region = region & ~pad_token_mask(x0, pad_id)  # padding is neither noised-for-loss nor counted
    l_diff, (diff_ce, mask_frac, diff_acc) = masked_diffusion_loss(
        diff_logits, x0, x_t, t, model.mask_id, region, diff_avg
    )

    if mix == "kappa":
        w_diff, w_ar = kappa, 1.0 - kappa
    else:
        w_diff, w_ar = alpha, 1.0
    w_diff = w_diff * diff_scale
    loss = w_ar * l_ar + w_diff * l_diff
    metrics.update({
        "loss_ar": l_ar.item(),
        "loss_diff": l_diff.item(),
        "loss": loss.item(),
        # unweighted masked-token CE (the `diff` loss is a time-weighted version)
        "diff_ce": diff_ce,
        "diff_acc": diff_acc,
        "mask_frac": mask_frac,
        "diff_on": 1.0,
        "w_ar": w_ar,
        "w_diff": w_diff,
    })
    return loss, metrics


class TokenizedLoader:
    def __init__(self, nanochat_dir, nanochat_repo, tokenizer, seq_len, batch_size, device,
                 max_samples, resume_state=None, rank=0, world_size=1,
                 dataset_cache_dir="", split="train"):
        self.split = split
        self.nanochat_dir = nanochat_dir
        self.nanochat_repo = nanochat_repo
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.batch_size = batch_size
        self.device = device
        self.max_samples = max_samples
        self.resume_state = resume_state or {}
        self.rank = rank
        self.world_size = world_size
        self.pq_idx = int(self.resume_state.get("pq_idx", 0))
        self.rg_idx = int(self.resume_state.get("rg_idx", rank))
        self.epoch = int(self.resume_state.get("epoch", 1))
        self.batch_index = int(self.resume_state.get("batch_index", 0))
        self.document_index = int(self.resume_state.get("document_index", 0))
        self.dataset_cache_dir = dataset_cache_dir

    def __iter__(self):
        if not self.nanochat_dir:
            yield from self._tinystories_loader()
            return

        try:
            from nanochat.dataset import list_parquet_files
        except Exception:
            yield from self._tinystories_loader()
            return

        try:
            yield from self._parquet_loader(list_parquet_files)
        except Exception as exc:
            print(f"[DATA] NanoChat parquet loader unavailable: {exc}")
            yield from self._tinystories_loader()

    def state_dict(self):
        return {
            "pq_idx": self.pq_idx,
            "rg_idx": self.rg_idx,
            "epoch": self.epoch,
            "batch_index": self.batch_index,
            "document_index": self.document_index,
        }

    def _row_groups(self, paths):
        """Endless stream of row groups (lists of texts), sharded by rank."""
        import pyarrow.parquet as pq

        while True:
            pq_idx = self.pq_idx
            while pq_idx < len(paths):
                pf = pq.ParquetFile(paths[pq_idx])
                rg_idx = self.rg_idx if pq_idx == self.pq_idx else self.rank
                while rg_idx < pf.num_row_groups:
                    self.pq_idx = pq_idx
                    self.rg_idx = rg_idx + self.world_size
                    yield pf.read_row_group(rg_idx).column("text").to_pylist()
                    rg_idx += self.world_size
                pq_idx += 1
                self.pq_idx = pq_idx
                self.rg_idx = self.rank
            self.epoch += 1
            self.pq_idx = 0
            self.rg_idx = self.rank

    def _parquet_loader(self, list_parquet_files):
        paths = list_parquet_files()
        if self.split == "val":
            paths = paths[-1:]
        else:
            paths = paths[:-1] if len(paths) > 1 else paths
        if not paths:
            raise RuntimeError("NanoChat base_data ClimbMix shards are missing")

        bos = self.tokenizer.get_bos_token_id()
        capacity = self.seq_len + 1
        buffer_size = 1000
        doc_buffer = []
        row_buffer = torch.empty((self.batch_size, capacity), dtype=torch.long)
        groups = self._row_groups(paths)

        while True:
            for r in range(self.batch_size):
                pos = 0
                row = row_buffer[r]
                while pos < capacity:
                    # Keep a bounded pool of tokenized documents to pack from.
                    while len(doc_buffer) < buffer_size:
                        texts = next(groups)
                        doc_buffer.extend(
                            self.tokenizer.encode(texts, prepend=bos, num_threads=4)
                        )
                        self.document_index += len(texts)
                    remaining = capacity - pos
                    best, best_len = -1, 0
                    for i, doc in enumerate(doc_buffer):
                        n = len(doc)
                        if n <= remaining and n > best_len:
                            best, best_len = i, n
                    if best >= 0:
                        doc = doc_buffer.pop(best)
                    else:
                        shortest = min(range(len(doc_buffer)),
                                       key=lambda i: len(doc_buffer[i]))
                        doc = doc_buffer.pop(shortest)[:remaining]
                    row[pos:pos + len(doc)] = torch.tensor(doc, dtype=torch.long)
                    pos += len(doc)
            self.batch_index += 1
            yield row_buffer.to(self.device, copy=True), self.state_dict()

    def _tinystories_loader(self):
        cache_dir = self.dataset_cache_dir or "./hbd_25m_checkpoints"
        token_cache_path, token_cache = get_or_create_tinystories_token_cache(
            cache_dir, self.max_samples, self.tokenizer
        )
        print(f"[DATA] Using token cache: {token_cache_path}", flush=True)
        token_ids = token_cache["token_ids"]
        offsets = token_cache["offsets"]

        capacity = self.seq_len + 1
        bos = self.tokenizer.get_bos_token_id()
        pad_id = bos if bos is not None else 0
        row = torch.full((capacity,), pad_id, dtype=torch.long)
        row_pos = 0
        batch_rows = []

        def finish_row():
            nonlocal row, row_pos, batch_rows
            batch_rows.append(row)
            row = torch.full((capacity,), pad_id, dtype=torch.long)
            row_pos = 0
            if len(batch_rows) == self.batch_size:
                self.batch_index += 1
                batch = torch.stack(batch_rows).to(self.device)
                batch_rows = []
                return batch, self.state_dict()
            return None

        n_docs = offsets.numel() - 1
        n_val = max(1, n_docs // 100) if n_docs > 1 else 0
        if self.split == "val":
            doc_range = range(n_docs - n_val, n_docs)
        else:
            doc_range = range(0, n_docs - n_val)
        # Real (unpadded) tokens in this split, used to report data passes.
        self.num_train_tokens = (
            int(offsets[doc_range.stop].item() - offsets[doc_range.start].item())
            if len(doc_range) else 0
        )
        # This rank's documents, in order. `document_index` counts how many of them have
        # been packed, so a resumed run continues where it stopped and a finished pass
        # rolls over into a new epoch (a partly packed row at the resume point is dropped).
        rank_range = range(
            doc_range.start + ((self.rank - doc_range.start) % self.world_size),
            doc_range.stop,
            self.world_size,
        )
        if self.document_index >= len(rank_range):
            self.document_index = 0
            self.epoch += 1
        for i in rank_range[self.document_index:]:
            start = int(offsets[i].item())
            end = int(offsets[i + 1].item())
            ids = token_ids[start:end].tolist()
            while ids:
                remaining = capacity - row_pos
                if len(ids) > remaining and row_pos:
                    row[row_pos:] = pad_id
                    result = finish_row()
                    if result is not None:
                        yield result
                    continue

                take = min(len(ids), remaining)
                row[row_pos:row_pos + take] = torch.tensor(ids[:take], dtype=torch.long)
                row_pos += take
                ids = ids[take:]
                if row_pos == capacity:
                    result = finish_row()
                    if result is not None:
                        yield result

            self.document_index += 1
            if (i + 1) % 10000 == 0:
                print(
                    f"[DATA] packed {i + 1:,} cached tokenized stories",
                    flush=True,
                )

        if row_pos:
            result = finish_row()
            if result is not None:
                yield result
        if batch_rows:
            while len(batch_rows) < self.batch_size:
                batch_rows.append(torch.full((capacity,), pad_id, dtype=torch.long))
            self.batch_index += 1
            yield torch.stack(batch_rows).to(self.device), self.state_dict()


class HFTokenizerAdapter:
    """Give a HuggingFace `tokenizers.Tokenizer` the NanoChat-style interface."""

    def __init__(self, tok):
        self.tok = tok
        self.bos = tok.token_to_id("[BOS]")

    def get_bos_token_id(self):
        return self.bos

    def get_vocab_size(self):
        return self.tok.get_vocab_size()

    def encode(self, text, prepend=None, num_threads=4):
        if isinstance(text, list):
            return [self._one(t, prepend) for t in text]
        return self._one(text, prepend)

    def _one(self, text, prepend=None):
        ids = self.tok.encode(text, add_special_tokens=False).ids
        if prepend is not None:
            ids = [prepend] + ids
        return ids

    def decode(self, ids):
        return self.tok.decode(ids)

    def to_str(self):
        return self.tok.to_str()


def get_tokenizer(cfg):
    if cfg.nanochat_dir:
        nanochat_repo = cfg.nanochat_dir
        if nanochat_repo not in sys.path:
            sys.path.insert(0, nanochat_repo)
        try:
            from nanochat.tokenizer import get_tokenizer
            return get_tokenizer(), nanochat_repo
        except Exception as exc:
            print(f"[TOKENIZER] NanoChat tokenizer unavailable: {exc}")

    try:
        from tokenizers import Tokenizer
        import glob
        # FIX: only pick real tokenizer files, never the TinyStories text cache.
        candidates = sorted(glob.glob(os.path.join(cfg.save_dir, "bpe_*.json")))
        if candidates:
            return HFTokenizerAdapter(Tokenizer.from_file(candidates[0])), None
    except Exception as exc:
        print(f"[TOKENIZER] Local BPE tokenizer unavailable: {exc}")

    class TinyStoriesFallback:
        def __init__(self):
            try:
                import tiktoken
                self.enc = tiktoken.get_encoding("gpt2")
            except ImportError:
                raise RuntimeError("Install tiktoken or configure NanoChat")

        def get_bos_token_id(self):
            return 50256

        def get_vocab_size(self):
            return 50257

        def encode(self, text, prepend=None, num_threads=4):
            if isinstance(text, list):
                return [self._encode_one(t, prepend) for t in text]
            return self._encode_one(text, prepend)

        def _encode_one(self, text, prepend=None):
            ids = self.enc.encode(text)
            if prepend is not None:
                ids.insert(0, prepend)
            return ids

        def decode(self, ids):
            return self.enc.decode(ids)

    return TinyStoriesFallback(), None


def tokenizer_vocab_size(tokenizer):
    if hasattr(tokenizer, "get_vocab_size"):
        return tokenizer.get_vocab_size()
    if hasattr(tokenizer, "get_vocab_size"):
        return tokenizer.get_vocab_size()
    return 50257


def _tokenizer_cache_fingerprint(tokenizer):
    bos = tokenizer.get_bos_token_id()
    descriptor = {
        "class": f"{type(tokenizer).__module__}.{type(tokenizer).__qualname__}",
        "vocab_size": tokenizer_vocab_size(tokenizer),
        "bos_id": bos,
    }
    if hasattr(tokenizer, "to_str"):
        serialized = tokenizer.to_str()
        descriptor["serialized_sha256"] = hashlib.sha256(
            serialized.encode("utf-8")
        ).hexdigest()
    else:
        encoding_name = getattr(getattr(tokenizer, "enc", None), "name", None)
        if encoding_name:
            descriptor["encoding_name"] = encoding_name
        else:
            descriptor["probes"] = [
                _encode_tinystories_text(tokenizer, text, bos)
                for text in (
                    "Once upon a time, Lily found a little red ball.",
                    "The quick brown fox jumps over the lazy dog.",
                    "TinyStories: café, naïve, and 東京.",
                )
            ]
    return hashlib.sha256(
        json.dumps(descriptor, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]


def _encode_tinystories_text(tokenizer, text, bos):
    if hasattr(tokenizer, "encode"):
        try:
            encoded = tokenizer.encode(text)
            ids = encoded.ids if hasattr(encoded, "ids") else encoded
        except TypeError:
            ids = tokenizer.encode(text, prepend=bos)
    else:
        ids = []
    ids = list(ids)
    if bos is not None and (not ids or ids[0] != bos):
        ids.insert(0, bos)
    return [int(token_id) for token_id in ids]


def _tinystories_text_cache_path(cache_dir, max_samples):
    label = str(max_samples) if max_samples else "full"
    return os.path.join(cache_dir, f"tinystories_{label}_v2.json")


def _load_tinystories_texts(cache_dir, max_samples):
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = _tinystories_text_cache_path(cache_dir, max_samples)

    if os.path.isfile(cache_path):
        size_mb = os.path.getsize(cache_path) / (1024 ** 2)
        print(
            f"[DATA] Loading cached TinyStories from {cache_path} "
            f"({size_mb:.1f} MB)",
            flush=True,
        )
        with open(cache_path, "r", encoding="utf-8") as cache_file:
            texts = json.load(cache_file)
        print(f"[DATA] Loaded {len(texts):,} cached stories", flush=True)
        return texts, cache_path

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Install `datasets` or provide a cached TinyStories JSON file"
        ) from exc

    ds = load_dataset(
        "roneneldan/TinyStories",
        split="train",
        streaming=True,
        token=os.environ.get("HF_TOKEN"),
    )
    texts = []
    skipped = 0
    target = max_samples if max_samples else None
    print(
        f"[DATA] Streaming TinyStories target={target or 'full'}",
        flush=True,
    )
    for item in ds:
        text = str(item.get("text", "")).strip()
        if len(text) < 20:
            skipped += 1
            continue
        texts.append(text)
        fetched = len(texts)
        report_every = 1000 if target and target <= 10000 else 10000
        if fetched % report_every == 0:
            pct = f" ({100 * fetched // target}%)" if target else ""
            print(
                f"[DATA] fetched {fetched:,} stories "
                f"skipped={skipped:,}{pct}",
                flush=True,
            )
        if target and fetched >= target:
            break
    print(
        f"[DATA] Download complete: {len(texts):,} stories "
        f"skipped={skipped:,}",
        flush=True,
    )
    with open(cache_path, "w", encoding="utf-8") as cache_file:
        json.dump(texts, cache_file)
    print(f"[DATA] Saved cache to {cache_path}", flush=True)
    return texts, cache_path


def get_or_create_tinystories_token_cache(cache_dir, max_samples, tokenizer):
    os.makedirs(cache_dir, exist_ok=True)
    text_cache_path = _tinystories_text_cache_path(cache_dir, max_samples)
    texts = None
    if not os.path.isfile(text_cache_path):
        texts, text_cache_path = _load_tinystories_texts(cache_dir, max_samples)
    text_stat = os.stat(text_cache_path)
    fingerprint = _tokenizer_cache_fingerprint(tokenizer)
    label = str(max_samples) if max_samples else "full"
    token_cache_path = os.path.join(
        cache_dir, f"tinystories_{label}_v2_tokens_{fingerprint}.pt"
    )
    metadata = {
        "format_version": 1,
        "text_cache_path": os.path.abspath(text_cache_path),
        "text_cache_size": text_stat.st_size,
        "text_cache_mtime_ns": text_stat.st_mtime_ns,
        "max_samples": max_samples,
        "tokenizer_fingerprint": fingerprint,
        "vocab_size": tokenizer_vocab_size(tokenizer),
        "bos_id": tokenizer.get_bos_token_id(),
    }

    if os.path.isfile(token_cache_path):
        payload = torch.load(
            token_cache_path, map_location="cpu", weights_only=True
        )
        if not isinstance(payload, dict):
            raise RuntimeError(f"Invalid TinyStories token cache: {token_cache_path}")
        if payload.get("metadata") == metadata:
            token_ids = payload.get("token_ids")
            offsets = payload.get("offsets")
            if (
                not torch.is_tensor(token_ids)
                or token_ids.dtype != torch.int32
                or token_ids.ndim != 1
                or not torch.is_tensor(offsets)
                or offsets.dtype != torch.int64
                or offsets.ndim != 1
                or offsets.numel() < 1
                or int(offsets[0].item()) != 0
                or int(offsets[-1].item()) != token_ids.numel()
                or not torch.all(offsets[1:] >= offsets[:-1]).item()
            ):
                raise RuntimeError(
                    f"Malformed TinyStories token cache: {token_cache_path}"
                )
            print(
                f"[DATA] Loaded tokenized cache: {token_ids.numel():,} tokens "
                f"from {offsets.numel() - 1:,} stories",
                flush=True,
            )
            return token_cache_path, payload
        print("[DATA] Token cache metadata changed; rebuilding", flush=True)

    if texts is None:
        texts, _ = _load_tinystories_texts(cache_dir, max_samples)
    bos = tokenizer.get_bos_token_id()
    flat_token_ids = []
    offsets = [0]
    for index, text in enumerate(texts, start=1):
        flat_token_ids.extend(_encode_tinystories_text(tokenizer, text, bos))
        offsets.append(len(flat_token_ids))
        if index % 1000 == 0:
            print(f"[DATA] tokenized {index:,}/{len(texts):,} stories", flush=True)

    payload = {
        "metadata": metadata,
        "token_ids": torch.tensor(flat_token_ids, dtype=torch.int32),
        "offsets": torch.tensor(offsets, dtype=torch.int64),
    }
    atomic_torch_save(payload, token_cache_path)
    print(
        f"[DATA] Saved tokenized cache: {token_cache_path} "
        f"({len(flat_token_ids):,} tokens)",
        flush=True,
    )
    return token_cache_path, payload


def setup_huggingface_auth():
    """Load an HF token from environment or Colab userdata without exposing it."""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if not token:
        try:
            from google.colab import userdata
            token = userdata.get("HF_TOKEN")
        except Exception:
            token = None

    if not token:
        print("[HF] No HF token configured; using unauthenticated access")
        return

    os.environ["HF_TOKEN"] = token
    os.environ["HUGGING_FACE_HUB_TOKEN"] = token
    try:
        from huggingface_hub import login
        login(token=token, add_to_git_credential=False)
        print("[HF] Authenticated from configured secret")
    except Exception as exc:
        print(f"[HF] Token configured but authentication setup failed: {exc}")


def setup_colab_dataset_cache(cfg):
    if cfg.dataset_cache_dir:
        cache_dir = cfg.dataset_cache_dir
    elif os.path.isdir("/content/drive/MyDrive"):
        cache_dir = "/content/drive/MyDrive/HBD-LM-Dataset"
    else:
        cache_dir = cfg.save_dir
        if os.path.isdir("/content"):
            print(
                "[DATA] Drive is not mounted. Mount it in a notebook cell first "
                "or pass --dataset-cache-dir.",
                flush=True,
            )

    os.makedirs(cache_dir, exist_ok=True)
    cfg.dataset_cache_dir = cache_dir
    print(f"[DATA] Persistent cache: {cache_dir}", flush=True)


def fmt_time(seconds):
    seconds = int(max(0, seconds))
    hours, rem = divmod(seconds, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}h{minutes:02d}m" if hours else f"{minutes}m{secs:02d}s"


@torch.no_grad()
def evaluate_diffusion(model, batches, device, pad_id, block_size, mask_pad=True,
                       seed=1234, max_rows=256, hi_noise=0.7):
    """Masked-token CE and accuracy of the diffusion head on the fixed validation rows,
    in the same block-wise dual-stream format used for training. The noise is drawn from
    a seeded generator, so the number is comparable across steps. The `hi` numbers cover
    only blocks with noise level t >= hi_noise (mostly masked, the drafting regime)."""
    was_training = model.training
    model.eval()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    n = n_hi = rows = 0
    ce_sum = ce_hi = acc_sum = acc_hi = 0.0
    wl_sum = 0.0
    region_total = 0
    for item in batches:
        batch = (item[0] if isinstance(item, tuple) else item).to(device)
        x0 = batch[:, :-1]
        x_t, t_tok, region = block_noisy_inputs(
            x0, model.mask_id, block_size, pad_id, mask_pad, "stratified", gen
        )
        diff_logits, _ = block_dual_forward(model, x0, x_t, block_size)
        masked = (x_t == model.mask_id) & region
        if masked.any():
            lg = diff_logits[masked].float()
            tgt = x0[masked]
            ce = F.cross_entropy(lg, tgt, reduction="none")
            ok = (lg.argmax(-1) == tgt).float()
            hi = t_tok[masked] >= hi_noise
            n += ce.numel()
            ce_sum += ce.sum().item()
            acc_sum += ok.sum().item()
            n_hi += int(hi.sum().item())
            ce_hi += (ce * hi.float()).sum().item()
            acc_hi += (ok * hi.float()).sum().item()
            wl_sum += (ce * diffusion_time_weight(t_tok[masked])).sum().item()
        region_total += int(region.sum().item())
        rows += x0.size(0)
        if rows >= max_rows:
            break
    model.train(was_training)
    nan = float("nan")
    return {
        "diff_ce": ce_sum / n if n else nan,
        "diff_acc": acc_sum / n if n else nan,
        "diff_ce_hi": ce_hi / n_hi if n_hi else nan,
        "diff_acc_hi": acc_hi / n_hi if n_hi else nan,
        "diff_loss": wl_sum / max(region_total, 1),
        "masked_tokens": n,
        "rows": rows,
    }


@torch.no_grad()
def evaluate_drafting(model, batches, device, pad_id, k=8, prefix_lens=(32, 64, 128, 192),
                      max_rows=128):
    """Speculative-decoding acceptance measured on held-out text, batched.

    For each prefix length n the true text x[:n] is the verified prefix; the diffusion
    pass drafts k tokens after it; the AR pass scores prefix+draft; a draft token is
    accepted if it equals the AR argmax and every earlier draft token was accepted. This
    is exactly the rule in speculative_generate, evaluated on real prefixes.

    Per draft position j (1-based):
      cond[j]  = P(position j accepted | positions 1..j-1 accepted)
      cum[j]   = P(positions 1..j all accepted)
      truth[j] = P(draft token j equals the true next token), for reference
    tokens_per_cycle = 1 + mean accepted drafts; TPF = tokens_per_cycle / 2 (two passes/cycle).
    """
    was_training = model.training
    model.eval()
    reached = torch.zeros(k, dtype=torch.float64)
    matched = torch.zeros(k, dtype=torch.float64)
    truth = torch.zeros(k, dtype=torch.float64)
    cycles = 0
    rows = 0
    for item in batches:
        batch = (item[0] if isinstance(item, tuple) else item).to(device)
        x = batch[:, :-1]
        for n in prefix_lens:
            if n + k > x.size(1):
                continue
            seg = x[:, :n + k]
            valid = ~pad_token_mask(seg, pad_id).any(dim=1)
            if not valid.any():
                continue
            seg = seg[valid]
            ctx = seg[:, :n]
            masks = torch.full((seg.size(0), k), model.mask_id, dtype=torch.long, device=device)
            draft_logits, _ = model(torch.cat((ctx, masks), 1), make_tidar_mask(n + k, n, device))
            draft = draft_logits[:, n:].argmax(-1)
            ar_logits, _ = model(torch.cat((ctx, draft), 1), make_causal_mask(n + k, device))
            ar_pred = ar_logits[:, n - 1:n - 1 + k].argmax(-1)
            match = (ar_pred == draft).long()
            run = match.cumprod(dim=1)                       # 1 while the accepted prefix continues
            prev = torch.cat((torch.ones_like(run[:, :1]), run[:, :-1]), dim=1)
            reached += prev.sum(0).double().cpu()
            matched += run.sum(0).double().cpu()
            truth += (draft == seg[:, n:]).sum(0).double().cpu()
            cycles += seg.size(0)
        rows += x.size(0)
        if rows >= max_rows:
            break
    model.train(was_training)
    if cycles == 0:
        return {"cycles": 0, "k": k}
    accepted = (matched.sum() / cycles).item()
    return {
        "k": k,
        "cycles": cycles,
        "accepted_per_cycle": accepted,
        "tokens_per_cycle": 1.0 + accepted,
        "tpf": (1.0 + accepted) / 2.0,
        "cond": [(matched[j] / reached[j]).item() if reached[j] > 0 else float("nan") for j in range(k)],
        "cum": [(matched[j] / cycles).item() for j in range(k)],
        "truth": [(truth[j] / cycles).item() for j in range(k)],
    }


def format_diffusion_validation(res):
    return (
        f"masked CE={res['diff_ce']:.3f} acc={res['diff_acc']:.2%} | "
        f"high-noise (t>=0.7) CE={res['diff_ce_hi']:.3f} acc={res['diff_acc_hi']:.2%} | "
        f"weighted loss={res['diff_loss']:.3f} | masked tokens={res['masked_tokens']:,}"
    )


def format_drafting_validation(res):
    if not res.get("cycles"):
        return "no usable validation rows"
    fmt = lambda xs: " ".join(f"{x:.2f}" for x in xs)
    return (
        f"k={res['k']}: accepted/cycle={res['accepted_per_cycle']:.2f} "
        f"tokens/cycle={res['tokens_per_cycle']:.2f} TPF={res['tpf']:.2f} (AR=1.00) "
        f"| P(accept pos j | earlier ok): {fmt(res['cond'])} "
        f"| P(first j accepted): {fmt(res['cum'])} "
        f"| draft==truth: {fmt(res['truth'])} | cycles={res['cycles']}"
    )


def collect_val_batches(val_loader, min_tokens):
    """Materialise a fixed validation set once, so every evaluation sees the
    same batches and results are comparable across steps."""
    batches, total = [], 0
    for item in val_loader:
        batch = item[0] if isinstance(item, tuple) else item
        batches.append(batch.detach().clone())
        total += batch[:, 1:].numel()
        if total >= min_tokens:
            break
    return batches


def headline_bpb(res, mask_pad):
    """(value, note) for the single BPB number: padding excluded when it is masked from the loss."""
    if mask_pad and "bits_per_token_nopad" in res:
        return res["bits_per_token_nopad"], "bits per token, padding excluded"
    return res["bits_per_token"], "bits per token, not per byte"


def format_validation(res):
    line = (
        f"loss={res['loss']:.3f} ppl={math.exp(min(res['loss'], 50)):.2f} "
        f"bits/tok={res['bits_per_token']:.3f}"
    )
    if "loss_nopad" in res:
        line += (
            f" | no-pad loss={res['loss_nopad']:.3f} "
            f"bits/tok={res['bits_per_token_nopad']:.3f} pad={res['pad_frac']:.1%}"
        )
    return line + f" | tokens={res['tokens']:,}"


def peak_training_flops(device):
    """(peak FLOP/s, precision label) for the precision this script really uses:
    bf16 autocast on sm80+ GPUs, fp32 elsewhere."""
    if device.type != "cuda":
        return float("inf"), "fp32 (cpu)"
    if torch.cuda.get_device_capability(device)[0] >= 8:
        return peak_bf16_flops(device), "bf16 autocast"
    name = torch.cuda.get_device_name(device).lower()
    for needle, flops in (("t4", 8.1e12), ("v100", 15.7e12), ("p100", 9.3e12)):
        if needle in name:
            return flops, "fp32 (no native bf16 on this GPU)"
    return float("inf"), "fp32 (no native bf16 on this GPU)"


def peak_bf16_flops(device):
    if device.type != "cuda":
        return float("inf")
    name = torch.cuda.get_device_name(device).lower()
    table = (
        ("b200", 2.25e15), ("b100", 1.8e15),
        ("h200", 989e12), ("h100", 989e12),
        ("a100", 312e12), ("l40s", 362e12),
        ("l4", 121e12), ("5090", 209.5e12),
        ("4090", 165.2e12), ("3090", 71e12),
    )
    for needle, flops in table:
        if needle in name:
            return flops
    return float("inf")


def setup_mixed_optimizer(model, cfg, nanochat_repo=None):
    """Use NanoChat's MuonAdamW when available, else a grouped AdamW."""
    embedding_params = [model.embed.weight]
    value_embedding_params = [model.value_embed.weight]
    scalar_params = [model.resid_lambdas, model.x0_lambdas,
                     model.smear_lambda, model.backout_lambda]
    matrix_params = []
    for block in model.blocks:
        matrix_params.extend([
            block.attn.wq.weight,
            block.attn.wk.weight,
            block.attn.wv.weight,
            block.attn.wo.weight,
            block.attn.ve_gate.weight,
            block.fc1.weight,
            block.fc2.weight,
        ])
    matrix_params.append(model.smear_gate.weight)

    optimizer = None
    if nanochat_repo:
        if nanochat_repo not in sys.path:
            sys.path.insert(0, nanochat_repo)
        try:
            from nanochat.optim import MuonAdamW

            groups = [
                dict(kind="adamw", params=embedding_params, lr=cfg.lr * 0.3,
                     betas=(0.8, 0.95), eps=1e-10, weight_decay=0.001),
                dict(kind="adamw", params=value_embedding_params, lr=cfg.lr * 0.15,
                     betas=(0.8, 0.95), eps=1e-10, weight_decay=0.01),
                dict(kind="adamw", params=scalar_params, lr=cfg.lr * 0.5,
                     betas=(0.8, 0.95), eps=1e-10, weight_decay=0.0),
            ]
            for shape in sorted({p.shape for p in matrix_params}):
                shaped = [p for p in matrix_params if p.shape == shape]
                groups.append(dict(
                    kind="muon", params=shaped, lr=cfg.lr,
                    momentum=0.95, ns_steps=5, beta2=0.95,
                    weight_decay=cfg.weight_decay,
                ))
            optimizer = MuonAdamW(groups)
            print("[OPT] Using NanoChat MuonAdamW")
        except Exception as exc:
            print(f"[OPT] Falling back to AdamW: {exc}")
            optimizer = None

    if optimizer is None:
        # FIX: the fallback used to skip value_embed and the scalar lambdas,
        # so they never trained. Every parameter is now in a group.
        optimizer = torch.optim.AdamW([
            {"params": embedding_params, "lr": cfg.lr * 0.3, "weight_decay": 0.001},
            {"params": value_embedding_params, "lr": cfg.lr * 0.15, "weight_decay": 0.01},
            {"params": scalar_params, "lr": cfg.lr * 0.5, "weight_decay": 0.0},
            {"params": matrix_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
        ], fused=next(model.parameters()).is_cuda)
        print("[OPT] Using grouped AdamW")

    covered = {id(p) for g in optimizer.param_groups for p in g["params"]}
    missing = [n for n, p in model.named_parameters() if id(p) not in covered]
    assert not missing, f"Parameters missing from optimizer: {missing}"
    for group in optimizer.param_groups:
        group["initial_lr"] = group["lr"]
    return optimizer


def make_batch_loader(document_ids, seq_len, batch_size, device):
    dataset = torch.empty((0,), dtype=torch.long)
    for ids in document_ids:
        dataset = torch.cat((dataset, ids.cpu()))
    split = (dataset.numel() // (seq_len + 1)) * (seq_len + 1)
    dataset = dataset[:split].view(-1, seq_len + 1)
    if dataset.numel() == 0:
        raise RuntimeError("No training tokens were produced")

    perm = torch.randperm(dataset.size(0))
    dataset = dataset[perm]
    for start in range(0, dataset.size(0) - batch_size + 1, batch_size):
        batch = dataset[start:start + batch_size]
        yield batch[:, :-1].to(device), batch[:, 1:].to(device)


def lr_schedule(step, warmup, warmdown_ratio, final_lr_frac, total_steps, lr):
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    warmdown_start = int(total_steps * (1.0 - warmdown_ratio))
    if step < warmdown_start:
        return lr
    progress = (step - warmdown_start) / max(1, total_steps - warmdown_start)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return lr * (final_lr_frac + (1.0 - final_lr_frac) * cosine)


@torch.no_grad()
def greedy_generate(model, tokenizer, prompt, max_tokens, device,
                    temperature=0.7, top_p=0.9, max_context=256):
    """Autoregressive generation. temperature<=0 gives greedy decoding.
    Sampling uses temperature + nucleus (top-p); stops at the BOS/end-of-text
    token; the context is cropped to the last `max_context` tokens."""
    model.eval()
    try:
        encoded = tokenizer.encode(prompt)
        ids = encoded.ids if hasattr(encoded, "ids") else encoded
    except Exception:
        ids = []
    ids = list(ids)
    bos = getattr(tokenizer, "get_bos_token_id", lambda: None)()
    if bos is not None and (not ids or ids[0] != bos):
        ids.insert(0, bos)  # training data is BOS-aligned
    if not ids:
        ids = [0]
    generated = torch.tensor([ids], dtype=torch.long, device=device)

    for _ in range(max_tokens):
        ctx = generated[:, -max_context:]
        logits, _ = model(ctx, make_causal_mask(ctx.size(1), device))
        last = logits[:, -1].float()
        if temperature is None or temperature <= 0:
            next_token = last.argmax(dim=-1, keepdim=True)
        else:
            probs = torch.softmax(last / temperature, dim=-1)
            sorted_probs, sorted_idx = probs.sort(dim=-1, descending=True)
            # drop tokens outside the smallest set whose mass reaches top_p
            outside = (sorted_probs.cumsum(dim=-1) - sorted_probs) > top_p
            sorted_probs = sorted_probs.masked_fill(outside, 0.0)
            sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True)
            choice = torch.multinomial(sorted_probs, 1)
            next_token = sorted_idx.gather(-1, choice)
        if bos is not None and int(next_token.item()) == bos:
            break  # end of story; do not append the stop token
        generated = torch.cat((generated, next_token), dim=1)

    try:
        return tokenizer.decode(generated[0].tolist())
    except Exception:
        return str(generated[0].tolist())


@torch.no_grad()
def speculative_generate(model, tokenizer, prompt, max_tokens, device, k=8, max_context=256):
    """Greedy linear self-speculation (paper Sec. 3.3), no KV cache.

    Each cycle: (1) the diffusion pass drafts k tokens in parallel after the
    verified prefix; (2) the AR pass scores prefix+draft causally; (3) the longest
    draft prefix that matches the AR argmax is accepted, plus one extra AR token.
    The text equals greedy AR decoding; only the number of forward passes changes.
    Returns (text, stats). A cycle costs two forward passes, so TPF = tokens / (2 * cycles).
    """
    model.eval()
    try:
        encoded = tokenizer.encode(prompt)
        ids = encoded.ids if hasattr(encoded, "ids") else encoded
    except Exception:
        ids = []
    ids = list(ids)
    bos = getattr(tokenizer, "get_bos_token_id", lambda: None)()
    if bos is not None and (not ids or ids[0] != bos):
        ids.insert(0, bos)
    if not ids:
        ids = [0]
    generated = torch.tensor([ids], dtype=torch.long, device=device)
    keep = max(1, max_context - k)
    cycles = produced = accepted = 0
    pos_reached = [0] * k    # cycles in which draft position j was reached (first j-1 accepted)
    pos_matched = [0] * k    # cycles in which draft position j was accepted

    while produced < max_tokens:
        ctx = generated[:, -keep:]
        n = ctx.size(1)
        masks = torch.full((1, k), model.mask_id, dtype=torch.long, device=device)
        draft_logits, _ = model(torch.cat((ctx, masks), dim=1), make_tidar_mask(n + k, n, device))
        draft = draft_logits[:, n:].argmax(-1)                       # [1, k]
        ar_logits, _ = model(torch.cat((ctx, draft), dim=1), make_causal_mask(n + k, device))
        ar_pred = ar_logits[:, n - 1:].argmax(-1)                    # [1, k + 1]
        match = (ar_pred[:, :k] == draft)[0].int()
        m = int(match.cumprod(0).sum().item())                       # accepted draft prefix
        new = torch.cat((draft[:, :m], ar_pred[:, m:m + 1]), dim=1)[0].tolist()
        cycles += 1
        accepted += m
        for j in range(k):
            if m >= j:
                pos_reached[j] += 1
            if m >= j + 1:
                pos_matched[j] += 1
        stop = False
        if bos is not None and bos in new:
            new = new[:new.index(bos)]
            stop = True
        new = new[:max_tokens - produced]
        if new:
            generated = torch.cat(
                (generated, torch.tensor([new], dtype=torch.long, device=device)), dim=1
            )
        produced += len(new)
        if stop:
            break

    stats = {
        "cycles": cycles,
        "tokens": produced,
        "tokens_per_cycle": produced / max(cycles, 1),
        "accepted_drafts_per_cycle": accepted / max(cycles, 1),
        "tpf": produced / max(2 * cycles, 1),
        "pos_reached": pos_reached,
        "pos_matched": pos_matched,
    }
    try:
        text = tokenizer.decode(generated[0].tolist())
    except Exception:
        text = str(generated[0].tolist())
    return text, stats


def unwrap_model(model):
    model = model.module if hasattr(model, "module") else model
    return getattr(model, "_orig_mod", model)


def atomic_torch_save(payload, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temp_path = path + ".tmp"
    torch.save(payload, temp_path)
    os.replace(temp_path, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=10000)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="")
    parser.add_argument("--nanochat-dir", default=r"C:\Users\KIIT\Downloads\sg_indian models\model-research\nanochat")
    parser.add_argument("--save-dir", default="./hbd_25m_checkpoints")
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--n-layers", type=int, default=6)
    parser.add_argument("--d-ff", type=int, default=1536)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--num-steps", type=int, default=1000)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--eval-tokens", type=int, default=10000)
    parser.add_argument("--fp8", action="store_true")
    parser.add_argument("--total-batch-size", type=int, default=-1)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--prompt", default="")
    parser.add_argument("--generate-tokens", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=0.7,
                        help="Sampling temperature for --generate-tokens (0 = greedy)")
    parser.add_argument("--top-p", type=float, default=0.9,
                        help="Nucleus sampling threshold for --generate-tokens")
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--save-every", type=int, default=500)
    parser.add_argument("--core-every", type=int, default=-1)
    parser.add_argument("--core-max-per-task", type=int, default=-1)
    parser.add_argument("--dataset-cache-dir", default="")
    parser.add_argument("--eval-every", type=int, default=200,
                        help="Validate every N optimizer steps (-1 to disable)")
    parser.add_argument("--val-tokens", type=int, default=100000,
                        help="Size of the fixed validation set (periodic and final eval)")
    parser.add_argument("--sample-every", type=int, default=400,
                        help="Print a text sample every N optimizer steps (-1 to disable)")
    parser.add_argument("--sample-prompt",
                        default="Once upon a time, there was a little girl named Lily.")
    parser.add_argument("--sample-tokens", type=int, default=80)
    parser.add_argument("--loss-mix", choices=["paper", "kappa"], default="paper",
                        help="paper: ar + alpha*diff (fixed). kappa: kappa*diff + (1-kappa)*ar with kappa 0.1->0.6")
    parser.add_argument("--alpha", type=float, default=0.3,
                        help="Diffusion loss weight in --loss-mix paper (aim for alpha*diff ~ ar in the log)")
    parser.add_argument("--ar-warmup-frac", type=float, default=0.35,
                        help="Leading fraction of steps trained AR-only; the diffusion pass is skipped (faster)")
    parser.add_argument("--diff-avg", choices=["global", "per-sample"], default="global")
    parser.add_argument("--mask-pad", action=argparse.BooleanOptionalAction, default=True,
                        help="Exclude BOS padding positions from the loss (use --no-mask-pad for the old behaviour)")
    parser.add_argument("--t-sampling", choices=["stratified", "uniform"], default="stratified")
    parser.add_argument("--diff-mode", choices=["block", "span"], default="block",
                        help="block: paper-style block-wise dual-stream training over the whole row "
                             "(default). span: legacy single noised suffix per row.")
    parser.add_argument("--block-size", type=int, default=8,
                        help="Diffusion block length for --diff-mode block (match --speculative-k)")
    parser.add_argument("--diff-ramp-steps", type=int, default=100,
                        help="Ramp the diffusion weight 0 -> alpha over this many optimizer steps "
                             "after the AR-only stage (0 = no ramp)")
    parser.add_argument("--val-draft-k", type=int, default=8,
                        help="Draft width for the acceptance validation metric")
    parser.add_argument("--val-draft-rows", type=int, default=128,
                        help="Validation rows used for the acceptance metric")
    parser.add_argument("--speculative-k", type=int, default=0,
                        help="With --generate-tokens: greedy self-speculation, drafting k tokens per cycle")
    parser.add_argument(
        "--prepare-token-cache",
        action="store_true",
        help="Tokenize cached TinyStories on CPU, save the token cache, and exit",
    )
    args = parser.parse_args()
    setup_huggingface_auth()

    cfg = Config(
        epochs=args.epochs,
        max_samples=args.max_samples,
        d_model=args.d_model,
        n_layers=args.n_layers,
        d_ff=args.d_ff,
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        device=args.device,
        nanochat_dir=args.nanochat_dir,
        save_dir=args.save_dir,
        compile_model=args.compile,
        resume=args.resume,
        num_steps=args.num_steps,
        smoke_test=args.smoke_test,
        eval_tokens=args.eval_tokens,
        fp8=args.fp8,
        total_batch_size=args.total_batch_size,
        log_every=args.log_every,
        save_every=args.save_every,
        core_every=args.core_every,
        core_max_per_task=args.core_max_per_task,
        dataset_cache_dir=args.dataset_cache_dir,
        eval_every=args.eval_every,
        val_tokens=args.val_tokens,
        sample_every=args.sample_every,
        sample_prompt=args.sample_prompt,
        sample_tokens=args.sample_tokens,
        loss_mix=args.loss_mix,
        alpha=args.alpha,
        ar_warmup_frac=args.ar_warmup_frac,
        diff_avg=args.diff_avg,
        t_sampling=args.t_sampling,
        mask_pad=args.mask_pad,
        diff_mode=args.diff_mode,
        block_size=args.block_size,
        diff_ramp_steps=args.diff_ramp_steps,
        val_draft_k=args.val_draft_k,
        val_draft_rows=args.val_draft_rows,
    )
    cfg, device = auto_hardware(cfg)
    if cfg.smoke_test:
        # FIX: shrink the run *before* schedules are computed.
        cfg.num_steps = min(cfg.num_steps, 5)
        cfg.warmup_steps = 1
        cfg.log_every = 1
        cfg.grad_accum_steps = min(cfg.grad_accum_steps, 2)
        cfg.eval_every = -1
        cfg.sample_every = -1
    setup_colab_dataset_cache(cfg)

    if args.prepare_token_cache:
        if args.smoke_test:
            raise ValueError("--prepare-token-cache cannot be combined with --smoke-test")
        if cfg.nanochat_dir:
            raise ValueError(
                "TinyStories token-cache preparation requires --nanochat-dir \"\""
            )
        tokenizer, _ = get_tokenizer(cfg)
        token_cache_path, token_cache = get_or_create_tinystories_token_cache(
            cfg.dataset_cache_dir, cfg.max_samples, tokenizer
        )
        print(
            f"[DATA] Token cache ready: {token_cache_path} "
            f"({token_cache['token_ids'].numel():,} tokens)",
            flush=True,
        )
        return

    ddp_rank = 0
    world_size = 1
    if all(k in os.environ for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE")):
        ddp_rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        if torch.cuda.is_available():
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
            torch.distributed.init_process_group(
                backend="nccl",
                device_id=device,
            )
            cfg.batch_size = max(1, cfg.batch_size)
            if cfg.total_batch_size > 0:
                micro_tokens = cfg.batch_size * cfg.seq_len * world_size
                cfg.grad_accum_steps = max(
                    1,
                    math.ceil(cfg.total_batch_size / max(1, micro_tokens)),
                )
    torch.manual_seed(42 + ddp_rank)
    random.seed(42 + ddp_rank)
    np.random.seed(42 + ddp_rank)
    if hasattr(torch, "use_deterministic_algorithms"):
        torch.use_deterministic_algorithms(False)

    if cfg.smoke_test:
        class SmokeTokenizer:
            def get_vocab_size(self):
                return 256

            def get_bos_token_id(self):
                return 4

        tokenizer = SmokeTokenizer()
        nanochat_repo = None
        cfg.nanochat_dir = ""
    else:
        tokenizer, nanochat_repo = get_tokenizer(cfg)
    vocab_size = tokenizer_vocab_size(tokenizer)
    mask_id = vocab_size
    pad_id = tokenizer.get_bos_token_id()  # the loader pads rows with BOS
    if hasattr(torch, "device") and hasattr(torch.nn.Module, "to_empty"):
        try:
            with torch.device("meta"):
                model = OptimizedHybridCopulaLM(cfg, vocab_size, mask_id)
            model.to_empty(device=device)
            model.init_weights()
        except Exception as exc:
            print(f"[INIT] Meta-device init unavailable, using direct init: {exc}")
            model = OptimizedHybridCopulaLM(cfg, vocab_size, mask_id).to(device)
    else:
        model = OptimizedHybridCopulaLM(cfg, vocab_size, mask_id).to(device)
    if cfg.fp8:
        if device.type != "cuda" or torch.cuda.get_device_capability()[0] < 9:
            print("[FP8] Hopper-class GPU required; keeping BF16")
        else:
            try:
                sys.path.insert(0, cfg.nanochat_dir)
                from nanochat.fp8 import convert_to_float8_training
                model = convert_to_float8_training(
                    model,
                    module_filter_fn=lambda mod, fqn: (
                        mod.in_features % 16 == 0
                        and mod.out_features % 16 == 0
                        and mod.in_features >= 128
                        and mod.out_features >= 128
                    ),
                )
                print("[FP8] Tensorwise FP8 matmuls enabled")
            except Exception as exc:
                print(f"[FP8] Falling back to BF16: {exc}")
    optimizer = setup_mixed_optimizer(model, cfg, nanochat_repo)

    if cfg.compile_model and hasattr(torch, "compile"):
        model = torch.compile(model)

    if world_size > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
        )

    print(f"[MODEL] parameters={sum(p.numel() for p in model.parameters()):,}")
    print(
        f"[MODEL] d_model={cfg.d_model} layers={cfg.n_layers} "
        f"d_ff={cfg.d_ff} heads={cfg.n_heads} kv_heads={cfg.n_kv_heads}"
    )
    print(f"[DATA] device={device}, vocab={vocab_size}, seq_len={cfg.seq_len}")

    os.makedirs(cfg.save_dir, exist_ok=True)
    causal_mask = make_causal_mask(cfg.seq_len, device)

    global_step = 0
    dataloader_state = None
    # FIX: eval-only and generation previously ran on random weights unless
    # --resume was also passed.
    load_checkpoint = cfg.resume or args.eval_only or args.generate_tokens > 0
    if load_checkpoint:
        resume_path = os.path.join(cfg.save_dir, "hbd_optimized_latest.pt")
        if os.path.isfile(resume_path):
            checkpoint = torch.load(resume_path, map_location=device, weights_only=False)
            state = checkpoint["model_state_dict"]
            normalized = {}
            for key, value in state.items():
                changed = True
                while changed:  # strip stacked DDP / torch.compile prefixes
                    changed = False
                    for prefix in ("module.", "_orig_mod."):
                        if key.startswith(prefix):
                            key = key[len(prefix):]
                            changed = True
                normalized[key] = value
            state = normalized
            raw_model = model.module if hasattr(model, "module") else model
            raw_model = getattr(raw_model, "_orig_mod", raw_model)
            raw_model.load_state_dict(state)
            if cfg.resume and "optimizer_state_dict" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            global_step = int(checkpoint.get("step", 0)) * cfg.grad_accum_steps
            dataloader_state = checkpoint.get("dataloader_state")
            rng = checkpoint.get("rng_state")
            if rng:
                random.setstate(rng["python"])
                torch.set_rng_state(rng["torch"].cpu())
                np.random.set_state(rng["numpy"])
                if rng["cuda"] is not None and torch.cuda.is_available():
                    torch.cuda.set_rng_state_all(
                        [state.cpu() for state in rng["cuda"]]
                    )
            if ddp_rank == 0:
                print(
                    f"[RESUME] Loaded optimizer step {global_step // cfg.grad_accum_steps} "
                    f"(micro-step {global_step}) from {resume_path}"
                )
        else:
            print(f"[RESUME] No checkpoint at {resume_path}; using random init")

    loader = TokenizedLoader(
        cfg.nanochat_dir, nanochat_repo, tokenizer, cfg.seq_len,
        cfg.batch_size, device, cfg.max_samples,
        resume_state=dataloader_state,
        rank=ddp_rank,
        world_size=world_size,
        dataset_cache_dir=cfg.dataset_cache_dir,
    )
    # FIX: evaluate on held-out data, not the training stream.
    val_loader = TokenizedLoader(
        cfg.nanochat_dir, nanochat_repo, tokenizer, cfg.seq_len,
        cfg.batch_size, device, cfg.max_samples,
        rank=0, world_size=1,
        dataset_cache_dir=cfg.dataset_cache_dir,
        split="val",
    )
    val_cache = {}

    def validation_report(model_to_eval):
        if "batches" not in val_cache:
            val_cache["batches"] = collect_val_batches(val_loader, cfg.val_tokens)
        return evaluate_bpb_detailed(
            model_to_eval, val_cache["batches"], device, cfg.val_tokens, pad_id
        )

    def diffusion_validation(model_to_eval, batches=None):
        """(diffusion validation, drafting acceptance) on the fixed validation rows."""
        if batches is None:
            if "batches" not in val_cache:
                val_cache["batches"] = collect_val_batches(val_loader, cfg.val_tokens)
            batches = val_cache["batches"]
        d = evaluate_diffusion(
            model_to_eval, batches, device, pad_id, cfg.block_size, cfg.mask_pad,
            max_rows=cfg.val_draft_rows * 2,
        )
        a = evaluate_drafting(
            model_to_eval, batches, device, pad_id, k=cfg.val_draft_k,
            max_rows=cfg.val_draft_rows,
        )
        return d, a

    if args.eval_only:
        res = validation_report(model)
        bpb, bpb_note = headline_bpb(res, cfg.mask_pad)
        if ddp_rank == 0:
            print(f"[EVAL] BPB={bpb:.4f}  ({bpb_note})")
            print(f"[EVAL] {format_validation(res)}")
            d_res, a_res = diffusion_validation(model)
            print(f"[EVAL-DIFF] {format_diffusion_validation(d_res)}")
            print(f"[EVAL-DRAFT] {format_drafting_validation(a_res)}")
            run_nanochat_core(
                model,
                tokenizer,
                device,
                nanochat_repo,
                cfg.core_max_per_task,
            )
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        return
    if args.generate_tokens > 0:
        if args.speculative_k > 0:
            text, spec = speculative_generate(
                unwrap_model(model), tokenizer, args.prompt, args.generate_tokens,
                device, k=args.speculative_k, max_context=cfg.seq_len,
            )
            if ddp_rank == 0:
                print(text)
                print(
                    f"[SPEC] greedy self-speculation (temperature ignored), k={args.speculative_k}: "
                    f"{spec['tokens']} tokens in {spec['cycles']} cycles | "
                    f"tokens/cycle={spec['tokens_per_cycle']:.2f} "
                    f"drafts accepted/cycle={spec['accepted_drafts_per_cycle']:.2f} "
                    f"TPF={spec['tpf']:.2f} (AR=1.00)"
                )
                cond = [
                    f"{m / r:.2f}" if r else "n/a"
                    for m, r in zip(spec["pos_matched"], spec["pos_reached"])
                ]
                cum = [f"{m / max(spec['cycles'], 1):.2f}" for m in spec["pos_matched"]]
                print(
                    f"[SPEC-POS] P(accept pos j | earlier ok), j=1..{args.speculative_k}: "
                    + " ".join(cond)
                )
                print(
                    f"[SPEC-POS] P(first j accepted), j=1..{args.speculative_k}: " + " ".join(cum)
                )
        else:
            text = greedy_generate(
                model, tokenizer, args.prompt, args.generate_tokens, device,
                temperature=args.temperature, top_p=args.top_p,
                max_context=cfg.seq_len,
            )
            if ddp_rank == 0:
                print(text)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        return
    total_steps = cfg.num_steps * cfg.grad_accum_steps
    optimizer.zero_grad(set_to_none=True)
    start_time = time.time()

    use_autocast = (
        device.type == "cuda" and torch.cuda.get_device_capability()[0] >= 8
    )
    peak_flops, precision_label = peak_training_flops(device)
    param_count = sum(p.numel() for p in model.parameters())
    tokens_per_step = cfg.batch_size * cfg.seq_len * cfg.grad_accum_steps * world_size
    start_opt_step = global_step // cfg.grad_accum_steps
    warmdown_start = int(cfg.num_steps * (1.0 - cfg.warmdown_ratio))
    ar_warmup_steps = int(cfg.ar_warmup_frac * cfg.num_steps)
    if ddp_rank == 0:
        kappa_start = 0.1 + 0.5 * global_step / max(total_steps, 1)
        launch_tokens = max(0, cfg.num_steps - start_opt_step) * tokens_per_step
        print(
            f"[CONFIG] steps {start_opt_step}->{cfg.num_steps} | "
            f"batch {cfg.batch_size}x{cfg.seq_len} x accum {cfg.grad_accum_steps} "
            f"x {world_size} gpu = {tokens_per_step:,} tok/step | "
            f"this launch: {launch_tokens / 1e6:.1f}M tokens"
        )
        print(
            f"[CONFIG] lr peak={cfg.lr:.1e} warmup={cfg.warmup_steps} "
            f"warmdown {warmdown_start}->{cfg.num_steps} "
            f"(cosine to {cfg.final_lr_frac:.0%})"
        )
        if cfg.loss_mix == "kappa":
            mix_text = f"kappa*diff+(1-kappa)*ar, kappa {kappa_start:.2f}->0.60"
        else:
            mix_text = f"ar + {cfg.alpha:g}*diff (fixed)"
        print(
            f"[CONFIG] loss: {mix_text} | diffusion pass off for the first "
            f"{ar_warmup_steps} steps (AR-only stage) | diff avg={cfg.diff_avg} "
            f"t={cfg.t_sampling} | padding {'masked' if cfg.mask_pad else 'in loss'}"
        )
        if cfg.diff_mode == "block":
            diff_text = (
                f"block-wise dual-stream, block={cfg.block_size}, one noise level per block"
            )
        else:
            diff_text = "legacy single span (one noised suffix per row)"
        print(
            f"[CONFIG] diffusion: {diff_text} | weight ramp 0->{cfg.alpha:g} over "
            f"{cfg.diff_ramp_steps} steps | acceptance val: k={cfg.val_draft_k} "
            f"on {cfg.val_draft_rows} rows"
        )
        print(
            f"[CONFIG] precision={precision_label} compile={cfg.compile_model} | "
            f"val every {cfg.eval_every} ({cfg.val_tokens:,} tok) "
            f"sample every {cfg.sample_every} save every {cfg.save_every} "
            f"log every {cfg.log_every}"
        )

    model.train()
    resume_doc_index = getattr(loader, "document_index", 0)
    batch_iterator = None if cfg.smoke_test else iter(loader)
    opt_step = start_opt_step
    last_log_global_step = global_step
    interval = {}                 # running sums of per-micro-batch metrics
    interval_micro = 0
    interval_diff_on = 0.0        # micro-batches that ran the diffusion pass
    gnorm_sum, gnorm_count, clip_count = 0.0, 0, 0
    real_tokens = 0.0             # non-pad tokens consumed by this rank, this launch
    paused_total = 0.0            # seconds spent in eval/sample/save (not training)
    paused_at_last_log = 0.0
    launch_start = time.time()
    data_info_printed = False
    lr_now = cfg.lr * lr_schedule(
        opt_step, cfg.warmup_steps, cfg.warmdown_ratio,
        cfg.final_lr_frac, max(1, cfg.num_steps), 1.0,
    )
    while opt_step < cfg.num_steps:
        if cfg.smoke_test:
            batch_with_inputs = torch.randint(
                5,
                vocab_size,
                (cfg.batch_size, cfg.seq_len + 1),
                device=device,
            )
            if pad_id is not None:
                # exercise the padding path: right-pad the last fifth of every row with BOS
                batch_with_inputs[:, -(cfg.seq_len // 5):] = pad_id
        else:
            try:
                batch_with_inputs, dataloader_state = next(batch_iterator)
            except StopIteration:
                batch_iterator = iter(loader)
                continue
            if not data_info_printed:
                data_info_printed = True
                data_tokens = getattr(loader, "num_train_tokens", 0)
                if ddp_rank == 0 and data_tokens:
                    planned = max(0, cfg.num_steps - start_opt_step) * tokens_per_step
                    print(
                        f"[CONFIG] data: {data_tokens / 1e6:.1f}M train tokens; this launch "
                        f"plans ~{planned / data_tokens:.2f} passes (padding included)"
                    )
                    if start_opt_step > 0:
                        print(
                            f"[CONFIG] data: loader position restored, continuing at "
                            f"story {resume_doc_index:,} of this rank's share"
                        )

        batch = batch_with_inputs[:, :-1]
        if batch.size(0) != cfg.batch_size:
            continue

        progress = global_step / max(total_steps, 1)
        kappa = 0.1 + 0.5 * progress
        diff_scale = 1.0
        if cfg.diff_ramp_steps > 0:
            since_on = global_step - ar_warmup_steps * cfg.grad_accum_steps
            diff_scale = min(1.0, max(0.0, (since_on + 1) / (cfg.diff_ramp_steps * cfg.grad_accum_steps)))
        with torch.amp.autocast(
            device_type=device.type,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            enabled=use_autocast,
        ):
            loss, metrics = joint_loss(
                model, batch, kappa, causal_mask, pad_id,
                mix=cfg.loss_mix, alpha=cfg.alpha, diff_avg=cfg.diff_avg,
                t_sampling=cfg.t_sampling,
                diffusion=(global_step // cfg.grad_accum_steps) >= ar_warmup_steps,
                mask_pad=cfg.mask_pad,
                diff_mode=cfg.diff_mode, block_size=cfg.block_size, diff_scale=diff_scale,
            )
            loss = loss / cfg.grad_accum_steps

        loss.backward()
        global_step += 1
        for key, value in metrics.items():
            interval[key] = interval.get(key, 0.0) + value
        interval_micro += 1
        interval_diff_on += metrics.get("diff_on", 1.0)
        real_tokens += batch.numel() * (1.0 - metrics.get("pad_frac", 0.0))

        if global_step % cfg.grad_accum_steps != 0:
            continue

        # One clip call gives the total norm, which doubles as the
        # non-finite check (a single sync, no per-parameter loop).
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(grad_norm):
            if ddp_rank == 0:
                print("[OPT] Skipping optimizer step because gradients are non-finite")
            optimizer.zero_grad(set_to_none=True)
            opt_step = global_step // cfg.grad_accum_steps
            continue
        grad_norm_value = float(grad_norm)
        gnorm_sum += grad_norm_value
        gnorm_count += 1
        clip_count += int(grad_norm_value > 1.0)
        lr_mult = lr_schedule(
            global_step // cfg.grad_accum_steps,
            cfg.warmup_steps,
            cfg.warmdown_ratio,
            cfg.final_lr_frac,
            max(1, cfg.num_steps),
            1.0,
        )
        lr_now = cfg.lr * lr_mult
        # FIX: scale each group's own base LR instead of overwriting all
        # groups with one value (which erased the per-group multipliers).
        for group in optimizer.param_groups:
            base_lr = group.setdefault("initial_lr", group["lr"])
            group["lr"] = base_lr * lr_mult
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        opt_step = global_step // cfg.grad_accum_steps
        if opt_step % cfg.log_every == 0:
            now = time.time()
            elapsed = max(now - start_time - (paused_total - paused_at_last_log), 1e-6)
            processed_micro_steps = global_step - last_log_global_step
            throughput = cfg.batch_size * cfg.seq_len * processed_micro_steps / elapsed
            if ddp_rank == 0:
                n = max(interval_micro, 1)
                avg = {k: v / n for k, v in interval.items()}
                diff_active = interval_diff_on > 0
                for dk in ("loss_diff", "diff_ce", "diff_acc", "mask_frac", "w_diff"):
                    # average the diffusion terms only over micro-batches that ran it
                    avg[dk] = interval.get(dk, 0.0) / max(interval_diff_on, 1.0)
                flops_per_second = 12 * param_count * throughput  # AR + diffusion passes
                mfu_text = (
                    f" mfu={100 * flops_per_second / peak_flops:.1f}%"
                    if peak_flops != float("inf") else ""
                )
                data_tokens = getattr(loader, "num_train_tokens", 0)
                data_text = (
                    f" data={real_tokens * world_size / data_tokens:.2f}ep"
                    if data_tokens else ""
                )
                train_time = now - launch_start - paused_total
                steps_done = max(opt_step - start_opt_step, 1)
                eta = (cfg.num_steps - opt_step) * train_time / steps_done
                diff_text = f"{avg['loss_diff']:.3f}" if diff_active else "off"
                line1 = (
                    f"[step={opt_step}/{cfg.num_steps}] "
                    f"loss={avg['loss']:.3f} ar={avg['loss_ar']:.3f} "
                    f"diff={diff_text} acc={avg['ar_acc']:.2%}"
                )
                if "ar_np" in avg:
                    if cfg.mask_pad:
                        line1 += f" | pad={avg['pad_frac']:.1%} (masked from loss)"
                    else:
                        line1 += (
                            f" | ar_np={avg['ar_np']:.3f} acc_np={avg['acc_np']:.2%} "
                            f"pad={avg['pad_frac']:.1%}"
                        )
                if diff_active:
                    line1 += (
                        f" | diff_ce={avg['diff_ce']:.3f} diff_acc={avg['diff_acc']:.2%} "
                        f"mask={avg['mask_frac']:.1%}"
                    )
                if diff_active:
                    share = avg["w_diff"] * avg["loss_diff"] / max(avg["loss"], 1e-9)
                    mix_now = (
                        f"mix=ar*{avg['w_ar']:.2f}+diff*{avg['w_diff']:.2f} "
                        f"diff_share={share:.0%}"
                    )
                else:
                    mix_now = "stage=AR-only"
                line2 = (
                    f"{'':>10}lr={lr_now:.2e} {mix_now} "
                    f"gnorm={gnorm_sum / max(gnorm_count, 1):.3f} "
                    f"clip={100 * clip_count / max(gnorm_count, 1):.0f}% | "
                    f"tok/s={throughput:.0f}{mfu_text} | "
                    f"tokens={opt_step * tokens_per_step / 1e6:.1f}M{data_text} | "
                    f"time={fmt_time(train_time)} eta={fmt_time(eta)}"
                )
                print(line1)
                print(line2)
            interval = {}
            interval_micro = 0
            interval_diff_on = 0.0
            gnorm_sum, gnorm_count, clip_count = 0.0, 0, 0
            start_time = time.time()
            paused_at_last_log = paused_total
            last_log_global_step = global_step

        if (
            ddp_rank == 0
            and not cfg.smoke_test
            and cfg.eval_every > 0
            and opt_step % cfg.eval_every == 0
        ):
            t0 = time.time()
            res = validation_report(unwrap_model(model))
            model.train()
            print(f"[VAL step={opt_step}] {format_validation(res)}")
            if opt_step >= ar_warmup_steps:
                d_res, a_res = diffusion_validation(unwrap_model(model))
                model.train()
                print(f"[VAL-DIFF step={opt_step}] {format_diffusion_validation(d_res)}")
                print(f"[VAL-DRAFT step={opt_step}] {format_drafting_validation(a_res)}")
            paused_total += time.time() - t0

        if (
            ddp_rank == 0
            and not cfg.smoke_test
            and cfg.sample_every > 0
            and opt_step % cfg.sample_every == 0
        ):
            t0 = time.time()
            # Fork the RNG so sampling never perturbs the training random stream.
            fork_devices = [torch.cuda.current_device()] if device.type == "cuda" else []
            with torch.random.fork_rng(devices=fork_devices):
                text = greedy_generate(
                    unwrap_model(model), tokenizer, cfg.sample_prompt,
                    cfg.sample_tokens, device,
                    temperature=args.temperature, top_p=args.top_p,
                    max_context=cfg.seq_len,
                )
            model.train()
            print(f"[SAMPLE step={opt_step}] " + text.replace("\n", " / "))
            paused_total += time.time() - t0

        if (
            ddp_rank == 0
            and cfg.core_every > 0
            and opt_step > 0
            and opt_step % cfg.core_every == 0
        ):
            model.eval()
            run_nanochat_core(
                model,
                tokenizer,
                device,
                nanochat_repo,
                cfg.core_max_per_task,
            )
            model.train()

        if ddp_rank == 0 and opt_step and opt_step % cfg.save_every == 0:
            save_t0 = time.time()
            path = os.path.join(cfg.save_dir, f"hbd_step_{opt_step}.pt")
            checkpoint = {
                "step": opt_step,
                "model_state_dict": unwrap_model(model).state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "config": cfg.__dict__,
                "dataloader_state": dataloader_state,
                "rng_state": {
                    "python": random.getstate(),
                    "torch": torch.get_rng_state(),
                    "numpy": np.random.get_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                },
            }
            atomic_torch_save(checkpoint, path)
            atomic_torch_save(
                checkpoint,
                os.path.join(cfg.save_dir, "hbd_optimized_latest.pt"),
            )
            print(f"[SAVE] {path}")
            paused_total += time.time() - save_t0

    if ddp_rank == 0:
        final_path = os.path.join(cfg.save_dir, "hbd_optimized_latest.pt")
        atomic_torch_save({
            "step": opt_step if "opt_step" in locals() else 0,
            "model_state_dict": unwrap_model(model).state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": cfg.__dict__,
            "dataloader_state": dataloader_state,
            "rng_state": {
                "python": random.getstate(),
                "torch": torch.get_rng_state(),
                "numpy": np.random.get_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        }, final_path)
        if cfg.smoke_test:
            smoke_eval = [
                torch.randint(
                    5, vocab_size,
                    (cfg.batch_size, cfg.seq_len + 1),
                    device=device,
                )
                for _ in range(4)
            ]
            res = evaluate_bpb_detailed(
                model, smoke_eval, device, cfg.eval_tokens
            )
        else:
            res = validation_report(model)
        bpb, bpb_note = headline_bpb(res, cfg.mask_pad)
        print(f"[METRIC] BPB={bpb:.4f}  ({bpb_note})")
        print(f"[METRIC] {format_validation(res)}")
        d_res, a_res = diffusion_validation(model, smoke_eval if cfg.smoke_test else None)
        print(f"[METRIC-DIFF] {format_diffusion_validation(d_res)}")
        print(f"[METRIC-DRAFT] {format_drafting_validation(a_res)}")
        print(f"[DONE] Saved {final_path}")


if __name__ == "__main__":
    main()
