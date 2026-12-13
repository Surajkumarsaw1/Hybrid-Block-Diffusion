# ==============================================================================
# 0. Colab Setup & Dependencies
# ==============================================================================
import os
import datetime
import json
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt

try:
    from IPython.display import clear_output, display
    IS_NOTEBOOK = True
except ImportError:
    IS_NOTEBOOK = False

try:
    from datasets import load_dataset
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors, normalizers
except ImportError:
    print("Installing required libraries: datasets and tokenizers...")
    os.system('pip install datasets tokenizers')
    from datasets import load_dataset
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders, processors, normalizers

try:
    import ftfy
except ImportError:
    print("Installing ftfy for Mojibake/Unicode repair...")
    os.system('pip install ftfy')
    import ftfy

import unicodedata
import re

try:
    from google.colab import drive
    drive.mount('/content/drive')
    BASE_SAVE_DIR = '/content/drive/MyDrive/HCD_LM_Checkpoints'
    os.makedirs(BASE_SAVE_DIR, exist_ok=True)
    print(f"Base checkpoint directory set to: {BASE_SAVE_DIR}")
except ImportError:
    print("Not running in Colab. Saving to current directory.")
    BASE_SAVE_DIR = '.'

# ==============================================================================
# 1. Configuration — auto-detected per hardware tier
# ==============================================================================
class Config:
    # ── Model architecture (identical across all tiers) ──────────────────────
    epochs        = 3
    lr            = 5e-4
    warmup_steps  = 1000
    vocab_size    = 16384

    d_model       = 384
    n_heads       = 6
    n_layers      = 6
    d_ff          = 1536
    dropout       = 0.1

    block_size    = 4
    diff_steps    = 30        # 20→30: 50% more steps in peak-curvature region
    temperature   = 0.7
    top_p         = 0.9

    base_save_dir = BASE_SAVE_DIR
    use_tf32      = True
    compile_model = False   # None = auto-detect per hardware tier; True/False to override
    log_every     = 100
    save_every    = 100
    # How many stories to fetch on first run. None = full ~2.8M dataset
    # (streams fine after caching but takes ~2 hrs to clean on first pass).
    # 500_000 finishes in ~15 min and gives good vocabulary coverage.
    # Set to None manually once the 500k cache exists and you want the full run.
    max_samples   = 10_000

    # ── Hardware-dependent fields (set by detect_hardware below) ─────────────
    device           = 'cpu'
    batch_size       = 2
    seq_len          = 128
    stride           = 64
    grad_accum_steps = 4
    num_workers      = 0
    pin_memory       = False
    use_amp          = False
    hw_tier          = 'cpu'


def detect_hardware(cfg: Config) -> Config:
    """
    Probe the available hardware and write the appropriate batch/seq/AMP
    settings directly onto cfg.  Three tiers:

      T4 / ≥12 GB VRAM  — full Colab settings, batch=16 seq=512
      GTX 1650 Ti / 4 GB — conservative settings, batch=2 seq=256
      CPU / no CUDA      — minimal settings for smoke-testing

    The model architecture (d_model, n_layers, …) is unchanged across tiers —
    only the data-loading and AMP knobs differ.  grad_accum_steps is scaled
    so the effective batch (batch * grad_accum) stays ~64 on every tier.

    Note: batch_size is halved vs. the old split-batch design because
    joint_loss now runs two full-batch forward passes (AR + diffusion)
    instead of one pass over each half.  grad_accum_steps is doubled to
    keep the effective batch identical.
    """
    if not torch.cuda.is_available():
        cfg.device      = 'cpu'
        cfg.hw_tier     = 'cpu'
        # CPU: tiny batch, short sequences, no AMP (no Tensor Cores)
        cfg.batch_size       = 1
        cfg.seq_len          = 128
        cfg.stride           = 64
        cfg.grad_accum_steps = 8      # effective batch = 8
        cfg.num_workers      = 0      # avoid fork overhead on CPU
        cfg.pin_memory       = False
        cfg.use_amp          = False
        print("[HW] CPU detected — using minimal config (batch=1, seq=128).")
        return cfg

    cfg.device = 'cuda'
    gpu_name   = torch.cuda.get_device_name(0)
    vram_mb    = torch.cuda.get_device_properties(0).total_memory // (1024 ** 2)

    # T4 has exactly 15109 MB; also catches A100 (40 GB), V100 (16 GB), etc.
    # Any GPU with ≥12 GB gets the full T4 profile.
    if 'T4' in gpu_name or vram_mb >= 12000:
        cfg.hw_tier          = 't4'
        cfg.batch_size       = 32     # doubled from 16; targets ~9 GB on 15 GB T4
        cfg.seq_len          = 512
        cfg.stride           = 256
        cfg.grad_accum_steps = 2      # halved from 4; effective batch stays 64
        cfg.num_workers      = 2
        cfg.pin_memory       = True
        cfg.use_amp          = True
        cfg.compile_model    = True   # torch.compile gives ~15-30% speedup on T4
        # TF32 is a T4/Ampere+ feature; harmless to set on other CUDA GPUs.
        print(f"[HW] {gpu_name} ({vram_mb} MB) — T4/large-GPU config "
              f"(batch=32, seq=512, fp16 AMP, compiled).")

    # GTX 1650 Ti: 4 GB GDDR6.  Also covers other 4–8 GB consumer cards.
    # seq=256 keeps the T² attention matrix small; batch=2 keeps activations
    # well under 3.5 GB even at backward peak.  grad_accum=16 restores the
    # effective batch to 32.
    elif vram_mb >= 3000:
        cfg.hw_tier          = '1650ti'
        cfg.batch_size       = 2      # halved from 4; two full-batch passes
        cfg.seq_len          = 256
        cfg.stride           = 128
        cfg.grad_accum_steps = 16     # doubled from 8; effective batch = 32
        cfg.num_workers      = 1
        cfg.pin_memory       = True
        cfg.use_amp          = True
        print(f"[HW] {gpu_name} ({vram_mb} MB) — 4 GB config "
              f"(batch=2, seq=256, fp16 AMP, grad_accum=16).")

    else:
        # Very small GPU (< 3 GB): fall back to CPU-like settings but keep
        # CUDA for the forward pass speed.
        cfg.hw_tier          = 'small_gpu'
        cfg.batch_size       = 1      # halved from 2; two full-batch passes
        cfg.seq_len          = 128
        cfg.stride           = 64
        cfg.grad_accum_steps = 8      # doubled from 4; effective batch = 8
        cfg.num_workers      = 0
        cfg.pin_memory       = False
        cfg.use_amp          = True   # AMP still helps even on tiny GPUs
        print(f"[HW] {gpu_name} ({vram_mb} MB) — small-GPU fallback "
              f"(batch=1, seq=128, fp16 AMP).")

    return cfg


args = detect_hardware(Config())

# ==============================================================================
# 1.5 Activation Stats — tracks BOTH negative pre-activations AND zero outputs
# ==============================================================================
ACTIVATION_STATS = {
    'neg_preact':     0,   # how many linear pre-activations are negative
    'zero_output':    0,   # how many FF outputs are effectively zero (abs < 1e-6)
    'total_elements': 1,   # shared denominator for both ratios
}

# ==============================================================================
# 1.6 Live Plotter Utility
# ==============================================================================
class LivePlotter:
    def __init__(self):
        self.steps        = []
        self.losses       = []
        self.ema_losses   = []
        self.ar_losses    = []
        self.diff_losses  = []
        self.accs         = []
        self.lrs          = []
        self.vrams        = []
        self.grad_norms   = []
        self.throughputs  = []
        # Two separate series for the activation panel
        self.neg_preacts  = []   # % of pre-activations that are negative
        self.zero_outputs = []   # % of FF outputs that are ~zero
        self.ema_loss     = None

        plt.style.use('dark_background')
        self.fig, self.axs = plt.subplots(2, 4, figsize=(20, 8))
        self.fig.suptitle('HCD-LM Training Telemetry', fontsize=16, color='cyan')
        if IS_NOTEBOOK:
            plt.ion()

    def update(self, step, loss, ar_loss, diff_loss, acc, lr, vram,
               grad_norm, throughput, neg_preact_pct, zero_output_pct):
        self.steps.append(step)
        self.losses.append(loss)
        self.ar_losses.append(ar_loss)
        self.diff_losses.append(diff_loss)
        self.accs.append(acc * 100)
        self.lrs.append(lr)
        self.vrams.append(vram)
        self.grad_norms.append(grad_norm)
        self.throughputs.append(throughput)
        self.neg_preacts.append(neg_preact_pct * 100)
        self.zero_outputs.append(zero_output_pct * 100)

        self.ema_loss = loss if self.ema_loss is None else 0.9 * self.ema_loss + 0.1 * loss
        self.ema_losses.append(self.ema_loss)

        if not IS_NOTEBOOK:
            return

        for ax in self.axs.flat:
            ax.clear()

        self.axs[0, 0].plot(self.steps, self.losses,     label='Raw Loss', color='gray', alpha=0.5)
        self.axs[0, 0].plot(self.steps, self.ema_losses, label='EMA Loss', color='cyan', linewidth=2)
        self.axs[0, 0].set_title('Total Joint Loss')
        self.axs[0, 0].legend(loc='upper right')
        self.axs[0, 0].grid(True, alpha=0.2)

        self.axs[0, 1].plot(self.steps, self.ar_losses,   label='AR Loss',       color='magenta')
        self.axs[0, 1].plot(self.steps, self.diff_losses, label='Diffusion Loss', color='chartreuse')
        self.axs[0, 1].set_title('Loss Components')
        self.axs[0, 1].legend(loc='upper right')
        self.axs[0, 1].grid(True, alpha=0.2)

        self.axs[0, 2].plot(self.steps, self.vrams, color='#ff9900')
        self.axs[0, 2].set_title('VRAM Usage (MB)')
        self.axs[0, 2].grid(True, alpha=0.2)
        if max(self.vrams + [0]) > 13000:
            self.axs[0, 2].axhline(y=13000, color='red', linestyle='--', alpha=0.5, label='13GB Warn')
            self.axs[0, 2].legend(loc='lower right')
        elif max(self.vrams + [0]) > 3200:
            self.axs[0, 2].axhline(y=3200, color='red', linestyle='--', alpha=0.5, label='3.2GB Warn')
            self.axs[0, 2].legend(loc='lower right')

        self.axs[0, 3].plot(self.steps, self.grad_norms, color='#ff3366')
        self.axs[0, 3].set_title('Gradient Norm (L2)')
        self.axs[0, 3].grid(True, alpha=0.2)

        self.axs[1, 0].plot(self.steps, self.accs, label='AR Accuracy (%)', color='yellow')
        self.axs[1, 0].set_title('Autoregressive Accuracy')
        self.axs[1, 0].set_ylim(bottom=0)
        self.axs[1, 0].legend(loc='lower right')
        self.axs[1, 0].grid(True, alpha=0.2)

        self.axs[1, 1].plot(self.steps, self.lrs, label='Learning Rate', color='white')
        self.axs[1, 1].set_title('LR Schedule (Warmup + Cosine)')
        self.axs[1, 1].set_yscale('log')
        self.axs[1, 1].legend(loc='upper right')
        self.axs[1, 1].grid(True, alpha=0.2)

        self.axs[1, 2].plot(self.steps, self.throughputs, color='#00ff99')
        self.axs[1, 2].set_title('Throughput (Tok/Sec)')
        self.axs[1, 2].grid(True, alpha=0.2)

        # CHANGE: panel [1,3] now plots BOTH activation metrics on the same axes
        # neg_preact  = distributional property (expected ~40–60%, healthy reference)
        # zero_output = true dead neuron signal (healthy 10–30%, alarm >50%)
        ax = self.axs[1, 3]
        ax.plot(self.steps, self.neg_preacts,  label='Negative pre-act (%)', color='#cc66ff', alpha=0.7)
        ax.plot(self.steps, self.zero_outputs, label='Zero output (%)',      color='#ff6666', linewidth=2)
        ax.axhline(y=50, color='red',    linestyle='--', alpha=0.4, linewidth=0.8)  # alarm threshold
        ax.axhline(y=30, color='yellow', linestyle='--', alpha=0.3, linewidth=0.8)  # upper healthy
        ax.axhline(y=10, color='green',  linestyle='--', alpha=0.3, linewidth=0.8)  # lower healthy
        ax.set_title('Activation Health')
        ax.set_ylim(0, 100)
        ax.legend(loc='upper right', fontsize=7)
        ax.grid(True, alpha=0.2)

        plt.tight_layout()
        clear_output(wait=True)
        display(self.fig)

# ==============================================================================
# 2. Tokenizer & Dataset Prep
# ==============================================================================
def get_or_train_tokenizer(dataset_texts, vocab_size, save_path=None):
    if save_path is None:
        save_path = os.path.join(BASE_SAVE_DIR, f'bpe_{vocab_size}.json')

    if os.path.exists(save_path):
        print(f"Loading existing tokenizer from {save_path}")
        tok = Tokenizer.from_file(save_path)
        real_vocab = tok.get_vocab_size()
        stale = (real_vocab != vocab_size)
        if not stale:
            for st in ["[UNK]", "[MASK]", "[PAD]", "[BOS]", "[EOS]"]:
                tid = tok.token_to_id(st)
                if tid is None or tid >= 5:
                    stale = True
                    break
        if not stale:
            if tok.normalizer is None:
                stale = True
                print("Cached tokenizer stale: missing NFC normalizer.")
            tok_json = json.loads(tok.to_str())
            decoder_cfg = tok_json.get("decoder", {})
            # if decoder_cfg.get("add_prefix_space", True):
            #     stale = True
            #     print("Cached tokenizer stale: decoder has add_prefix_space=True.")
        if stale:
            print(f"Cached tokenizer stale (vocab={real_vocab}, expected={vocab_size}). Retraining...")
            os.remove(save_path)
        else:
            print(f"Tokenizer OK: vocab={real_vocab}, special tokens + normalizer + decoder verified.")
            return tok

    print(f"Training Custom BPE Tokenizer with vocab_size={vocab_size}...")

    special_tokens = ["[UNK]", "[MASK]", "[PAD]", "[BOS]", "[EOS]"]

    tokenizer = Tokenizer(models.BPE(
        unk_token="[UNK]",
        fuse_unk=True,
        byte_fallback=True,
    ))

    tokenizer.normalizer = normalizers.NFC()
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel(add_prefix_space=False)

    bos_id = 3
    eos_id = 4
    tokenizer.post_processor = processors.TemplateProcessing(
        single="[BOS] $A [EOS]",
        pair="[BOS] $A [EOS] [BOS] $B [EOS]",
        special_tokens=[("[BOS]", bos_id), ("[EOS]", eos_id)],
    )

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=special_tokens,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        min_frequency=2,
        show_progress=True,
    )

    def batch_iterator(batch_sz=5000):
        for i in range(0, len(dataset_texts), batch_sz):
            yield dataset_texts[i:i + batch_sz]

    tokenizer.train_from_iterator(batch_iterator(), trainer=trainer)

    for st in special_tokens:
        tid = tokenizer.token_to_id(st)
        assert tid is not None, f"Special token {st} missing after training!"
        assert tid < 5,         f"Special token {st} has unexpected id={tid} (expected <5)"

    tokenizer.save(save_path)
    print(f"Tokenizer saved → {save_path}  (vocab={tokenizer.get_vocab_size()})")
    return tokenizer


# ==============================================================================
# 2a. Text Cleaning — ASCII-only, Mojibake-free
# ==============================================================================
_UNICODE_REPLACEMENTS = {
    "\u2018": "'", "\u2019": "'",
    "\u201c": '"', "\u201d": '"',
    "\u2032": "'", "\u2033": '"',
    "\u2014": "--", "\u2013": "-",
    "\u2012": "-",
    "\u2026": "...",
    "\u00a0": " ",
    "\u202f": " ",
    "\u2009": " ",
    "\u2008": " ",
    "\u00ad": "",
    "\u200b": "",
    "\u200c": "",
    "\u200d": "",
    "\ufeff": "",
    "\u2022": "-", "\u2023": "-", "\u2043": "-",
    "\u2010": "-",
    "\u2011": "-",
}

_REPLACEMENT_TABLE = str.maketrans(_UNICODE_REPLACEMENTS)
_WS_RE = re.compile(r'[ \t]+')
_NL_RE = re.compile(r'\n{3,}')


def clean_text(text: str) -> str:
    text = ftfy.fix_text(text)
    text = unicodedata.normalize("NFKC", text)
    text = text.translate(_REPLACEMENT_TABLE)
    text = text.encode("ascii", errors="ignore").decode("ascii")
    text = _WS_RE.sub(' ', text)
    text = _NL_RE.sub('\n\n', text)
    text = text.strip()
    return text


# CHANGE 1: max_samples=None — use the full TinyStories dataset (~2.8M stories).
# The streaming loop terminates naturally when the dataset is exhausted.
def fetch_tinystories(max_samples=None):
    import sys
    label = f"{max_samples:,}" if max_samples is not None else "all (~2.8M)"
    print(f"Streaming dataset (target: {label} stories) — this may take several minutes...")
    print("Progress prints every 10,000 stories. Do NOT interrupt.", flush=True)
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    texts = []
    skipped = 0
    for item in ds:
        raw = item['text']
        cleaned = clean_text(raw)
        if len(cleaned) < 20:
            skipped += 1
            continue
        texts.append(cleaned)
        n = len(texts)
        if n % 10_000 == 0:
            if max_samples is not None:
                pct = f"  ({100*n//max_samples}%)"
            else:
                pct = ""
            print(f"  fetched {n:>8,} stories  skipped={skipped:,}{pct}", flush=True)
        if max_samples is not None and n >= max_samples:
            break
    print(f"Done. {len(texts):,} stories fetched, {skipped:,} skipped.", flush=True)
    return texts


def get_or_fetch_tinystories(max_samples=None):
    CLEAN_VERSION = 2
    label = str(max_samples) if max_samples is not None else "full"
    cache_path = os.path.join(BASE_SAVE_DIR, f'tinystories_{label}_v{CLEAN_VERSION}.json')
    if os.path.exists(cache_path):
        size_mb = os.path.getsize(cache_path) / 1024**2
        print(f"Loading cached dataset from {cache_path} ({size_mb:.0f} MB) ...", flush=True)
        t0 = time.time()
        with open(cache_path, 'r', encoding='utf-8') as f:
            texts = json.load(f)
        print(f"Loaded {len(texts):,} stories in {time.time()-t0:.1f}s.", flush=True)
        return texts
    texts = fetch_tinystories(max_samples)
    print(f"Saving {len(texts):,} stories to Drive cache: {cache_path} ...", flush=True)
    with open(cache_path, 'w', encoding='ascii') as f:
        json.dump(texts, f)
    print("Cache saved.", flush=True)
    return texts


class TokenDataset(Dataset):
    def __init__(self, tokens, seq_len: int, stride: int = None):
        # Accept a pre-built tensor (zero-copy view) or a list (convert once).
        if isinstance(tokens, torch.Tensor):
            self.tokens = tokens.long()
        else:
            self.tokens = torch.tensor(tokens, dtype=torch.long)
        self.seq_len = seq_len
        self.stride  = stride if stride is not None else seq_len

    def __len__(self):
        if len(self.tokens) < self.seq_len:
            return 0
        return (len(self.tokens) - self.seq_len) // self.stride + 1

    def __getitem__(self, idx):
        start = idx * self.stride
        return self.tokens[start: start + self.seq_len]

# ==============================================================================
# 3. Noise Schedules & Masks
# ==============================================================================
def alpha_square(t: torch.Tensor) -> torch.Tensor:
    return 1.0 - (t ** 2)

def alpha_new(t: torch.Tensor) -> torch.Tensor:
    return torch.cos((math.pi / 2.0) * (t ** 0.73)) ** 0.74

def alpha_cosine(t: torch.Tensor) -> torch.Tensor:
    return torch.cos((math.pi / 2.0) * t) ** 2


def corrupt(x0: torch.Tensor, t: torch.Tensor, mask_id: int, alpha_fn) -> torch.Tensor:
    alpha = alpha_fn(t)[:, None]
    keep  = torch.bernoulli(alpha.expand_as(x0.float())).bool()
    return torch.where(keep, x0, torch.full_like(x0, mask_id))


def make_tidar_mask(seq_len: int, prefix_len: int, device) -> torch.Tensor:
    mask = torch.full((seq_len, seq_len), float('-inf'), device=device)
    p = prefix_len
    mask[:p, :p] = torch.tril(torch.zeros(p, p, device=device))
    mask[p:, :p] = 0.0
    mask[p:, p:] = 0.0
    return mask


def make_causal_mask(seq_len: int, device) -> torch.Tensor:
    return torch.triu(torch.full((seq_len, seq_len), float('-inf'), device=device), diagonal=1)


def make_causal_block_mask(seq_len: int, prefix_len: int, device) -> torch.Tensor:
    mask = torch.full((seq_len, seq_len), float('-inf'), device=device)
    p = prefix_len
    mask[:p, :p] = torch.tril(torch.zeros(p, p, device=device))
    mask[p:, :p] = 0.0
    K = seq_len - prefix_len
    mask[p:, p:] = torch.tril(torch.zeros(K, K, device=device))
    return mask

# ==============================================================================
# 4. Model Architecture
# ==============================================================================
class CachedMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
        self.n_heads = n_heads
        self.d_head  = d_model // n_heads
        self.scale   = self.d_head ** -0.5
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x, attn_mask, past_kv=None):
        B, T, D = x.shape
        split = lambda t: t.view(B, -1, self.n_heads, self.d_head).transpose(1, 2)
        Q = split(self.W_q(x))
        K = split(self.W_k(x))
        V = split(self.W_v(x))

        if past_kv is not None:
            K = torch.cat([past_kv[0], K], dim=2)
            V = torch.cat([past_kv[1], V], dim=2)

        if attn_mask is not None:
            sdpa_mask = attn_mask
            if sdpa_mask.dim() == 2:
                # (T, T) → (1, 1, T, T): shared across batch and heads
                sdpa_mask = sdpa_mask.unsqueeze(0).unsqueeze(0)
            elif sdpa_mask.dim() == 3:
                # (B, T, T) → (B, 1, T, T): per-example mask, broadcast over heads
                sdpa_mask = sdpa_mask.unsqueeze(1)
        else:
            sdpa_mask = None

        if hasattr(F, 'scaled_dot_product_attention'):
            out = F.scaled_dot_product_attention(Q, K, V, attn_mask=sdpa_mask)
        else:
            scores = torch.einsum('bhid,bhjd->bhij', Q, K) * self.scale
            if sdpa_mask is not None:
                scores = scores + sdpa_mask
            weights = F.softmax(scores, dim=-1)
            out = torch.einsum('bhij,bhjd->bhid', weights, V)

        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.W_o(out), (K, V)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.attn = CachedMultiHeadAttention(d_model, n_heads)
        self.ff   = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.ln1  = nn.LayerNorm(d_model)
        self.ln2  = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    @torch._dynamo.disable
    def _gather_activation_stats(self, pre_act: torch.Tensor, post_act: torch.Tensor):
        """Accumulate activation health stats.

        Decorated with @torch._dynamo.disable so this method is never traced
        by torch.compile.  Without this, every forward pass changes the Python
        int values inside ACTIVATION_STATS, which Dynamo bakes in as constants
        and then recompiles when they change — hitting recompile_limit=8 within
        the first batch and stalling training entirely.
        """
        with torch.no_grad():
            ACTIVATION_STATS['neg_preact']     += (pre_act  <  0   ).sum().item()
            ACTIVATION_STATS['zero_output']    += (post_act.abs() < 1e-6).sum().item()
            ACTIVATION_STATS['total_elements'] += pre_act.numel()

    def forward(self, x, attn_mask, past_kv=None):
        a, new_kv = self.attn(self.ln1(x), attn_mask, past_kv)
        x = x + self.drop(a)

        # Normalise once, reuse for both the FF computation and the stat tracking.
        normed   = self.ln2(x)
        pre_act  = self.ff[0](normed)      # linear pre-activation (before GELU)
        post_act = self.ff[1](pre_act)     # GELU output
        ff_out   = self.ff[2](post_act)    # final linear projection

        # Stat collection is in a @dynamo.disable method — never recompiles.
        # neg_preact  — inputs to GELU that are negative (expected ~40–60%).
        # zero_output — GELU outputs ~zero (true dead-neuron signal; healthy 10–30%).
        self._gather_activation_stats(pre_act.detach(), post_act.detach())

        x = x + self.drop(ff_out)
        return x, new_kv


class HybridCopulaLM(nn.Module):
    def __init__(self, vocab_size: int, max_seq_len: int, d_model: int,
                 n_heads: int, n_layers: int, d_ff: int, dropout: float):
        super().__init__()
        self.mask_id    = 1
        self.vocab_size = vocab_size
        self._pos_embed_size = max_seq_len + 512
        self.embed      = nn.Embedding(vocab_size, d_model)
        self.pos_embed  = nn.Embedding(self._pos_embed_size, d_model)
        self.drop       = nn.Dropout(dropout)
        self.blocks     = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
        )
        self.ln_f    = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def count_params(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, x, attn_mask, past_kvs=None):
        B, T = x.shape
        past_len = 0
        if past_kvs is not None and past_kvs[0] is not None:
            past_len = past_kvs[0][0].size(2)

        pos = torch.arange(past_len, past_len + T, device=x.device)

        if pos[-1] >= self._pos_embed_size:
            raise ValueError(
                f"Position index {pos[-1].item()} exceeds pos_embed size {self._pos_embed_size}. "
                "Increase max_seq_len or reduce prompt+generation length."
            )

        h = self.drop(self.embed(x) + self.pos_embed(pos))
        new_kvs = []
        for i, block in enumerate(self.blocks):
            pkv = past_kvs[i] if past_kvs is not None else None
            h, kv = block(h, attn_mask, pkv)
            new_kvs.append(kv)
        return self.lm_head(self.ln_f(h)), new_kvs

# ==============================================================================
# 5. Loss & Speculative Generation
# ==============================================================================
def ar_loss(logits, targets, pad_id: int = 2):
    flat_logits  = logits[:, :-1].contiguous().view(-1, logits.size(-1))
    flat_targets = targets[:, 1:].contiguous().view(-1)

    loss = F.cross_entropy(flat_logits, flat_targets, ignore_index=pad_id)

    non_pad = flat_targets != pad_id
    correct = (flat_logits.argmax(dim=-1) == flat_targets) & non_pad
    acc     = correct.float().sum() / non_pad.float().sum().clamp(min=1)

    return loss, {'ar_acc': acc.item(), 'ar_bpt': (loss / math.log(2)).item()}


def diffusion_loss(logits, x0, x_t, t, mask_id, alpha_fn):
    B, L, V = logits.shape
    is_masked = (x_t == mask_id)
    if not is_masked.any():
        return logits.sum() * 0.0, {'diff_loss_raw': 0.0}

    # compute cross entropy in float32 to prevent fp16 overflow
    ce = F.cross_entropy(
        logits.reshape(-1, V).float(), x0.reshape(-1), reduction='none'
    ).view(B, L)

    # calculate CT-NELBO weight using finite difference for the derivative
    eps = 1e-5
    alpha_t = alpha_fn(t)
    alpha_t_eps = alpha_fn((t + eps).clamp(max=1.0))
    alpha_prime = (alpha_t_eps - alpha_t) / eps

    # w_t = |alpha'_t| / (1 - alpha_t)
    weight = (torch.abs(alpha_prime) / (1.0 - alpha_t).clamp(min=1e-6))
    weight = weight.unsqueeze(1).float()

    weighted = ce * is_masked.float() * weight
    total_loss = weighted.sum() / is_masked.float().sum().clamp(min=1)

    return total_loss, {'diff_loss_raw': total_loss.item()}


def joint_loss(model, x0, kappa, t_override, alpha_fn, causal_mask=None):
    B, L = x0.shape
    device  = x0.device
    metrics = {}

    # ── AR pass: full batch, causal mask ────────────────────────────────────
    # causal_mask is pre-built once per run and passed in to avoid a fresh
    # (L, L) GPU allocation on every forward pass.
    if causal_mask is None:
        causal_mask = make_causal_mask(L, device)
    ar_logits, _ = model(x0, causal_mask)
    l_ar, ar_metrics = ar_loss(ar_logits, x0)
    metrics.update(ar_metrics)
    # Free the (B, L, vocab_size) logit tensor immediately — it's no longer
    # needed and would otherwise sit in VRAM throughout the diff forward pass.
    del ar_logits

    # ── Diffusion pass: full batch, per-example prefix length ───────────────
    t = (torch.full((B,), t_override, device=device)
         if t_override is not None
         else torch.empty(B, device=device).uniform_(0.05, 0.95))

    # Sample a distinct p_len for every example in the batch.
    p_lens = torch.randint(L // 4, 3 * L // 4, (B,)).tolist()

    # Vectorized corruption — one bernoulli call over the full (B, L) tensor
    # instead of B sequential per-example kernel launches.
    # Steps:
    #   1. Corrupt every position in the batch at once.
    #   2. Build a boolean prefix mask so prefix positions are never corrupted
    #      (they stay clean regardless of the bernoulli draw).
    x0_detached = x0.detach()
    x_t_full    = corrupt(x0_detached, t, model.mask_id, alpha_fn)  # (B, L)
    # prefix mask: True where position < p_len for that example → keep clean
    positions   = torch.arange(L, device=device).unsqueeze(0)       # (1, L)
    p_lens_t    = torch.tensor(p_lens, device=device).unsqueeze(1)  # (B, 1)
    prefix_mask = positions < p_lens_t                               # (B, L)
    x_t         = torch.where(prefix_mask, x0_detached, x_t_full)

    # Build the (B, L, L) TiDAR mask with fully vectorized comparisons — zero
    # Python-level loops, zero sequential GPU kernel launches.
    #
    # For each example i with prefix length p_lens[i]:
    #   • prefix rows (row < p):  causal within prefix (upper-tri = -inf),
    #                             cannot see block tokens (cols >= p = -inf).
    #   • block  rows (row >= p): fully bidirectional (all 0.0).
    pos      = torch.arange(L, device=device)
    p_lens_t = torch.tensor(p_lens, device=device)  # (B,)
    row      = pos[None, :, None]                    # (1, L, 1) — query position
    col      = pos[None, None, :]                    # (1, 1, L) — key position
    p_t      = p_lens_t[:, None, None]              # (B, 1, 1) — per-example prefix len

    in_prefix_row = row < p_t    # (B, L, 1) — query is inside the prefix
    in_prefix_col = col < p_t    # (B, 1, L) — key   is inside the prefix
    upper_tri     = col > row    # (1, L, L) — strict upper triangle

    tidar = torch.zeros(B, L, L, device=device)
    # Prefix rows, prefix cols, upper triangle → causal mask
    tidar.masked_fill_(in_prefix_row & in_prefix_col & upper_tri, float('-inf'))
    # Prefix rows looking at block cols → always blocked
    tidar.masked_fill_(in_prefix_row & ~in_prefix_col,            float('-inf'))

    diff_logits, _ = model(x_t, tidar)
    del tidar  # (B, L, L) mask no longer needed after forward pass

    # Compute diffusion loss per-example and average.
    # Accumulate into a list then stack so the computation graph stays intact
    # (initialising with torch.tensor(0.0) would create a leaf with no grad).
    # Compute diffusion loss per-example and average.
    # Running sum instead of list+stack: torch.stack holds all B sub-graphs in
    # memory at once; adding each l_i into a scalar accumulator lets earlier
    # graph fragments be freed as we go, cutting peak memory by ~(B-1)/B.
    l_diff_sum        = None   # stays None until the first real loss term
    diff_loss_raw_sum = 0.0
    for i, p in enumerate(p_lens):
        block_clean_i = x0[i, p:].unsqueeze(0)
        block_t_i     = x_t[i, p:].unsqueeze(0)
        logits_i      = diff_logits[i, p:, :].unsqueeze(0)
        l_i, _        = diffusion_loss(
            logits_i, block_clean_i, block_t_i,
            t[i].unsqueeze(0), model.mask_id, alpha_fn
        )
        l_diff_sum         = l_i if l_diff_sum is None else l_diff_sum + l_i
        diff_loss_raw_sum += l_i.item()
    del diff_logits  # (B, L, vocab_size) no longer needed after slicing
    l_diff = l_diff_sum / B
    metrics['diff_loss_raw'] = diff_loss_raw_sum / B

    loss = kappa * l_diff + (1 - kappa) * l_ar
    metrics.update({
        'loss_total': loss.item(),
        'loss_ar':   l_ar.item(),
        'loss_diff': l_diff.item(),
    })
    return loss, metrics


def speculative_verify(draft_tokens: torch.Tensor,
                       p_ar: torch.Tensor,
                       p_diff: torch.Tensor):
    K        = draft_tokens.size(0)
    verified = draft_tokens.clone()
    n_accepted = 0
    for i in range(K):
        xi          = draft_tokens[i].item()
        accept_prob = min(1.0, p_ar[i, xi].item() / (p_diff[i, xi].item() + 1e-9))
        if torch.rand(1).item() <= accept_prob:
            n_accepted += 1
        else:
            residual = (p_ar[i] - p_diff[i]).clamp(min=0.0)
            s        = residual.sum()
            residual = residual / s if s > 1e-9 else p_ar[i]
            verified[i] = torch.multinomial(residual, 1).squeeze()
            break
    return verified[: n_accepted + 1], n_accepted


@torch.no_grad()
def generate(model, tokenizer, prompt_str, max_new=100, block_size=4,
             diff_steps=20, temperature=0.7, top_p=0.9):
    model.eval()
    device   = next(model.parameters()).device
    alpha_fn = alpha_cosine
    mask_id  = model.mask_id

    COPULA_THRESHOLD  = 4
    FORCE_REVEAL_STEP = COPULA_THRESHOLD + 1

    eos_id = tokenizer.token_to_id("[EOS]")

    encoded = tokenizer.encode(prompt_str).ids
    if encoded and encoded[-1] == eos_id:
        encoded = encoded[:-1]
    generated = torch.tensor([encoded], dtype=torch.long, device=device)

    plen          = generated.size(1)
    prefix_logits, prefix_kvs = model(generated, make_causal_mask(plen, device))
    prefix_kvs    = [(k.detach(), v.detach()) for k, v in prefix_kvs]
    last_prefix_logit = prefix_logits[:, -1:, :].detach()

    seq_len   = plen + block_size
    tm_draft  = make_tidar_mask(seq_len, plen, device)[plen:, :]
    cm_draft  = make_causal_mask(seq_len, device)[plen:, :]
    cbm_draft = make_causal_block_mask(seq_len, plen, device)[plen:, :]

    tokens_generated = 0
    while tokens_generated < max_new:
        draft = torch.full((1, block_size), mask_id, device=device)
        last_bidi_probs = None

        for step in range(diff_steps, 0, -1):
            is_masked = (draft[0] == mask_id)
            is_copula = (step <= COPULA_THRESHOLD)

            bidi_logits, _ = model(draft, tm_draft, past_kvs=prefix_kvs)

            if is_copula:
                causal_diff_logits, _ = model(draft, cbm_draft, past_kvs=prefix_kvs)
                ar_logits_raw,      _ = model(draft, cm_draft,  past_kvs=prefix_kvs)
                ar_logits_shifted = torch.cat(
                    [last_prefix_logit, ar_logits_raw[:, :-1, :]], dim=1)
                T          = max(temperature, 1e-6)
                log_bidi   = F.log_softmax(bidi_logits        / T, dim=-1)
                log_causal = F.log_softmax(causal_diff_logits / T, dim=-1)
                log_ar     = F.log_softmax(ar_logits_shifted  / T, dim=-1)
                log_block  = log_ar + log_bidi - log_causal
                log_block  = log_block - torch.logsumexp(log_block, dim=-1, keepdim=True)
                probs      = torch.exp(log_block.clamp(min=-20, max=0))
            else:
                probs = F.softmax(bidi_logits / max(temperature, 1e-6), dim=-1)

            # never sample [MASK] itself during unmasking
            probs[:, :, mask_id] = 0.0
            probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)

            if top_p < 1.0:
                sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
                cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
                remove = cumulative_probs > top_p
                remove[..., 1:] = remove[..., :-1].clone()
                remove[..., 0]  = False
                indices_to_remove = torch.zeros_like(probs, dtype=torch.bool).scatter_(
                    -1, sorted_indices, remove)
                probs = probs.masked_fill(indices_to_remove, 0.0)

            probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            last_bidi_probs = probs

            t_now  = step / diff_steps
            t_next = (step - 1) / diff_steps
            alpha_now  = alpha_fn(torch.tensor([t_now])).item()
            alpha_next = alpha_fn(torch.tensor([t_next])).item()
            frac       = (alpha_next - alpha_now) / max(1.0 - alpha_now, 1e-6)
            n_masked   = is_masked.sum().item()
            n_reveal   = round(frac * n_masked)
            if step == FORCE_REVEAL_STEP:
                n_reveal = n_masked

            if n_reveal > 0 and is_masked.any():
                conf, preds = probs.max(dim=-1)
                gumbel_noise = -torch.log(-torch.log(torch.rand_like(conf).clamp(min=1e-5)))
                noisy_conf   = conf + temperature * (step / diff_steps) * gumbel_noise
                noisy_conf[0, ~is_masked] = -1.0
                _, top_idx = noisy_conf.topk(min(n_reveal, n_masked), dim=1)
                draft.scatter_(1, top_idx, preds.gather(1, top_idx))

        ar_block, _ = model(draft, cm_draft, past_kvs=prefix_kvs)
        aligned_ar_logits = torch.cat([last_prefix_logit, ar_block[:, :-1, :]], dim=1)
        ar_probs    = F.softmax(aligned_ar_logits / max(temperature, 1e-6), dim=-1)
        diff_probs  = last_bidi_probs if last_bidi_probs is not None else ar_probs
        verified, _ = speculative_verify(draft[0], ar_probs[0], diff_probs[0])

        new_tokens = verified.unsqueeze(0)
        generated  = torch.cat([generated, new_tokens], dim=1)
        tokens_generated += new_tokens.size(1)

        if eos_id in new_tokens[0].tolist():
            break

        new_plen = generated.size(1)
        prefix_logits, prefix_kvs = model(generated, make_causal_mask(new_plen, device))
        prefix_kvs = [(k.detach(), v.detach()) for k, v in prefix_kvs]
        last_prefix_logit = prefix_logits[:, -1:, :].detach()

        seq_len   = new_plen + block_size
        tm_draft  = make_tidar_mask(seq_len, new_plen, device)[new_plen:, :]
        cm_draft  = make_causal_mask(seq_len, device)[new_plen:, :]
        cbm_draft = make_causal_block_mask(seq_len, new_plen, device)[new_plen:, :]
        plen      = new_plen

    return tokenizer.decode(generated[0].tolist(), skip_special_tokens=True)

# ==============================================================================
# 6. Main Loop
# ==============================================================================
def main(args):
    print(f"Device: {args.device}")

    if args.use_tf32 and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(f"[HW] Active tier : {args.hw_tier} | "
          f"batch={args.batch_size}  seq={args.seq_len}  "
          f"grad_accum={args.grad_accum_steps}  "
          f"eff_batch={args.batch_size * args.grad_accum_steps}  "
          f"AMP={args.use_amp}")

    dataset_texts = get_or_fetch_tinystories(max_samples=args.max_samples)
    tokenizer     = get_or_train_tokenizer(dataset_texts, args.vocab_size)

    args.mask_id = tokenizer.token_to_id("[MASK]")
    args.pad_id  = tokenizer.token_to_id("[PAD]")
    if args.mask_id is None or args.mask_id >= args.vocab_size:
        raise ValueError(
            f"[MASK] token id={args.mask_id} is invalid for vocab_size={args.vocab_size}. "
            "Delete the cached tokenizer file and re-run to retrain it."
        )

    tokens_cache = os.path.join(BASE_SAVE_DIR, f'encoded_tokens_v{args.vocab_size}.pt')
    if os.path.exists(tokens_cache):
        print(f"Loading cached encoded tokens from {tokens_cache} ...")
        encoded_tensor = torch.load(tokens_cache, weights_only=True)
        tok_max = int(encoded_tensor.max().item())
        if tok_max >= args.vocab_size:
            print(f"Cached token ids stale (max id {tok_max} >= vocab_size {args.vocab_size}). Re-encoding...")
            os.remove(tokens_cache)
            encoded_tensor = None
    else:
        encoded_tensor = None

    if encoded_tensor is None:
        print("Encoding corpus...")
        encoded_tokens = []
        for text in dataset_texts:
            encoded_tokens.extend(tokenizer.encode(text).ids)
        encoded_tensor = torch.tensor(encoded_tokens, dtype=torch.long)
        del encoded_tokens  # free the Python list immediately
        print(f"Saving encoded tokens to Drive cache: {tokens_cache} ...")
        torch.save(encoded_tensor, tokens_cache)

    # dataset_texts is no longer needed — free before the DataLoader is built.
    del dataset_texts

    # Zero-copy tensor slice — no list conversion or extra allocation.
    split = int(0.95 * len(encoded_tensor))
    train_dl = DataLoader(
        TokenDataset(encoded_tensor[:split], args.seq_len, stride=args.stride),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        persistent_workers=(args.num_workers > 0),
    )
    del encoded_tensor  # TokenDataset holds the slice; full tensor no longer needed

    model = HybridCopulaLM(
        args.vocab_size, args.seq_len, args.d_model, args.n_heads,
        args.n_layers, args.d_ff, args.dropout
    ).to(args.device)
    model.mask_id = args.mask_id

    # Build the causal mask once — seq_len and device are fixed for the run.
    # Reusing this avoids a fresh (seq_len, seq_len) GPU allocation every step.
    causal_mask = make_causal_mask(args.seq_len, args.device)

    param_count = model.count_params()
    print(f"Model parameters: {param_count:,} ({param_count/1e6:.1f}M)")

    if args.compile_model and hasattr(torch, 'compile'):
        print("Compiling model with torch.compile...")
        model = torch.compile(model)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=0.01,
        fused=torch.cuda.is_available()
    )

    scaler_device = args.device if torch.cuda.is_available() else 'cpu'
    scaler   = torch.amp.GradScaler(scaler_device, enabled=args.use_amp)
    autocast = torch.amp.autocast

    total_steps = len(train_dl) * args.epochs

    def lr_lambda(current_step):
        if current_step < args.warmup_steps:
            return float(current_step) / float(max(1, args.warmup_steps))
        progress = (float(current_step - args.warmup_steps) /
                    float(max(1, total_steps - args.warmup_steps)))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    start_step    = 0
    best_ar_acc   = 0.0
    active_save_dir = None

    if os.path.exists(args.base_save_dir):
        run_dirs = sorted(
            [os.path.join(args.base_save_dir, d)
             for d in os.listdir(args.base_save_dir)
             if os.path.isdir(os.path.join(args.base_save_dir, d))],
            key=os.path.getmtime, reverse=True
        )
        for d in run_dirs:
            if os.path.isfile(os.path.join(d, 'hcd_lm_latest.pt')):
                active_save_dir = d
                break

    if active_save_dir:
        print(f"\n[!] Found existing run at {active_save_dir}. Resuming...")
        ckpt = torch.load(
            os.path.join(active_save_dir, 'hcd_lm_latest.pt'),
            map_location=args.device, weights_only=True
        )
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        if 'scaler_state_dict' in ckpt and args.use_amp:
            scaler.load_state_dict(ckpt['scaler_state_dict'])
        start_step  = ckpt.get('step', 0)   # global_step at save time; skip up to here
        best_ar_acc = ckpt.get('best_ar_acc', 0.0)
        print(f"    Resumed from step {start_step}, best_ar_acc={best_ar_acc:.2%}")
    else:
        timestamp       = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        active_save_dir = os.path.join(args.base_save_dir, f"run_{timestamp}")
        os.makedirs(active_save_dir, exist_ok=True)
        print(f"\n[!] Starting fresh run. Checkpoints: {active_save_dir}")

    log_path = os.path.join(active_save_dir, 'training_telemetry.jsonl')
    plotter  = LivePlotter()

    print(f"\n--- Starting Training ({total_steps} steps, "
          f"grad_accum={args.grad_accum_steps}) ---")
    model.train()

    # Reset both activation stat counters at the start of every run.
    ACTIVATION_STATS['neg_preact']     = 0
    ACTIVATION_STATS['zero_output']    = 0
    ACTIVATION_STATS['total_elements'] = 1

    optimizer.zero_grad()
    accum_loss    = 0.0
    accum_metrics = {}
    accum_steps_in_window = 0  # counts optimizer steps since last log
    avg_metrics   = {}         # last computed window average, used for best-acc check

    # On resume, skip directly to the right epoch/batch instead of iterating
    # through start_step batches one-by-one (which prefetches and discards them).
    steps_per_epoch = len(train_dl)
    start_epoch     = start_step // steps_per_epoch
    start_batch     = start_step % steps_per_epoch

    global_step = start_step
    t0 = time.time()  # start timing here; reset after every optimizer step

    for epoch in range(start_epoch, args.epochs):
        for batch_idx, batch in enumerate(train_dl):
            if epoch == start_epoch and batch_idx < start_batch:
                continue  # skip already-seen batches in the first resumed epoch

            batch = batch.to(args.device, non_blocking=True)

            progress = global_step / max(total_steps, 1)
            if progress < 0.30:
                current_alpha_fn = alpha_square
                phase_name       = "Foundation (Square)"
            elif progress < 0.70:
                current_alpha_fn = alpha_new
                phase_name       = "Refinement (New)"
            else:
                current_alpha_fn = alpha_cosine
                phase_name       = "Mastery (Cosine)"

            dynamic_kappa = 0.1 + 0.5 * progress   # 0.10 → 0.60 over training
            t_val         = torch.empty(1).uniform_(0.05, 0.95).item()

            with autocast(args.device, enabled=args.use_amp, dtype=torch.float16):
                loss, metrics = joint_loss(
                    model, batch, kappa=dynamic_kappa,
                    t_override=t_val, alpha_fn=current_alpha_fn,
                    causal_mask=causal_mask,
                )
                loss = loss / args.grad_accum_steps

            scaler.scale(loss).backward()
            # Accumulate the *undivided* loss so display needs no rescaling:
            #   total_loss_display = accum_loss / n  (clean, no multiply-back).
            accum_loss += loss.item() * args.grad_accum_steps
            for k, v in metrics.items():
                accum_metrics[k] = accum_metrics.get(k, 0.0) + v

            global_step += 1
            is_update_step = (global_step % args.grad_accum_steps == 0)
            if not is_update_step:
                continue

            scaler.unscale_(optimizer)
            grad_norm = nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()

            accum_steps_in_window += 1
            elapsed  = time.time() - t0   # covers all grad_accum_steps micro-batches
            t0       = time.time()         # reset for the next optimizer step window
            opt_step = global_step // args.grad_accum_steps

            if opt_step % args.log_every == 0:
                # Compute window average only when needed for logging/best-acc check.
                n = max(1, accum_steps_in_window)
                avg_metrics = {k: v / n for k, v in accum_metrics.items()}
                current_lr = scheduler.get_last_lr()[0]
                vram       = (torch.cuda.max_memory_allocated() / (1024 ** 2)
                              if torch.cuda.is_available() else 0)
                # elapsed covers the full grad_accum_steps window, so just
                # divide total tokens in that window by the wall-clock time.
                throughput = (args.batch_size * args.seq_len * args.grad_accum_steps
                              / max(elapsed, 1e-6))

                total_el = max(1, ACTIVATION_STATS['total_elements'])
                neg_preact_pct  = ACTIVATION_STATS['neg_preact']  / total_el
                zero_output_pct = ACTIVATION_STATS['zero_output'] / total_el

                # recover true mean loss over the window
                total_loss_display = accum_loss / n

                plotter.update(
                    opt_step, total_loss_display,
                    avg_metrics.get('loss_ar', 0.0),
                    avg_metrics.get('loss_diff', 0.0),
                    avg_metrics.get('ar_acc', 0.0),
                    current_lr, vram, grad_norm, throughput,
                    neg_preact_pct, zero_output_pct,
                )

                print(
                    f"[E{epoch+1}/{args.epochs}][{phase_name}] S{opt_step:4d} | "
                    f"Loss: {total_loss_display:.3f} | "
                    f"AR Acc: {avg_metrics.get('ar_acc', 0):.2%} | "
                    f"NegPre: {neg_preact_pct:.1%} | "
                    f"ZeroOut: {zero_output_pct:.1%} | "
                    f"VRAM: {vram:.0f}MB | "
                    f"Tok/s: {throughput:.0f}"
                )

                log_row = {
                    'step': opt_step, 'epoch': epoch + 1,
                    'phase': phase_name, 'lr': current_lr,
                    'vram_mb': vram, 'total_grad_norm': grad_norm,
                    'throughput': throughput,
                    'neg_preact_pct':  neg_preact_pct,
                    'zero_output_pct': zero_output_pct,
                    **avg_metrics
                }
                with open(log_path, 'a') as f:
                    f.write(json.dumps(log_row) + '\n')

                # Save best-acc checkpoint while avg_metrics is in scope.
                if avg_metrics.get('ar_acc', 0.0) > best_ar_acc:
                    best_ar_acc = avg_metrics['ar_acc']
                    torch.save(
                        {'step': global_step, 'model_state_dict': model.state_dict(),
                         'best_ar_acc': best_ar_acc},
                        os.path.join(active_save_dir, 'hcd_lm_best_acc.pt')
                    )

                # Reset all window accumulators
                accum_loss            = 0.0
                accum_metrics         = {}
                accum_steps_in_window = 0
                ACTIVATION_STATS['neg_preact']     = 0
                ACTIVATION_STATS['zero_output']    = 0
                ACTIVATION_STATS['total_elements'] = 1
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()

            if opt_step > 0 and opt_step % args.save_every == 0:
                # Serialize once into latest.pt, then hard-link a timestamped
                # copy — no extra I/O cost, just a second directory entry.
                # On Google Drive (FUSE), each torch.save is a full upload;
                # halving saves cuts checkpoint overhead by ~50%.
                ckpt = {
                    'step': global_step,
                    'model_state_dict':     model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'scaler_state_dict':    scaler.state_dict(),
                    'best_ar_acc':          best_ar_acc,
                }
                latest_path = os.path.join(active_save_dir, 'hcd_lm_latest.pt')
                torch.save(ckpt, latest_path)
                ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                ts_path = os.path.join(
                    active_save_dir, f'hcd_lm_{epoch}_{opt_step}_{ts}.pt')
                try:
                    os.link(latest_path, ts_path)   # free hard-link on local FS
                except OSError:
                    import shutil
                    shutil.copy2(latest_path, ts_path)  # fallback for Drive/FUSE

    print("Training complete! Saved to:", active_save_dir)


if __name__ == '__main__':
    main(args)