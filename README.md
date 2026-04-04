# HBD-LM: Hybrid Block Diffusion Language Model

**A compact single-transformer hybrid that thinks in diffusion inside blocks and talks autoregressively.**

## Overview

HBD-LM jointly trains **autoregressive next-token prediction** with **masked diffusion** inside small token blocks using a structured **TiDAR-style hybrid attention mask** (causal on the prefix + bidirectional inside the block).

This enables parallel diffusion drafting within blocks followed by autoregressive verification.

Inspired by:
- [TiDAR: Think in Diffusion, Talk in Autoregression (2025)](https://arxiv.org/abs/2511.08923)
- [Block Diffusion (BD3-LM, ICLR 2025 Oral)](https://arxiv.org/abs/2503.09573)

## Example Generations

**Prompt:** Once upon a time, there was a little girl named Lily.  
**Output:**  
Once upon a time, there was a little girl named Lily. She loved to play with her toys and run around her room. One day, Lily's mom told her to clean up her toys...

**Prompt:** Tom had a red ball. One day he lost it in the  
**Output:**  
Tom had a red ball. One day he lost it in the air. He looked for it... He saw it in a tree...

**Prompt:** The big dog sat by the door and waited for  
**Output:**  
The big dog sat by the door and waited for a while. He saw a big tree...

*(Model checkpoint: Step 15,200 | Best AR Acc: 98.98% | Trained on TinyStories)*

## Key Features

- Joint AR + diffusion loss with dynamic weighting
- TiDAR-inspired hybrid attention masks
- Block-wise speculative drafting + AR verification
- Custom BPE tokenizer (vocab size: 16,384)

## Status

**Experimental** — Small-scale research project.

Contributions and feedback are welcome!

---

Built with PyTorch • Custom Tokenizer
