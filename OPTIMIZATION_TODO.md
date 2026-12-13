# NanoChat Optimization Checklist

This file tracks remaining NanoChat-inspired optimizations for
`python/Hybrid_Block_Diffusion_Optimized.py`.

## Implemented

- MuonAdamW mixed optimizer
- Warmup plus cosine warmdown learning-rate schedule
- Multi-GPU DDP scaffolding
- BF16 CUDA execution
- Rotary embeddings
- RMSNorm
- Grouped-query attention support
- ReLU-squared MLP
- NanoChat tokenizer loading
- NanoChat ClimbMix data-loading fallback
- Padded vocabulary handling
- `torch.compile` support
- Rank-aware logging and checkpoint saving
- Checkpoint model/optimizer/config/RNG state
- Resume flag
- Streaming packed batch loader
- BOS-aligned best-fit sequence packing
- Dataloader state saved in checkpoints
- NanoChat parquet index, row-group index, epoch, and document resume fields
- Explicit optimization-step CLI control

## Remaining

- [x] Add Flash Attention 3 with an SDPA fallback
- [x] Add sliding-window attention patterns with full-context final layers
- [x] Replace fixed sequence materialization with BOS-aligned best-fit batching
- [x] Add streaming packed document batches without the 300-sequence limit
- [x] Add FP8 training for supported GPUs
- [x] Add meta-device model initialization
- [ ] Integrate MuonAdamW distributed communication and optimizer-state sharding
- [x] Add validation BPB evaluation
- [x] Add NanoChat-style CORE evaluation adapter
- [x] Add MFU and peak-FLOPS reporting
- [x] Add atomic checkpoint writes
- [x] Save and restore dataloader position
- [x] Save and restore parquet index, row-group index, and epoch
- [x] Keep master weights in FP32 where activation data uses BF16
- [x] Add tensor-core-friendly dimension rounding
- [x] Add residual stream scalar parameters
- [x] Add value embeddings / ResFormer-style value mixing
- [x] Add embedding smear and backout residual mechanisms
- [x] Add total-batch-size and gradient-accumulation auto-tuning
- [ ] Add fused/compiled stable training subgraphs
- [x] Add evaluation-only and greedy generation entry points
- [x] Add a smoke-test mode with no network/dataset dependency
- [x] Add Google Drive TinyStories text-cache support with download progress
- [x] Add tokenizer-fingerprinted, persistent TinyStories token-ID caching
- [x] Add a 20-30M-parameter default model using a functional tied output projection and shared value embeddings

## Implementation Order

1. Streaming and BOS-aligned batching
2. Exact dataloader/checkpoint resume state
3. FlashAttention/SDPA and sliding-window attention
4. Tensor-core dimensions and FP32 master weights
5. Meta-device initialization
6. Residual/value-embedding architecture features
7. Full distributed MuonAdamW communication
8. FP8 support
9. Validation BPB and CORE metrics
10. Smoke tests and generation/evaluation entry points

## Colab Smoke Test

```python
%cd /content/Hybrid-Block-Diffusion/python
!python Hybrid_Block_Diffusion_Optimized.py --smoke-test --num-steps 5 --batch-size 2 --seq-len 128 --log-every 1 --save-every 100
```

## Colab CPU Token Cache

With Drive mounted, run this once in a CPU runtime to persist token IDs:

```python
%cd /content/Hybrid-Block-Diffusion/python
!python Hybrid_Block_Diffusion_Optimized.py --nanochat-dir "" --device cpu --max-samples 100000 --dataset-cache-dir /content/drive/MyDrive/HBD-LM-Dataset --save-dir /content/drive/MyDrive/HBD-LM-Dataset/hbd_21m_249m_tokens_batch40 --prepare-token-cache
```

Then switch to a GPU runtime and run the training command with the same tokenizer, sample limit, dataset cache, and save directory. The loader will reuse the matching token-ID cache; a tokenizer or source-data change creates a different cache or rebuilds it.
