# BF16 Metadata Wall & Frozen-Code Post-Cast Trap — Standalone Reproducer

Apache-2.0, CPU-only, zero dependencies beyond `numpy` (`< 0.05 s` runtime).

## Quickstart
```bash
python3 repro_bf16_metadata_wall.py
python3 repro_bf16_metadata_wall.py --inspect-header <model_dir_or_safetensors>
```

## Captured Output (`repro_output_0pii.json`)

**1. Synthetic Repro — `BF16` vs `FP16` Metadata (`gs=64`, `1e5` activation spike, `+0 B` delta):**
```text
=== Part 1: BF16 Metadata Brick Wall (W2-W8, gs=64, 1e5 spike, +0 B vs BF16) ===
Bits | BF16 dB | FP16 dB | FP32 dB | wSSE Cut | +EffBits | dB_meta(FP16-BF16) | FP16(ovf/sub)
W2   |   34.72 |   34.97 |   34.97 |    5.57% | + 0.041b |                0 B | 0/0
W3   |   39.52 |   40.65 |   40.67 |   22.98% | + 0.188b |                0 B | 0/0
W4   |   42.98 |   46.77 |   46.89 |   58.24% | + 0.630b |                0 B | 0/0
W5   |   44.33 |   52.59 |   53.02 |   85.05% | + 1.371b |                0 B | 0/0
W6   |   44.79 |   57.72 |   59.00 |   94.91% | + 2.148b |                0 B | 0/0
W7   |   44.84 |   60.09 |   63.64 |   97.02% | + 2.534b |                0 B | 0/0
W8   |   45.79 |   61.25 |   67.05 |   97.16% | + 2.568b |                0 B | 0/0
```

**2. Synthetic Repro — Uniform Layer (`H = I`, 0 spikes, `gs=64`) Frozen-`q` Post-Cast Trap vs RTN:**
```text
=== Part 2: Uniform-Layer (H=I, 0 spikes, gs=64) Frozen-q Trap vs Honest RTN ===
Bits | Regime              | BF16 dB | FP16 dB | wSSE Cut | +EffBits | FP16(ovf/sub)
W6   | frozen_q_postcast   |   33.15 |   33.41 |    5.88% |  +0.044b | 0/0
W6   | honest_rtn_baseline |   33.41 |   33.42 |    0.18% |  +0.001b | 0/0
W8   | frozen_q_postcast   |   42.39 |   45.51 |   51.26% |  +0.518b | 0/0
W8   | honest_rtn_baseline |   45.43 |   45.58 |    3.38% |  +0.025b | 0/0
```

**3. Real Checkpoint Header Scan (zero tensor reads, 8-byte prefix + JSON only):**
```text
=== Part 3: Header Scan (qwen3-32b-mlx-4bit, 4 shards, 1607 tensors) ===
scales/biases dtypes: BF16=900, F16=0, F32=0, OTHER=0
Metadata size: 1.9070 GiB (vs 3.8139 GiB F32 -> 1.9070 GiB saved)
```
