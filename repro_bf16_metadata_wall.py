#!/usr/bin/env python3
# Copyright 2026
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
#
# Standalone CPU-only reproducer (zero dependencies beyond NumPy):
#   1. W2-W8 BF16 Metadata Brick Wall under a 1e5 activation spike (0 extra bytes).
#   2. Uniform-layer (H=I) Frozen-Code Post-Cast Trap vs. Honest RTN (W6, W8).
#   3. Zero-load safetensors header inspector (--inspect-header).
import argparse
import json
import math
import os
import struct
import time
import numpy as np

GS = 64
FP16_MIN_NORM, BF16_MIN_NORM = 2.0 ** -14, 2.0 ** -126


def cast_bf16_rne(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 float32 -> bfloat16 round-to-nearest-even in NumPy."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32)
    is_sp = (u & np.uint32(0x7F800000)) == np.uint32(0x7F800000)
    is_nan = is_sp & ((u & np.uint32(0x007FFFFF)) != np.uint32(0))
    lsb = (u >> np.uint32(16)) & np.uint32(1)
    rnd = (u + np.uint32(0x7FFF) + lsb) & np.uint32(0xFFFF0000)
    nan_v = (u & np.uint32(0xFFFF0000)) | np.uint32(0x00400000)
    return np.where(is_sp, np.where(is_nan, nan_v, u & np.uint32(0xFFFF0000)), rnd).view(np.float32)


def cast_fp16_rne(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 float32 -> binary16 round-to-nearest-even."""
    return np.asarray(x, dtype=np.float32).astype(np.float16).astype(np.float32)


def edge_counts(raw: np.ndarray, cast: np.ndarray, min_norm: float) -> dict:
    fin, ac = np.isfinite(raw), np.abs(cast)
    return {
        "overflow": int(np.sum(fin & ~np.isfinite(cast))),
        "subnormal": int(np.sum(np.isfinite(cast) & (ac > 0.0) & (ac < min_norm))),
        "underflow": int(np.sum(fin & (np.abs(raw) > 0.0) & (ac == 0.0))),
    }


def fit_weighted_affine(wg: np.ndarray, hg: np.ndarray, bits: int, n_iter: int = 4):
    """Iterative Hessian-weighted affine LSQ (scale, bias) + integer code fit."""
    qmax = float((1 << bits) - 1)
    wmin, wmax = wg.min(axis=1, keepdims=True), wg.max(axis=1, keepdims=True)
    s, b = np.maximum((wmax - wmin) / qmax, 1e-12), wmin.copy()
    sh, swh = hg.sum(axis=1, keepdims=True), (hg * wg).sum(axis=1, keepdims=True)
    for _ in range(n_iter):
        q = np.clip(np.round((wg - b) / s), 0.0, qmax)
        sq, sq2 = (hg * q).sum(axis=1, keepdims=True), (hg * q * q).sum(axis=1, keepdims=True)
        swq = (hg * wg * q).sum(axis=1, keepdims=True)
        det = sq2 * sh - sq * sq
        s = np.maximum(np.where(det > 1e-18, (swq * sh - sq * swh) / det, s), 1e-12)
        b = np.where(det > 1e-18, (sq2 * swh - sq * swq) / det, b)
    return s.astype(np.float32), b.astype(np.float32), np.clip(np.round((wg - b) / s), 0.0, qmax)


def eval_meta(wg, hg, s, b, q_fp32, bits: int, mode: str, freeze_q: bool):
    qmax = float((1 << bits) - 1)
    if mode == "bf16":
        sc, bc, mn = cast_bf16_rne(s), cast_bf16_rne(b), BF16_MIN_NORM
    elif mode == "fp16":
        sc, bc, mn = cast_fp16_rne(s), cast_fp16_rne(b), FP16_MIN_NORM
    else:
        sc, bc, mn = s, b, 0.0
    es, eb = edge_counts(s, sc, mn), edge_counts(b, bc, mn)
    q = q_fp32 if freeze_q else np.clip(np.round((wg - bc) / sc), 0.0, qmax)
    wsse = float(np.sum(hg * (wg - (sc * q + bc)) ** 2, dtype=np.float64))
    sig = float(np.sum(hg * wg ** 2, dtype=np.float64))
    return wsse, 10.0 * math.log10(sig / max(wsse, 1e-30)), {k: es[k] + eb[k] for k in es}


def run_part1(seed: int = 42, n_rows: int = 256, n_cols: int = 256) -> dict:
    """Part 1: W2-W8 BF16 Metadata Brick Wall with a single 1e5 activation spike."""
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.02, size=(n_rows, n_cols)).astype(np.float32)
    h_col = np.ones(n_cols, dtype=np.float32)
    h_col[0] = 1.0e5
    wg = w.reshape(-1, GS)
    hg = np.broadcast_to(h_col, w.shape).reshape(-1, GS).copy()
    rows = []
    for bits in range(2, 9):
        s, b, q_fp32 = fit_weighted_affine(wg, hg, bits)
        sse_bf, sqnr_bf, ed_bf = eval_meta(wg, hg, s, b, q_fp32, bits, "bf16", False)
        sse_fp, sqnr_fp, ed_fp = eval_meta(wg, hg, s, b, q_fp32, bits, "fp16", False)
        _, sqnr_32, _ = eval_meta(wg, hg, s, b, q_fp32, bits, "fp32", False)
        rows.append({
            "bits": bits, "sqnr_bf16_db": round(sqnr_bf, 3), "sqnr_fp16_db": round(sqnr_fp, 3),
            "sqnr_fp32_db": round(sqnr_32, 3),
            "wsse_reduction_pct": round((1.0 - sse_fp / sse_bf) * 100.0, 2),
            "eff_bits_recovered": round(0.5 * math.log2(sse_bf / sse_fp), 3),
            "extra_bytes_vs_bf16": 0, "bytes_saved_vs_fp32_per_grp": 4,
            "fp16_edges": ed_fp, "bf16_edges": ed_bf,
        })
    return {"shape": [n_rows, n_cols], "gs": GS, "spike": 1e5, "rows": rows}


def run_part2(seed: int = 42, n_rows: int = 512, n_cols: int = 256) -> dict:
    """Part 2: Uniform-layer (H=I, zero spikes) Frozen-Code Post-Cast Trap vs Honest RTN."""
    rng = np.random.default_rng(seed + 1)
    wg = rng.normal(0.0, 0.02, size=(n_rows, n_cols)).astype(np.float32).reshape(-1, GS)
    hg = np.ones_like(wg, dtype=np.float32)
    rows = []
    for bits in (6, 8):
        qmax = float((1 << bits) - 1)
        wmin, wmax = wg.min(axis=1, keepdims=True), wg.max(axis=1, keepdims=True)
        s = np.maximum((wmax - wmin) / qmax, 1e-12).astype(np.float32)
        b = wmin.astype(np.float32)
        q_fp32 = np.clip(np.round((wg - b) / s), 0.0, qmax)
        for regime, freeze_q in (("frozen_q_postcast", True), ("honest_rtn_baseline", False)):
            sse_bf, sqnr_bf, _ = eval_meta(wg, hg, s, b, q_fp32, bits, "bf16", freeze_q)
            sse_fp, sqnr_fp, ed_fp = eval_meta(wg, hg, s, b, q_fp32, bits, "fp16", freeze_q)
            rows.append({
                "bits": bits, "regime": regime,
                "sqnr_bf16_db": round(sqnr_bf, 3), "sqnr_fp16_db": round(sqnr_fp, 3),
                "wsse_reduction_pct": round((1.0 - sse_fp / sse_bf) * 100.0, 2),
                "eff_bits_recovered": round(0.5 * math.log2(sse_bf / sse_fp), 3),
                "fp16_edges": ed_fp,
            })
    return {"shape": [n_rows, n_cols], "gs": GS, "hessian": "I (zero spikes)", "rows": rows}


def inspect_safetensors_headers(target: str) -> dict:
    """Part 3: Pure stdlib JSON header scan of *.scales / *.biases (zero tensor reads)."""
    files = sorted(os.path.join(target, f) for f in os.listdir(target) if f.endswith(".safetensors")) if os.path.isdir(target) else [target]
    if not files:
        raise FileNotFoundError(f"No .safetensors files in {os.path.basename(target)}")
    counts = {"BF16": 0, "F16": 0, "F32": 0, "OTHER": 0}
    elems = {"BF16": 0, "F16": 0, "F32": 0, "OTHER": 0}
    bytes_actual, bytes_f32, total_tensors = 0, 0, 0
    bpe = {"BF16": 2, "F16": 2, "F32": 4, "I8": 1, "U8": 1, "F64": 8}
    for path in files:
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            total_tensors += 1
            if not (name.endswith(".scales") or name.endswith(".biases")):
                continue
            dt, n_el = meta.get("dtype", "OTHER"), math.prod(meta["shape"])
            key = dt if dt in ("BF16", "F16", "F32") else "OTHER"
            counts[key] += 1
            elems[key] += n_el
            bytes_actual += n_el * bpe.get(dt, 4)
            bytes_f32 += n_el * 4
    gib = 1024 ** 3
    return {
        "target_name": os.path.basename(os.path.abspath(target)), "shards": len(files),
        "total_tensors": total_tensors, "meta_counts": counts, "meta_elems": elems,
        "meta_gib_actual": round(bytes_actual / gib, 4),
        "meta_gib_if_f32": round(bytes_f32 / gib, 4),
        "gib_saved_vs_f32": round((bytes_f32 - bytes_actual) / gib, 4),
    }


def main():
    ap = argparse.ArgumentParser(description="BF16 Metadata Wall & Frozen-q Trap Reproducer")
    ap.add_argument("--inspect-header", default=None, help="Safetensors file or model dir")
    ap.add_argument("--json-out", default=None, help="Optional JSON output path")
    args = ap.parse_args()
    t0 = time.perf_counter()
    p1, p2 = run_part1(), run_part2()
    print("=== Part 1: BF16 Metadata Brick Wall (W2-W8, gs=64, 1e5 spike, +0 B vs BF16) ===")
    print("Bits | BF16 dB | FP16 dB | FP32 dB | wSSE Cut | +EffBits | dB_meta(FP16-BF16) | FP16(ovf/sub)")
    for r in p1["rows"]:
        ed = r["fp16_edges"]
        print(f"W{r['bits']}   | {r['sqnr_bf16_db']:7.2f} | {r['sqnr_fp16_db']:7.2f} | {r['sqnr_fp32_db']:7.2f} | "
              f"{r['wsse_reduction_pct']:7.2f}% | +{r['eff_bits_recovered']:6.3f}b | "
              f"{r['extra_bytes_vs_bf16']:16d} B | {ed['overflow']}/{ed['subnormal']}")
    print("\n=== Part 2: Uniform-Layer (H=I, 0 spikes, gs=64) Frozen-q Trap vs Honest RTN ===")
    print("Bits | Regime              | BF16 dB | FP16 dB | wSSE Cut | +EffBits | FP16(ovf/sub)")
    for r in p2["rows"]:
        ed = r["fp16_edges"]
        print(f"W{r['bits']}   | {r['regime']:19s} | {r['sqnr_bf16_db']:7.2f} | {r['sqnr_fp16_db']:7.2f} | "
              f"{r['wsse_reduction_pct']:7.2f}% | {r['eff_bits_recovered']:+7.3f}b | {ed['overflow']}/{ed['subnormal']}")
    out = {"part1_brick_wall": p1, "part2_frozen_q_trap": p2}
    if args.inspect_header:
        p3 = inspect_safetensors_headers(args.inspect_header)
        out["part3_header_scan"] = p3
        c = p3["meta_counts"]
        print(f"\n=== Part 3: Header Scan ({p3['target_name']}, {p3['shards']} shards, {p3['total_tensors']} tensors) ===")
        print(f"scales/biases dtypes: BF16={c['BF16']}, F16={c['F16']}, F32={c['F32']}, OTHER={c['OTHER']}")
        print(f"Metadata size: {p3['meta_gib_actual']:.4f} GiB (vs {p3['meta_gib_if_f32']:.4f} GiB F32 -> {p3['gib_saved_vs_f32']:.4f} GiB saved)")
    out["elapsed_s"] = round(time.perf_counter() - t0, 3)
    print(f"\nCompleted on CPU in {out['elapsed_s']:.3f}s")
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()
