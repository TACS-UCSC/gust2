"""Summarize a JAX profiler trace (perfetto JSON) by kind of GPU kernel.

    python -m gust3tok.profile_summary TRACE_DIR [--top 15]

Reads every ``*.trace.json.gz`` / ``perfetto_trace.json.gz`` under TRACE_DIR, keeps the
events on GPU streams, and groups kernel time by category (matrix multiply by dtype,
convolution, attention, collective, copy, elementwise/reduction fusion), per GPU.
"""
from __future__ import annotations

import argparse
import collections
import glob
import gzip
import json
import os
import re

CATS = [
    ("collective", r"nccl|allreduce|all_reduce|all-reduce"),
    ("copy", r"memcpy|memset|Memcpy|Memset"),
    ("attention", r"flash|fmha|sdpa|attention|cudnn_generated_fort_native"),
    ("convolution", r"conv|fprop|dgrad|wgrad|implicit_gemm|implicit_convolve|cudnn_infer|cudnn_.*nhwc"),
    ("matmul", r"gemm|cutlass|nvjet|cublas|xmma|matmul|sm90_|sm100_|triton_dot|dot_"),
    ("fusion", r"fusion|loop_|input_|reduce|transpose|copy|convert|scatter|gather|select|broadcast"),
]


def dtype_of(name: str) -> str:
    n = name.lower()
    for tag, pat in (("bf16", r"bf16|bfloat16|e4m3|e5m2"), ("f16", r"f16|half|h884|h1688|hmma"),
                     ("tf32", r"tf32"), ("f32", r"f32|sgemm|float32|s1688|s884")):
        if re.search(pat, n):
            return tag
    return "?"


def load_events(path):
    with gzip.open(path, "rt") if path.endswith(".gz") else open(path) as f:
        d = json.load(f)
    return d["traceEvents"] if isinstance(d, dict) else d


def summarize(trace_dir, top=15):
    files = (glob.glob(os.path.join(trace_dir, "**", "*.trace.json.gz"), recursive=True)
             + glob.glob(os.path.join(trace_dir, "**", "perfetto_trace.json.gz"), recursive=True))
    if not files:
        raise SystemExit(f"no trace files under {trace_dir}")
    path = max(files, key=os.path.getmtime)
    ev = load_events(path)
    pname, tname = {}, {}
    for e in ev:
        if e.get("ph") == "M" and e.get("name") == "process_name":
            pname[e["pid"]] = e["args"].get("name", "")
        if e.get("ph") == "M" and e.get("name") == "thread_name":
            tname[(e["pid"], e.get("tid"))] = e["args"].get("name", "")
    gpu_pids = {p for p, n in pname.items() if re.search(r"GPU|gpu|/device:", n)}
    by_cat = collections.Counter()
    by_mm_dtype = collections.Counter()
    by_name = collections.Counter()
    per_gpu = collections.Counter()
    for e in ev:
        if e.get("ph") != "X" or e.get("pid") not in gpu_pids:
            continue
        tn = tname.get((e["pid"], e.get("tid")), "")
        if re.search(r"XLA Ops|XLA Modules|Steps|TraceMe", tn):     # annotation lanes, not kernels
            continue
        name, dur = e.get("name", ""), float(e.get("dur", 0))
        cat = next((c for c, pat in CATS if re.search(pat, name, re.I)), "other")
        by_cat[cat] += dur
        by_name[(cat, name[:90])] += dur
        per_gpu[pname[e["pid"]]] += dur
        if cat in ("matmul", "convolution", "attention"):
            by_mm_dtype[(cat, dtype_of(name))] += dur
    tot = sum(by_cat.values()) or 1.0
    print(f"trace: {path}")
    print(f"GPU kernel time per device (ms): " +
          ", ".join(f"{k.split('/')[-1]}: {v / 1e3:.0f}" for k, v in sorted(per_gpu.items())))
    print("\nby category (all devices):")
    for c, v in by_cat.most_common():
        print(f"  {c:12s} {100 * v / tot:5.1f}%")
    print("\nmatmul / convolution / attention by dtype (from kernel names; '?' = not in the name):")
    for (c, dt), v in sorted(by_mm_dtype.items(), key=lambda kv: -kv[1]):
        print(f"  {c:12s} {dt:5s} {100 * v / tot:5.1f}%")
    print(f"\ntop {top} kernels:")
    for (c, n), v in by_name.most_common(top):
        print(f"  {100 * v / tot:5.1f}%  [{c}] {n}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_dir")
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()
    summarize(a.trace_dir, a.top)


if __name__ == "__main__":
    main()
