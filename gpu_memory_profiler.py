"""
gpu-memory-profiler

Breaks down GPU memory usage into:
- weights
- KV-cache
- activations
- framework overhead

Models:
- gpt2
- gpt2-medium
"""

import gc
import json
import math
import os
from datetime import UTC, datetime

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs("plots", exist_ok=True)

MODELS = ["gpt2", "gpt2-medium"]
PROMPT_LENS = [128, 512, 960]
BATCH_SIZES = [1, 2, 4, 8, 16]
DTYPE = torch.float16

NATURAL_TEXT = (
    "In a long technical discussion, researchers analyze language models, "
    "attention patterns, memory behavior, token generation, and inference efficiency. "
    "They compare latency, throughput, cache policies, and routing effects across "
    "different workloads while carefully measuring the contribution of each token "
    "position to the final output distribution. "
)


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def load_model(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None and tokenizer.eos_token:
        tokenizer.pad_token = tokenizer.eos_token

    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=DTYPE)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=DTYPE)

    model.eval().to(DEVICE)
    return tokenizer, model


def build_ids(tokenizer, prompt_len, batch_size):
    chunk = tokenizer(
        NATURAL_TEXT,
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids[0]
    parts = []
    total = 0
    while total < prompt_len:
        parts.append(chunk)
        total += chunk.numel()
    ids = torch.cat(parts)[:prompt_len].unsqueeze(0)
    ids = ids.repeat(batch_size, 1)
    return ids.to(DEVICE)


def bytes_to_gb(x):
    return x / (1024 ** 3)


def bytes_to_mb(x):
    return x / (1024 ** 2)


def get_model_config_vals(config):
    def first_attr(names):
        for n in names:
            if hasattr(config, n):
                return int(getattr(config, n))
        raise ValueError(f"Missing attrs: {names}")

    n_layers = first_attr(["n_layer", "num_hidden_layers", "num_layers"])
    hidden = first_attr(["n_embd", "hidden_size", "d_model"])
    n_heads = first_attr(["n_head", "num_attention_heads"])
    max_pos = first_attr(["n_positions", "max_position_embeddings"])
    return n_layers, hidden, n_heads, max_pos


def layer_type_from_name(name):
    n = name.lower()
    if "wte" in n or "wpe" in n:
        return "embedding"
    if ".attn." in n or "attention" in n:
        return "attention"
    if ".mlp." in n or "feed_forward" in n or "ffn" in n:
        return "ffn"
    if "ln_" in n or "layernorm" in n:
        return "layernorm"
    if "lm_head" in n:
        return "lm_head"
    return "other"


def profile_weights(model_name, model):
    rows = []

    total_param_bytes = 0
    total_buffer_bytes = 0

    for name, p in model.named_parameters():
        b = p.numel() * p.element_size()
        total_param_bytes += b
        rows.append({
            "model": model_name,
            "name": name,
            "kind": "parameter",
            "category": layer_type_from_name(name),
            "numel": p.numel(),
            "dtype_bytes": p.element_size(),
            "bytes": b,
            "mb": bytes_to_mb(b),
        })

    for name, b in model.named_buffers():
        bb = b.numel() * b.element_size()
        total_buffer_bytes += bb
        rows.append({
            "model": model_name,
            "name": name,
            "kind": "buffer",
            "category": layer_type_from_name(name),
            "numel": b.numel(),
            "dtype_bytes": b.element_size(),
            "bytes": bb,
            "mb": bytes_to_mb(bb),
        })

    detail_df = pd.DataFrame(rows)

    summary = (
        detail_df.groupby(["model", "category"], as_index=False)["bytes"]
        .sum()
        .assign(mb=lambda x: x["bytes"] / (1024 ** 2))
        .sort_values(["model", "bytes"], ascending=[True, False])
    )

    totals = {
        "model": model_name,
        "parameter_bytes": total_param_bytes,
        "parameter_mb": bytes_to_mb(total_param_bytes),
        "buffer_bytes": total_buffer_bytes,
        "buffer_mb": bytes_to_mb(total_buffer_bytes),
        "total_weight_bytes": total_param_bytes + total_buffer_bytes,
        "total_weight_mb": bytes_to_mb(total_param_bytes + total_buffer_bytes),
    }

    return detail_df, summary, totals


def estimate_kv_cache_bytes(model, batch_size, seq_len):
    n_layers, hidden, _, _ = get_model_config_vals(model.config)
    dtype_bytes = 2  # fp16
    # 2 because keys + values
    return 2 * n_layers * batch_size * seq_len * hidden * dtype_bytes


def profile_runtime(model_name, tokenizer, model, prompt_len, batch_size):
    if DEVICE != "cuda":
        raise RuntimeError("This benchmark requires CUDA")

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sync()

    # Memory before input
    base_alloc = torch.cuda.memory_allocated()

    input_ids = build_ids(tokenizer, prompt_len, batch_size)
    after_input_alloc = torch.cuda.memory_allocated()

    # Timed prefill
    with torch.inference_mode():
        out = model(
            input_ids=input_ids,
            use_cache=True,
            return_dict=True,
        )
    sync()

    after_prefill_alloc = torch.cuda.memory_allocated()
    peak_prefill_alloc = torch.cuda.max_memory_allocated()

    pkv = out.past_key_values
    first_token = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    # One decode step
    with torch.inference_mode():
        out2 = model(
            input_ids=first_token,
            past_key_values=pkv,
            use_cache=True,
            return_dict=True,
        )
    sync()

    after_decode_alloc = torch.cuda.memory_allocated()
    peak_total_alloc = torch.cuda.max_memory_allocated()

    # Analytical estimates
    input_tensor_bytes = input_ids.numel() * input_ids.element_size()
    kv_cache_est_bytes = estimate_kv_cache_bytes(model, batch_size, prompt_len + 1)

    # Components
    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    total_static_bytes = weight_bytes + buffer_bytes

    # Runtime estimates
    peak_runtime_bytes = peak_total_alloc - base_alloc
    alloc_after_prefill_runtime = after_prefill_alloc - base_alloc
    alloc_after_decode_runtime = after_decode_alloc - base_alloc

    # Estimate framework overhead:
    # measured runtime minus known input minus estimated kv
    framework_overhead_prefill = max(
        0,
        alloc_after_prefill_runtime - input_tensor_bytes - kv_cache_est_bytes
    )
    framework_overhead_peak = max(
        0,
        peak_runtime_bytes - input_tensor_bytes - kv_cache_est_bytes
    )

    row = {
        "model": model_name,
        "prompt_len": prompt_len,
        "batch_size": batch_size,

        "base_alloc_mb": bytes_to_mb(base_alloc),
        "after_input_alloc_mb": bytes_to_mb(after_input_alloc),
        "after_prefill_alloc_mb": bytes_to_mb(after_prefill_alloc),
        "after_decode_alloc_mb": bytes_to_mb(after_decode_alloc),
        "peak_prefill_alloc_mb": bytes_to_mb(peak_prefill_alloc),
        "peak_total_alloc_mb": bytes_to_mb(peak_total_alloc),

        "input_tensor_mb": bytes_to_mb(input_tensor_bytes),
        "kv_cache_est_mb": bytes_to_mb(kv_cache_est_bytes),

        "weight_mb": bytes_to_mb(weight_bytes),
        "buffer_mb": bytes_to_mb(buffer_bytes),
        "static_total_mb": bytes_to_mb(total_static_bytes),

        "runtime_after_prefill_mb": bytes_to_mb(alloc_after_prefill_runtime),
        "runtime_after_decode_mb": bytes_to_mb(alloc_after_decode_runtime),
        "runtime_peak_mb": bytes_to_mb(peak_runtime_bytes),

        "framework_overhead_prefill_mb": bytes_to_mb(framework_overhead_prefill),
        "framework_overhead_peak_mb": bytes_to_mb(framework_overhead_peak),
    }

    del out, out2, pkv, input_ids, first_token
    gc.collect()
    torch.cuda.empty_cache()

    return row


def main():
    metadata = {
        "timestamp": datetime.now(UTC).isoformat(),
        "device": DEVICE,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "models": MODELS,
        "prompt_lens": PROMPT_LENS,
        "batch_sizes": BATCH_SIZES,
    }
    print(json.dumps(metadata, indent=2))

    all_weight_details = []
    all_weight_summaries = []
    all_weight_totals = []
    runtime_rows = []

    for model_name in MODELS:
        print(f"\n{'='*60}")
        print(f"Model: {model_name}")
        print(f"{'='*60}")

        tokenizer, model = load_model(model_name)
        n_layers, hidden, n_heads, max_pos = get_model_config_vals(model.config)

        print(f"layers={n_layers} hidden={hidden} heads={n_heads} max_pos={max_pos}")

        weight_detail, weight_summary, totals = profile_weights(model_name, model)
        all_weight_details.append(weight_detail)
        all_weight_summaries.append(weight_summary)
        all_weight_totals.append(totals)

        print(
            f"weights: {totals['parameter_mb']:.1f} MB  "
            f"buffers: {totals['buffer_mb']:.1f} MB  "
            f"total: {totals['total_weight_mb']:.1f} MB"
        )

        for prompt_len in PROMPT_LENS:
            if prompt_len + 1 > max_pos:
                print(f"[skip] prompt_len={prompt_len} exceeds max_pos")
                continue

            oom_hit = False
            for batch_size in BATCH_SIZES:
                if oom_hit:
                    runtime_rows.append({
                        "model": model_name,
                        "prompt_len": prompt_len,
                        "batch_size": batch_size,
                        "status": "skipped_after_oom",
                    })
                    continue

                try:
                    print(f"[run] prompt_len={prompt_len} batch={batch_size}")
                    row = profile_runtime(model_name, tokenizer, model, prompt_len, batch_size)
                    row["status"] = "ok"
                    runtime_rows.append(row)

                    print(
                        f"  peak_total={row['peak_total_alloc_mb']:.1f} MB  "
                        f"kv_est={row['kv_cache_est_mb']:.1f} MB  "
                        f"overhead={row['framework_overhead_peak_mb']:.1f} MB"
                    )

                except RuntimeError as e:
                    print(f"  FAIL: {e}")
                    is_oom = "out of memory" in str(e).lower()
                    runtime_rows.append({
                        "model": model_name,
                        "prompt_len": prompt_len,
                        "batch_size": batch_size,
                        "status": "oom" if is_oom else "fail",
                        "error": str(e)[:200],
                    })
                    gc.collect()
                    torch.cuda.empty_cache()
                    if is_oom:
                        oom_hit = True

        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    weight_detail_df = pd.concat(all_weight_details, ignore_index=True)
    weight_summary_df = pd.concat(all_weight_summaries, ignore_index=True)
    weight_totals_df = pd.DataFrame(all_weight_totals)
    runtime_df = pd.DataFrame(runtime_rows)

    weight_detail_df.to_csv(os.path.join(RESULTS_DIR, "weight_detail.csv"), index=False)
    weight_summary_df.to_csv(os.path.join(RESULTS_DIR, "weight_summary.csv"), index=False)
    weight_totals_df.to_csv(os.path.join(RESULTS_DIR, "weight_totals.csv"), index=False)
    runtime_df.to_csv(os.path.join(RESULTS_DIR, "runtime_memory.csv"), index=False)

    with open(os.path.join(RESULTS_DIR, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n{'='*60}")
    print("WEIGHT TOTALS")
    print(f"{'='*60}")
    print(weight_totals_df.to_string(index=False))

    print(f"\n{'='*60}")
    print("RUNTIME SUMMARY")
    print(f"{'='*60}")
    ok = runtime_df[runtime_df["status"] == "ok"]
    if len(ok) > 0:
        summary = (
            ok.groupby("model")[[
                "peak_total_alloc_mb",
                "kv_cache_est_mb",
                "framework_overhead_peak_mb",
            ]]
            .mean()
            .round(2)
        )
        print(summary.to_string())

    print("\nSaved:")
    print("  results/weight_detail.csv")
    print("  results/weight_summary.csv")
    print("  results/weight_totals.csv")
    print("  results/runtime_memory.csv")


if __name__ == "__main__":
    main()
