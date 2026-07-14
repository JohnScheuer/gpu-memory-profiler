"""
Advanced GPU memory profiling:
1. Per-layer weight breakdown
2. Activation profiling with hooks
3. Memory timeline during forward pass
"""

import gc
import os

import matplotlib.pyplot as plt
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEVICE = "cuda"
RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs("plots", exist_ok=True)

DTYPE = torch.float16

NATURAL_TEXT = (
    "In a long technical discussion, researchers analyze language models, "
    "attention patterns, memory behavior, token generation, and inference efficiency. "
)


def sync():
    torch.cuda.synchronize()


def bytes_to_mb(x):
    return x / (1024 ** 2)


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


def build_ids(tokenizer, prompt_len, batch_size=1):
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
    if batch_size > 1:
        ids = ids.repeat(batch_size, 1)
    return ids.to(DEVICE)


# ═══════════════════════════════════════════════════════════════════════════
# 1. Per-layer weight breakdown
# ═══════════════════════════════════════════════════════════════════════════

def profile_per_layer_weights(model_name, model):
    print(f"\n{'='*60}")
    print(f"Per-layer weight breakdown: {model_name}")
    print(f"{'='*60}")

    rows = []

    # Detect transformer block structure
    if hasattr(model, "transformer"):
        blocks = model.transformer.h
        block_prefix = "transformer.h"
    elif hasattr(model, "model") and hasattr(model.model, "layers"):
        blocks = model.model.layers
        block_prefix = "model.layers"
    else:
        print("  Could not detect block structure")
        return pd.DataFrame()

    n_layers = len(blocks)
    print(f"  Detected {n_layers} transformer layers")

    # Non-layer weights
    non_layer_bytes = 0
    non_layer_params = 0
    for name, p in model.named_parameters():
        is_layer_param = False
        for i in range(n_layers):
            if f"{block_prefix}.{i}." in name:
                is_layer_param = True
                break
        if not is_layer_param:
            non_layer_bytes += p.numel() * p.element_size()
            non_layer_params += p.numel()

    rows.append({
        "model": model_name,
        "layer": "non_layer",
        "layer_idx": -1,
        "component": "embedding_lm_head_ln",
        "params": non_layer_params,
        "bytes": non_layer_bytes,
        "mb": bytes_to_mb(non_layer_bytes),
    })

    # Per-layer weights
    for layer_idx in range(n_layers):
        layer_prefix = f"{block_prefix}.{layer_idx}."

        attn_bytes = 0
        attn_params = 0
        ffn_bytes = 0
        ffn_params = 0
        ln_bytes = 0
        ln_params = 0

        for name, p in model.named_parameters():
            if not name.startswith(layer_prefix):
                continue

            b = p.numel() * p.element_size()
            n = name[len(layer_prefix):]

            if "attn" in n or "attention" in n:
                attn_bytes += b
                attn_params += p.numel()
            elif "mlp" in n or "ffn" in n or "feed_forward" in n:
                ffn_bytes += b
                ffn_params += p.numel()
            elif "ln" in n or "layernorm" in n:
                ln_bytes += b
                ln_params += p.numel()

        rows.append({
            "model": model_name,
            "layer": f"layer_{layer_idx}",
            "layer_idx": layer_idx,
            "component": "attention",
            "params": attn_params,
            "bytes": attn_bytes,
            "mb": bytes_to_mb(attn_bytes),
        })
        rows.append({
            "model": model_name,
            "layer": f"layer_{layer_idx}",
            "layer_idx": layer_idx,
            "component": "ffn",
            "params": ffn_params,
            "bytes": ffn_bytes,
            "mb": bytes_to_mb(ffn_bytes),
        })
        rows.append({
            "model": model_name,
            "layer": f"layer_{layer_idx}",
            "layer_idx": layer_idx,
            "component": "layernorm",
            "params": ln_params,
            "bytes": ln_bytes,
            "mb": bytes_to_mb(ln_bytes),
        })

    df = pd.DataFrame(rows)
    return df


# ═══════════════════════════════════════════════════════════════════════════
# 2. Activation profiling with hooks
# ═══════════════════════════════════════════════════════════════════════════

def profile_activations(model_name, model, tokenizer, prompt_len, batch_size):
    print(f"\n{'='*60}")
    print(f"Activation profiling: {model_name} prompt={prompt_len} batch={batch_size}")
    print(f"{'='*60}")

    input_ids = build_ids(tokenizer, prompt_len, batch_size)

    activation_sizes = []
    hooks = []

    def make_hook(name):
        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                for i, o in enumerate(output):
                    if isinstance(o, torch.Tensor):
                        activation_sizes.append({
                            "name": f"{name}_out{i}",
                            "shape": list(o.shape),
                            "numel": o.numel(),
                            "bytes": o.numel() * o.element_size(),
                            "mb": bytes_to_mb(o.numel() * o.element_size()),
                        })
            elif isinstance(output, torch.Tensor):
                activation_sizes.append({
                    "name": name,
                    "shape": list(output.shape),
                    "numel": output.numel(),
                    "bytes": output.numel() * output.element_size(),
                    "mb": bytes_to_mb(output.numel() * output.element_size()),
                })
        return hook_fn

    # Register hooks on all submodules
    for name, module in model.named_modules():
        if len(list(module.children())) == 0:
            hooks.append(module.register_forward_hook(make_hook(name)))

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sync()

    mem_before = torch.cuda.memory_allocated()

    with torch.inference_mode():
        out = model(input_ids=input_ids, use_cache=False, return_dict=True)

    sync()
    mem_after_peak = torch.cuda.max_memory_allocated()

    # Remove hooks
    for h in hooks:
        h.remove()

    activation_df = pd.DataFrame(activation_sizes)

    total_activation_bytes = activation_df["bytes"].sum()
    unique_activations = len(activation_df)

    del out
    gc.collect()
    torch.cuda.empty_cache()

    result = {
        "model": model_name,
        "prompt_len": prompt_len,
        "batch_size": batch_size,
        "n_activations": unique_activations,
        "total_activation_mb": bytes_to_mb(total_activation_bytes),
        "peak_runtime_mb": bytes_to_mb(mem_after_peak - mem_before),
    }

    return result, activation_df


# ═══════════════════════════════════════════════════════════════════════════
# 3. Memory timeline during forward pass
# ═══════════════════════════════════════════════════════════════════════════

def profile_memory_timeline(model_name, model, tokenizer, prompt_len, batch_size):
    print(f"\n{'='*60}")
    print(f"Memory timeline: {model_name} prompt={prompt_len} batch={batch_size}")
    print(f"{'='*60}")

    input_ids = build_ids(tokenizer, prompt_len, batch_size)

    timeline = []
    hooks = []

    def make_hook(name):
        def hook_fn(module, input, output):
            sync()
            mem = torch.cuda.memory_allocated()
            timeline.append({
                "name": name,
                "mem_allocated_mb": bytes_to_mb(mem),
                "step": len(timeline),
            })
        return hook_fn

    # Detect transformer blocks
    if hasattr(model, "transformer"):
        blocks = model.transformer.h
    elif hasattr(model, "model") and hasattr(model.model, "layers"):
        blocks = model.model.layers
    else:
        blocks = []

    # Hook on each transformer block + embedding + lm_head
    if hasattr(model, "transformer"):
        hooks.append(model.transformer.wte.register_forward_hook(make_hook("embedding")))
        for i, block in enumerate(blocks):
            hooks.append(block.register_forward_hook(make_hook(f"layer_{i}")))
        if hasattr(model, "lm_head"):
            hooks.append(model.lm_head.register_forward_hook(make_hook("lm_head")))

    gc.collect()
    torch.cuda.empty_cache()
    sync()

    baseline_mem = torch.cuda.memory_allocated()
    timeline.append({
        "name": "baseline",
        "mem_allocated_mb": bytes_to_mb(baseline_mem),
        "step": 0,
    })

    with torch.inference_mode():
        out = model(input_ids=input_ids, use_cache=True, return_dict=True)

    sync()
    timeline.append({
        "name": "after_forward",
        "mem_allocated_mb": bytes_to_mb(torch.cuda.memory_allocated()),
        "step": len(timeline),
    })

    for h in hooks:
        h.remove()

    del out
    gc.collect()
    torch.cuda.empty_cache()

    return pd.DataFrame(timeline)


# ═══════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════

def main():
    models = ["gpt2", "gpt2-medium"]

    all_layer_weights = []
    all_activation_summaries = []
    all_timelines = []

    for model_name in models:
        tokenizer, model = load_model(model_name)

        # 1. Per-layer weights
        layer_df = profile_per_layer_weights(model_name, model)
        all_layer_weights.append(layer_df)

        # 2. Activations at different configs
        for prompt_len in [128, 512]:
            for batch_size in [1, 4]:
                result, act_df = profile_activations(
                    model_name, model, tokenizer, prompt_len, batch_size,
                )
                all_activation_summaries.append(result)

                print(
                    f"  activations={result['n_activations']}  "
                    f"total_act_mb={result['total_activation_mb']:.1f}  "
                    f"peak_runtime_mb={result['peak_runtime_mb']:.1f}"
                )

        # 3. Memory timeline
        for prompt_len in [128, 512]:
            timeline = profile_memory_timeline(
                model_name, model, tokenizer, prompt_len, batch_size=1,
            )
            timeline["model"] = model_name
            timeline["prompt_len"] = prompt_len
            all_timelines.append(timeline)

        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    # Save results
    layer_weights_df = pd.concat(all_layer_weights, ignore_index=True)
    layer_weights_df.to_csv(os.path.join(RESULTS_DIR, "per_layer_weights.csv"), index=False)

    activation_df = pd.DataFrame(all_activation_summaries)
    activation_df.to_csv(os.path.join(RESULTS_DIR, "activation_summary.csv"), index=False)

    timeline_df = pd.concat(all_timelines, ignore_index=True)
    timeline_df.to_csv(os.path.join(RESULTS_DIR, "memory_timeline.csv"), index=False)

    # ── Plots ─────────────────────────────────────────────────────────────

    # Plot 1: per-layer weight stacked bars
    for model_name in models:
        sub = layer_weights_df[
            (layer_weights_df["model"] == model_name) &
            (layer_weights_df["layer_idx"] >= 0)
        ]
        if len(sub) == 0:
            continue

        pivot = sub.pivot(index="layer_idx", columns="component", values="mb").fillna(0)

        fig, ax = plt.subplots(figsize=(14, 6))
        pivot.plot(kind="bar", stacked=True, ax=ax)
        ax.set_xlabel("Layer index")
        ax.set_ylabel("Memory (MB)")
        ax.set_title(f"{model_name} — per-layer weight memory breakdown")
        ax.grid(True, alpha=0.3, axis="y")
        ax.legend(loc="upper right")
        plt.tight_layout()
        plt.savefig(f"plots/{model_name}_per_layer_weights.png", dpi=180, bbox_inches="tight")
        plt.close()
        print(f"plot: plots/{model_name}_per_layer_weights.png")

    # Plot 2: activation memory vs prompt_len
    fig, ax = plt.subplots(figsize=(10, 6))
    for model_name in models:
        sub = activation_df[activation_df["model"] == model_name]
        for bs in sorted(sub["batch_size"].unique()):
            s = sub[sub["batch_size"] == bs].sort_values("prompt_len")
            ax.plot(
                s["prompt_len"],
                s["total_activation_mb"],
                marker="o",
                linewidth=2,
                label=f"{model_name} bs={bs}",
            )
    ax.set_xlabel("Prompt length")
    ax.set_ylabel("Total activation memory (MB)")
    ax.set_title("Activation memory vs prompt length")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig("plots/activation_vs_prompt_len.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("plot: plots/activation_vs_prompt_len.png")

    # Plot 3: memory timeline
    for model_name in models:
        sub = timeline_df[timeline_df["model"] == model_name]

        fig, ax = plt.subplots(figsize=(14, 6))
        for prompt_len in sorted(sub["prompt_len"].unique()):
            s = sub[sub["prompt_len"] == prompt_len].sort_values("step")
            ax.plot(
                s["step"],
                s["mem_allocated_mb"],
                marker=".",
                linewidth=1.5,
                label=f"prompt={prompt_len}",
            )
        ax.set_xlabel("Forward pass step")
        ax.set_ylabel("GPU memory allocated (MB)")
        ax.set_title(f"{model_name} — memory timeline during forward pass")
        ax.grid(True, alpha=0.3)
        ax.legend()
        plt.tight_layout()
        plt.savefig(f"plots/{model_name}_memory_timeline.png", dpi=180, bbox_inches="tight")
        plt.close()
        print(f"plot: plots/{model_name}_memory_timeline.png")

    # Print summaries
    print(f"\n{'='*60}")
    print("PER-LAYER WEIGHT SUMMARY")
    print(f"{'='*60}")
    for model_name in models:
        sub = layer_weights_df[
            (layer_weights_df["model"] == model_name) &
            (layer_weights_df["layer_idx"] >= 0)
        ]
        per_layer = sub.groupby("layer_idx")["mb"].sum()
        print(f"\n{model_name}:")
        print(f"  per-layer mean: {per_layer.mean():.2f} MB")
        print(f"  per-layer std: {per_layer.std():.4f} MB")
        print(f"  all layers equal: {per_layer.std() < 0.01}")

    print(f"\n{'='*60}")
    print("ACTIVATION SUMMARY")
    print(f"{'='*60}")
    print(activation_df.to_string(index=False))


if __name__ == "__main__":
    main()
