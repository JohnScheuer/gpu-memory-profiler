# Design — gpu-memory-profiler

For findings and usage, see [README.md](README.md).

---

## Objective

Break down GPU memory usage in transformer inference into:

- static model weights
- KV-cache
- runtime / activation / framework overhead
- per-layer structure
- practical VRAM budgeting

The goal is to explain why real VRAM usage often exceeds analytical KV-cache estimates and to build a predictive memory model.

---

## Core Memory Model

The project uses the practical decomposition:

~~~text
total VRAM ≈ static weights + KV-cache + runtime overhead
~~~

The final fitted model refines this into:

~~~text
VRAM = weights + alpha × KV_est + beta
~~~

where:
- weights = static model memory
- alpha × KV_est = scalable runtime term tied to cache growth
- beta = quasi-fixed runtime overhead

---

## Components

### 1. Weight profiling

Enumerates all parameters and groups them by category:

- embedding
- attention
- FFN
- layernorm
- lm_head
- other

### 2. Runtime profiling

For each (prompt_len, batch_size):

1. allocate input tensor
2. run full prefill
3. run one decode step
4. collect:
   - base allocation
   - memory after input
   - memory after prefill
   - memory after decode
   - peak total memory

### 3. Per-layer profiling

Detects transformer blocks and computes memory per layer.

### 4. Activation profiling

Uses forward hooks to record the size of tensors emitted by leaf modules.

### 5. Memory timeline

Hooks selected modules to observe how allocated memory evolves during the forward pass.

### 6. Memory budget fitting

Fits a linear model from measured data:

- input: analytical KV estimate
- target: measured runtime peak minus weights

This yields a deployment-useful VRAM predictor.

---

## Why Activation Totals Exceed Peak Runtime

Forward hooks measure every intermediate tensor that appears.
But not all of them exist simultaneously.

So:

- activation total = total volume produced over time
- runtime peak = maximum simultaneous residency

This distinction explains why naive activation accounting overestimates actual peak VRAM.

---

## Why the Fitted Model Works

The runtime sweeps showed:

- very high linearity between KV estimate and measured dynamic memory
- quasi-fixed runtime overhead
- stable scaling across prompt length and batch size

That makes a simple linear model surprisingly accurate.

Empirically:
- GPT-2 mean error: 0.29%
- GPT-2-medium mean error: 0.45%

---

## Main Empirical Pattern

The benchmark reveals:

- FFN dominates static memory
- layer memory is uniform across transformer blocks
- activation volume scales linearly with prompt length and batch
- runtime overhead is large and partly model-independent
- KV-cache becomes the dominant dynamic term as model/batch/context grow
- a simple fitted model predicts VRAM extremely well

---

## Practical Value

This project is not just diagnostic.
It can answer deployment questions like:

- "Will batch 16 at prompt 960 fit in 8 GB?"
- "How much memory headroom do I need?"
- "Is KV-cache or runtime overhead the real bottleneck?"

---

## File Structure

~~~text
gpu-memory-profiler/
├── gpu_memory_profiler.py
├── advanced_memory_profiler.py
├── memory_budget_calculator.py
├── plot_gpu_memory.py
├── README.md
├── DESIGN.md
├── LICENSE
├── requirements.txt
├── results/
└── plots/
~~~
