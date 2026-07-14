"""
Memory budget calculator:
- Fits a linear model: VRAM = weights + α × KV_estimate + β
- Predicts VRAM for arbitrary configurations
- Validates predictions against measured data
"""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RESULTS_DIR = "results"
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs("plots", exist_ok=True)


def bytes_to_mb(x):
    return x / (1024 ** 2)


def main():
    runtime = pd.read_csv(os.path.join(RESULTS_DIR, "runtime_memory.csv"))
    weight_totals = pd.read_csv(os.path.join(RESULTS_DIR, "weight_totals.csv"))

    ok = runtime[runtime["status"] == "ok"].copy()

    print("=" * 60)
    print("MEMORY BUDGET CALCULATOR")
    print("=" * 60)

    # ── 1. Fit linear model per model ─────────────────────────────────────
    fit_rows = []
    prediction_rows = []

    for model_name in sorted(ok["model"].unique()):
        sub = ok[ok["model"] == model_name].copy()
        weights_mb = weight_totals[weight_totals["model"] == model_name]["total_weight_mb"].values[0]

        # Features: kv_cache_est_mb
        # Target: peak_total_alloc_mb - weights_mb (dynamic portion)
        x = sub["kv_cache_est_mb"].values
        y = (sub["peak_total_alloc_mb"] - weights_mb).values

        # Fit: dynamic_mem = alpha * kv_est + beta
        A = np.vstack([x, np.ones(len(x))]).T
        result = np.linalg.lstsq(A, y, rcond=None)
        alpha, beta = result[0]

        # R² score
        y_pred = alpha * x + beta
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r2 = 1 - ss_res / ss_tot

        fit_rows.append({
            "model": model_name,
            "weights_mb": weights_mb,
            "alpha": alpha,
            "beta_mb": beta,
            "r_squared": r2,
            "formula": f"VRAM = {weights_mb:.1f} + {alpha:.3f} × KV_est + {beta:.1f}",
        })

        print(f"\n{model_name}:")
        print(f"  weights = {weights_mb:.1f} MB")
        print(f"  alpha = {alpha:.4f}")
        print(f"  beta = {beta:.1f} MB")
        print(f"  R² = {r2:.6f}")
        print(f"  formula: VRAM = {weights_mb:.1f} + {alpha:.3f} × KV_est + {beta:.1f}")

        # Predictions vs measured
        for _, r in sub.iterrows():
            kv = r["kv_cache_est_mb"]
            predicted = weights_mb + alpha * kv + beta
            measured = r["peak_total_alloc_mb"]
            error_pct = abs(predicted - measured) / measured * 100

            prediction_rows.append({
                "model": model_name,
                "prompt_len": int(r["prompt_len"]),
                "batch_size": int(r["batch_size"]),
                "kv_cache_est_mb": kv,
                "predicted_mb": round(predicted, 2),
                "measured_mb": round(measured, 2),
                "error_mb": round(predicted - measured, 2),
                "error_pct": round(error_pct, 2),
            })

    fit_df = pd.DataFrame(fit_rows)
    fit_df.to_csv(os.path.join(RESULTS_DIR, "memory_model_fit.csv"), index=False)

    pred_df = pd.DataFrame(prediction_rows)
    pred_df.to_csv(os.path.join(RESULTS_DIR, "memory_predictions.csv"), index=False)

    # ── 2. Prediction accuracy ────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("PREDICTION ACCURACY")
    print(f"{'='*60}")

    for model_name in sorted(pred_df["model"].unique()):
        sub = pred_df[pred_df["model"] == model_name]
        print(f"\n{model_name}:")
        print(f"  mean error: {sub['error_pct'].mean():.2f}%")
        print(f"  max error: {sub['error_pct'].max():.2f}%")
        print(f"  median error: {sub['error_pct'].median():.2f}%")

    # ── 3. Budget table: predict unseen configs ───────────────────────────
    print(f"\n{'='*60}")
    print("BUDGET PREDICTIONS FOR COMMON CONFIGURATIONS")
    print(f"{'='*60}")

    budget_rows = []
    for _, fit in fit_df.iterrows():
        model_name = fit["model"]
        weights = fit["weights_mb"]
        alpha = fit["alpha"]
        beta = fit["beta_mb"]

        # Get model geometry for KV estimate
        n_layers = 12 if "gpt2-medium" not in model_name else 24
        hidden = 768 if "gpt2-medium" not in model_name else 1024
        dtype_bytes = 2

        configs = [
            (128, 1), (128, 4), (128, 8), (128, 16), (128, 32),
            (256, 1), (256, 4), (256, 8), (256, 16),
            (512, 1), (512, 4), (512, 8), (512, 16),
            (960, 1), (960, 4), (960, 8), (960, 16),
        ]

        for prompt_len, batch_size in configs:
            kv_bytes = 2 * n_layers * batch_size * (prompt_len + 1) * hidden * dtype_bytes
            kv_mb = bytes_to_mb(kv_bytes)
            predicted_mb = weights + alpha * kv_mb + beta
            predicted_gb = predicted_mb / 1024

            budget_rows.append({
                "model": model_name,
                "prompt_len": prompt_len,
                "batch_size": batch_size,
                "kv_cache_est_mb": round(kv_mb, 1),
                "predicted_vram_mb": round(predicted_mb, 1),
                "predicted_vram_gb": round(predicted_gb, 3),
                "fits_8gb": predicted_gb <= 8.0,
                "fits_16gb": predicted_gb <= 16.0,
                "fits_24gb": predicted_gb <= 24.0,
            })

    budget_df = pd.DataFrame(budget_rows)
    budget_df.to_csv(os.path.join(RESULTS_DIR, "memory_budget_table.csv"), index=False)

    # Print key configs
    for model_name in sorted(budget_df["model"].unique()):
        print(f"\n{model_name}:")
        sub = budget_df[budget_df["model"] == model_name]

        # Find max batch that fits in 8GB
        for prompt_len in [128, 512, 960]:
            fits = sub[(sub["prompt_len"] == prompt_len) & sub["fits_8gb"]]
            if len(fits) > 0:
                max_bs = fits["batch_size"].max()
                vram = fits[fits["batch_size"] == max_bs]["predicted_vram_gb"].values[0]
                print(f"  prompt={prompt_len}: max batch in 8GB = {max_bs} ({vram:.2f} GB)")
            else:
                print(f"  prompt={prompt_len}: does not fit in 8GB even at batch=1")

    # ── 4. Plots ──────────────────────────────────────────────────────────

    # Plot 1: predicted vs measured
    fig, ax = plt.subplots(figsize=(10, 6))
    for model_name in sorted(pred_df["model"].unique()):
        sub = pred_df[pred_df["model"] == model_name]
        ax.scatter(sub["measured_mb"], sub["predicted_mb"], s=80, label=model_name)
    mx = max(pred_df["measured_mb"].max(), pred_df["predicted_mb"].max()) * 1.05
    ax.plot([0, mx], [0, mx], "--", color="gray", alpha=0.5, label="perfect")
    ax.set_xlabel("Measured peak VRAM (MB)")
    ax.set_ylabel("Predicted VRAM (MB)")
    ax.set_title("Memory model: predicted vs measured")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig("plots/predicted_vs_measured.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("\nplot: plots/predicted_vs_measured.png")

    # Plot 2: budget heatmap per model
    for model_name in sorted(budget_df["model"].unique()):
        sub = budget_df[budget_df["model"] == model_name].copy()

        pivot = sub.pivot(
            index="prompt_len",
            columns="batch_size",
            values="predicted_vram_gb",
        ).sort_index()

        fig, ax = plt.subplots(figsize=(12, 6))
        im = ax.imshow(
            pivot.values,
            aspect="auto",
            origin="lower",
            cmap="YlOrRd",
            vmin=0,
            vmax=8.6,
        )
        ax.set_xticks(range(len(pivot.columns)))
        ax.set_xticklabels(pivot.columns)
        ax.set_yticks(range(len(pivot.index)))
        ax.set_yticklabels(pivot.index)
        ax.set_xlabel("Batch size")
        ax.set_ylabel("Prompt length")
        plt.colorbar(im, ax=ax, label="Predicted VRAM (GB)")

        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                val = pivot.values[i, j]
                color = "white" if val > 5 else "black"
                marker = "✗" if val > 8.6 else ""
                ax.text(j, i, f"{val:.1f}{marker}", ha="center", va="center",
                        fontsize=9, color=color)

        ax.set_title(f"{model_name} — predicted VRAM (GB)\n(red = over 8.6 GB RTX 2070 limit)")
        plt.tight_layout()
        plt.savefig(f"plots/{model_name}_budget_heatmap.png", dpi=180, bbox_inches="tight")
        plt.close()
        print(f"plot: plots/{model_name}_budget_heatmap.png")

    # Plot 3: max batch that fits in 8GB
    fig, ax = plt.subplots(figsize=(10, 6))
    for model_name in sorted(budget_df["model"].unique()):
        sub = budget_df[(budget_df["model"] == model_name) & (budget_df["fits_8gb"])]
        max_bs = sub.groupby("prompt_len")["batch_size"].max().reset_index()
        ax.plot(
            max_bs["prompt_len"],
            max_bs["batch_size"],
            marker="o",
            linewidth=2,
            label=model_name,
        )
    ax.set_xlabel("Prompt length")
    ax.set_ylabel("Max batch size that fits in 8 GB")
    ax.set_title("Maximum serving batch at different prompt lengths (8 GB VRAM)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig("plots/max_batch_8gb.png", dpi=180, bbox_inches="tight")
    plt.close()
    print("plot: plots/max_batch_8gb.png")

    # ── 5. Final summary ──────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("MEMORY MODEL FIT SUMMARY")
    print(f"{'='*60}")
    print(fit_df.to_string(index=False))

    print(f"\n{'='*60}")
    print("PRACTICAL BUDGET TABLE (selected configs)")
    print(f"{'='*60}")
    show_configs = [(128, 1), (128, 8), (512, 4), (512, 16), (960, 8), (960, 16)]
    for model_name in sorted(budget_df["model"].unique()):
        print(f"\n{model_name}:")
        sub = budget_df[budget_df["model"] == model_name]
        for pl, bs in show_configs:
            row = sub[(sub["prompt_len"] == pl) & (sub["batch_size"] == bs)]
            if len(row) > 0:
                r = row.iloc[0]
                fit_marker = "✓" if r["fits_8gb"] else "✗"
                print(
                    f"  prompt={pl:4d} batch={bs:2d}: "
                    f"{r['predicted_vram_gb']:.2f} GB  "
                    f"8GB: {fit_marker}"
                )


if __name__ == "__main__":
    main()
