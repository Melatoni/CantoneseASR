#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ASR Noise Robustness Comprehensive Report
---------------------------------------------------------
* Reads: Multiple JSONL files for different SNR levels.
* Outputs: Aggregated statistics, error case file, and (optionally) a performance curve plot.
"""

import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker  # Import for axis formatting

# --------- 1. Path Configuration (<<< Modify as needed >>>) ----------------
BASE_DIR = Path("/mnt/data1/chendazhong/Whisper_MCE/noisy_experiment_scene_matched/processed_results")
PATHS = {
    "20 dB": BASE_DIR / "results_snr_20_processed.jsonl",
    "10 dB": BASE_DIR / "results_snr_10_processed.jsonl",
    "5 dB":  BASE_DIR / "results_snr_5_processed.jsonl",
    "0 dB":  BASE_DIR / "results_snr_0_processed.jsonl",
    "-5 dB": BASE_DIR / "results_snr_-5_processed.jsonl",
    "-10 dB": BASE_DIR / "results_snr_-10_processed.jsonl",
}

# --------- 2. Utility Function ------------------------------------
def load_jsonl(path: str | Path, snr_label: str) -> pd.DataFrame:
    """Loads a single JSONL file and adds an SNR label."""
    rows = []
    filepath = Path(path)
    if not filepath.exists():
        print(f"[Warning] File not found, skipping: {filepath}")
        return pd.DataFrame()  # Return an empty DataFrame
        
    with filepath.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            obj["SNR"] = snr_label
            rows.append(obj)
    return pd.DataFrame(rows)

# --------- 3. Load & Concatenate Data ---------------------------------
df_list = [load_jsonl(path, label) for label, path in PATHS.items()]
df = pd.concat(df_list, ignore_index=True)

# --------- 4. Aggregate Statistics (with CER as percentage) ----------------
## Calculate average CER directly as a percentage
AGG = (
    df.groupby("SNR")
    .agg(
        samples=("Text", "count"),
        # Multiply mean by 100 to get percentage value
        CER1_avg_pct=("CER1", lambda x: x.mean() * 100),
        CER2_avg_pct=("CER2_fixed", lambda x: x.mean() * 100),
        # Failure rate is already a percentage-like value, keep as is
        CER1_fail_pct=("CER1", lambda x: (x >= 2).mean() * 100),
        CER2_fail_pct=("CER2_fixed", lambda x: (x >= 2).mean() * 100),
    )
    .reset_index()
)

# 添加Clean数据点（5.12%和30.87%）
# 查找是否已有Clean数据，如果有则更新，没有则添加
if 'Clean' in AGG['SNR'].values:
    AGG.loc[AGG['SNR'] == 'Clean', 'CER1_avg_pct'] = 5.12
    AGG.loc[AGG['SNR'] == 'Clean', 'CER2_avg_pct'] = 30.87
else:
    # 假设样本数量与其他组相同，或者根据实际情况调整
    clean_samples = AGG['samples'].mode()[0] if not AGG.empty else 0
    clean_row = pd.DataFrame({
        'SNR': ['Clean'],
        'samples': [clean_samples],
        'CER1_avg_pct': [5.12],
        'CER2_avg_pct': [30.87],
        'CER1_fail_pct': [0.0],  # 可以根据实际情况调整
        'CER2_fail_pct': [0.0]   # 可以根据实际情况调整
    })
    AGG = pd.concat([clean_row, AGG], ignore_index=True)

print("\n=== Aggregated Statistics (CER as %) ===")
# Use formatters to add '%' symbol during printing
print(
    AGG.to_string(
        index=False,
        formatters={
            "CER1_avg_pct": "{:.2f}%".format,
            "CER2_avg_pct": "{:.2f}%".format,
            "CER1_fail_pct": "{:.2f}%".format,
            "CER2_fail_pct": "{:.2f}%".format,
        },
        header=["SNR", "Samples", "ASR1 Avg CER", "ASR2 Avg CER", "ASR1 Fail Rate", "ASR2 Fail Rate"]
    )
)

# --------- 5. Error Case Analysis ---------------
df["fail1"] = df["CER1"] >= 2
df["fail2"] = df["CER2_fixed"] >= 2

def classify_error(row) -> str:
    if row.fail1 and row.fail2: return "acoustic"
    if (not row.fail1) and row.fail2: return "semantic?"
    if row.fail1 and (not row.fail2): return "model1_only"
    return "ok"

df["error_type"] = df.apply(classify_error, axis=1)

errors = df[df["error_type"] != "ok"].copy()
errors.to_csv("error_cases.csv", index=False, encoding="utf-8-sig")
print(f"\nSaved {len(errors)} error cases to error_cases.csv")

error_dist = (
    errors.groupby(["SNR", "error_type"]).size().unstack(fill_value=0).reset_index()
)
print("\n=== Failure Type Distribution ===")
print(error_dist.to_string(index=False))

# --------- 6. Plot CER Curve (Y-axis as percentage) -----------
try:
    snr_order = ["Clean", "20 dB", "10 dB", "5 dB", "0 dB", "-5 dB", "-10 dB"]
    plt.figure(figsize=(8, 5))  # Slightly larger for better legend visibility
    
    # Use the percentage columns for plotting
    for col, label in [("CER1_avg_pct", "ASR1 (Whisper-Tiny-Finetune)"), 
                      ("CER2_avg_pct", "ASR2 (Qwen2-Audio-7B-Instruct)")]:
        agg_sorted = AGG.set_index("SNR").reindex(snr_order)
        plt.plot(
            snr_order,
            agg_sorted[col].values,  # Use the pre-calculated percentage values
            marker="o",
            linestyle="-",
            label=label,
        )
    
    # Adjust failure threshold to percentage scale
    plt.axhline(200, ls="--", lw=1, c="gray", label="Failure Threshold (CER = 200%)")
    
    # English labels
    plt.xlabel("Signal-to-Noise Ratio (SNR) Condition")
    plt.ylabel("Average Character Error Rate (CER / %)")
    plt.title("ASR Model Robustness against Noise")
    
    # Format the Y-axis to display percentage signs
    ax = plt.gca()
    ax.yaxis.set_major_formatter(mticker.PercentFormatter())
    
    plt.legend(fontsize=9)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    # 修正保存路径，添加文件名
    plt.savefig(BASE_DIR / "cer_vs_snr_percent.png", dpi=150)
    print("\nPlot saved as cer_vs_snr_percent.png")
except Exception as e:
    print(f"\n[Plotting Failed] Error: {e}")
