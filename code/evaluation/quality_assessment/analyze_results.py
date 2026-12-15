#!/usr/bin/env python3
"""
FakeFlickr Quality Assessment — Analysis & Summary Script
=========================================================
Aggregates the per-image metric runs into the numbers reported in
"Dataset analysis / Dataset quality and generation metrics" (main paper, Table 2):
CLIP score, MUSIQ, HPSv2, FID and the average rank across them.

Reads results from:
  - image_quality_scores/results_clip_score  (CLIP Score)
  - image_quality_scores/results_musiq       (MUSIQ)
  - image_quality_scores/results_hpsv2       (HPSv2)
  - image_quality_scores/fid_results.csv     (FID)
  - results_fourier_paired/                  (Fourier 1D profile data)

Produces:
  1. A detailed statistical summary for every model
  2. Comparison plots (matplotlib)
  3. CSV exports with the full statistics

All statistics are restricted to the Flickr30k Entities test split, matching the
paired evaluation protocol used throughout the paper.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ─── PATHS ─────────────────────────────────────────────────────────────────
ROOT         = Path(__file__).parent.parent
QA_RESULTS   = ROOT / "image_quality_scores"
FOURIER_DIR  = ROOT / "results_fourier_paired"
OUTPUT_DIR   = ROOT / "quality_assesment" / "analysis_output"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CLIP_DIR  = QA_RESULTS / "results_clip_score"
MUSIQ_DIR = QA_RESULTS / "results_musiq"
HPS_DIR   = QA_RESULTS / "results_hpsv2"
FID_CSV   = QA_RESULTS / "fid_results.csv"
TEST_IDS_FILE = ROOT / "data" / "flickr30k_entities" / "test.txt"

# --- 0. LOAD THE TEST SPLIT ID LIST ---
print("Loading test IDs...")
if TEST_IDS_FILE.exists():
    with open(TEST_IDS_FILE, "r") as f:
        test_ids = set(line.strip() for line in f if line.strip())
    print(f"Loaded {len(test_ids)} test IDs.")
else:
    print(f"  [ERROR] Test IDs file not found: {TEST_IDS_FILE}")
    test_ids = set()

# Human-readable display names
MODEL_DISPLAY = {
    "real":                   "Real (Flickr30k)",
    "real_rescaled":          "Real Rescaled",
    "flux_1_dev":             "FLUX.1-dev",
    "sd_1_5":                 "Stable Diffusion 1.5",
    "sd_3_5_large":           "Stable Diffusion 3.5 Large",
    "sdxl_turbo":             "SDXL Turbo",
    "z_image_turbo":          "ZeroImage Turbo",
    "flux_fill_real_rescaled":    "Flux Fill → Real Rescaled",
    "flux_fill_flux_1_dev":       "Flux Fill → FLUX.1-dev",
    "flux_fill_sd_3_5_large":     "Flux Fill → SD 3.5 Large",
}

COLORS = {
    "real":                       "#2ecc71",
    "real_rescaled":              "#27ae60",
    "flux_1_dev":                 "#3498db",
    "sd_1_5":                     "#e74c3c",
    "sd_3_5_large":               "#e67e22",
    "sdxl_turbo":                 "#9b59b6",
    "z_image_turbo":              "#1abc9c",
    "flux_fill_real_rescaled":    "#16a085",
    "flux_fill_flux_1_dev":       "#2980b9",
    "flux_fill_sd_3_5_large":     "#d35400",
}


# ─── HELPER FUNCTIONS ───────────────────────────────────────────────────────

def load_per_image_scores(directory: Path, score_col: str, suffix: str, test_ids: set = None) -> pd.DataFrame:
    """
    Load every CSV in the directory and return a frame of aggregated statistics.
    """
    rows = []
    for csv_file in sorted(directory.glob(f"*{suffix}")):
        dataset_name = csv_file.stem.replace(suffix.replace(".csv", ""), "")
        try:
            df = pd.read_csv(csv_file)
            if score_col not in df.columns:
                print(f"  [WARN] Column '{score_col}' not found in {csv_file.name}")
                continue
            
            # Restrict to the test split
            if test_ids:
                df['file_id'] = df['filename'].apply(lambda x: Path(x).stem)
                df = df[df['file_id'].isin(test_ids)]

            scores = df[score_col].dropna()
            if len(scores) == 0:
                print(f"  [WARN] No scores found after filtering in {csv_file.name}")
                continue

            rows.append({
                "dataset":  dataset_name,
                "n":        len(scores),
                "mean":     scores.mean(),
                "std":      scores.std(),
                "min":      scores.min(),
                "q25":      scores.quantile(0.25),
                "median":   scores.median(),
                "q75":      scores.quantile(0.75),
                "max":      scores.max(),
            })
        except Exception as e:
            print(f"  [ERROR] {csv_file.name}: {e}")
    return pd.DataFrame(rows).set_index("dataset")


def get_matched_stats(dir_path: Path, score_col: str, suffix: str, pairs: list):
    """
    Compute statistics over paired sets (intersection on file names).
    """
    results = []
    for base_key, inp_key in pairs:
        base_file = dir_path / f"{base_key}{suffix}"
        inp_file  = dir_path / f"{inp_key}{suffix}"
        
        if not base_file.exists() or not inp_file.exists():
            continue
            
        try:
            df_base = pd.read_csv(base_file)
            df_inp  = pd.read_csv(inp_file)
            
            # Normalise file names (drop the extension)
            df_base['file_id'] = df_base['filename'].apply(lambda x: Path(x).stem)
            df_inp['file_id'] = df_inp['filename'].apply(lambda x: Path(x).stem)
            
            # Restrict to the test split
            if test_ids:
                df_base = df_base[df_base['file_id'].isin(test_ids)]
                df_inp  = df_inp[df_inp['file_id'].isin(test_ids)]
            
            # Inner join na file_id
            matched = pd.merge(df_base, df_inp, on='file_id', suffixes=('_base', '_inp'))
            
            if matched.empty:
                print(f"  [WARN] No matching files for {base_key} <-> {inp_key}")
                continue
                
            n = len(matched)
            m_base = matched[f"{score_col}_base"].mean()
            m_inp  = matched[f"{score_col}_inp"].mean()
            
            results.append({
                "base_dataset": base_key,
                "inp_dataset":  inp_key,
                "n_matched":    n,
                "base_mean":    m_base,
                "inp_mean":     m_inp,
                "delta":        m_inp - m_base
            })
        except Exception as e:
            print(f"  [ERROR] Matching {base_key}/{inp_key}: {e}")
            
    return pd.DataFrame(results)


def display_name(key: str) -> str:
    return MODEL_DISPLAY.get(key, key)


def ordinal_rank(series: pd.Series, ascending: bool = True) -> pd.Series:
    """Return the rank (1 = best). Handles NaN values."""
    return series.rank(ascending=ascending, method="min", na_option="bottom")


# ─── DATA LOADING ─────────────────────────────────────────────────────────
print("=" * 60)
print("FakeFlickr Quality Assessment — results analysis")
print("=" * 60)

print("\n[1/4] Loading CLIP Score results...")
clip_df = load_per_image_scores(CLIP_DIR, "mean_score", "_clip.csv", test_ids)

print("[2/4] Loading MUSIQ results...")
musiq_df = load_per_image_scores(MUSIQ_DIR, "musiq_score", "_musiq.csv", test_ids)

print("[3/4] Loading HPSv2 results...")
hps_df = load_per_image_scores(HPS_DIR, "mean_score", "_hpsv2_detailed.csv", test_ids)

print("[4/4] Loading FID results...")
fid_df = pd.read_csv(FID_CSV).set_index("Model")

# ─── TEXT SUMMARY ────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("CLIP Score (higher = better text-image alignment)")
print("─" * 60)
print(f"{'Dataset':<35} {'n':>7} {'mean':>8} {'std':>7} {'median':>8}")
print("-" * 70)
for k, row in clip_df.sort_values("mean", ascending=False).iterrows():
    print(f"{display_name(k):<35} {row['n']:>7,} {row['mean']:>8.3f} {row['std']:>7.3f} {row['median']:>8.3f}")

print("\n" + "─" * 60)
print("MUSIQ Score (higher = better perceptual quality)")
print("─" * 60)
print(f"{'Dataset':<35} {'n':>7} {'mean':>8} {'std':>7} {'median':>8}")
print("-" * 70)
for k, row in musiq_df.sort_values("mean", ascending=False).iterrows():
    print(f"{display_name(k):<35} {row['n']:>7,} {row['mean']:>8.3f} {row['std']:>7.3f} {row['median']:>8.3f}")

print("\n" + "─" * 60)
print("HPSv2 Score (higher = better aesthetics/alignment)")
print("─" * 60)
print(f"{'Dataset':<35} {'n':>7} {'mean':>10} {'std':>10}")
print("-" * 60)
for k, row in hps_df.sort_values("mean", ascending=False).iterrows():
    print(f"{display_name(k):<35} {row['n']:>7,} {row['mean']:>10.6f} {row['std']:>10.6f}")

print("\n" + "─" * 60)
print("FID (lower = distribution closer to real data)")
print("─" * 60)
for k, row in fid_df.sort_values("FID").iterrows():
    print(f"{display_name(k):<35} {row['FID']:>10.4f}")


# ─── OVERALL RANKING (main generative models) ────────────────────────────
print("\n" + "─" * 60)
print("OVERALL RANKING — main generative models")
print("─" * 60)

GEN_MODELS = ["flux_1_dev", "sd_1_5", "sd_3_5_large", "sdxl_turbo", "z_image_turbo"]

rank_data = {}
for m in GEN_MODELS:
    rank_data[m] = {"Model": display_name(m)}
    if m in clip_df.index:
        rank_data[m]["CLIP mean"] = clip_df.loc[m, "mean"]
    if m in musiq_df.index:
        rank_data[m]["MUSIQ mean"] = musiq_df.loc[m, "mean"]
    if m in hps_df.index:
        rank_data[m]["HPSv2 mean"] = hps_df.loc[m, "mean"]
    if m in fid_df.index:
        rank_data[m]["FID"] = fid_df.loc[m, "FID"]

rank_df = pd.DataFrame(rank_data).T
rank_df["CLIP rank"]  = ordinal_rank(rank_df["CLIP mean"].astype(float), ascending=False)
rank_df["MUSIQ rank"] = ordinal_rank(rank_df["MUSIQ mean"].astype(float), ascending=False)
rank_df["HPSv2 rank"] = ordinal_rank(rank_df["HPSv2 mean"].astype(float), ascending=False)
rank_df["FID rank"]   = ordinal_rank(rank_df["FID"].astype(float),  ascending=True)
rank_df["avg rank"] = rank_df[["CLIP rank", "MUSIQ rank", "FID rank"]].mean(axis=1)
rank_df = rank_df.sort_values("avg rank")

print(rank_df[["Model", "CLIP mean", "MUSIQ mean", "HPSv2 mean", "FID",
               "CLIP rank", "MUSIQ rank", "FID rank", "avg rank"]].to_string())

# Save the ranking
rank_df.to_csv(OUTPUT_DIR / "model_ranking.csv")
print(f"\n  -> Saved: {OUTPUT_DIR / 'model_ranking.csv'}")

# ─── MATCHED ANALYSIS (PAIRED) ────────────────────────────────────────────────
print("\n" + "─" * 60)
print("MATCHED ANALYSIS (Intersection inpainting vs base)")
print("─" * 60)

MATCHED_PAIRS = [
    ("real_rescaled", "flux_fill_real_rescaled"),
    ("flux_1_dev",    "flux_fill_flux_1_dev"),
    ("sd_3_5_large",  "flux_fill_sd_3_5_large"),
]

matched_clip = get_matched_stats(CLIP_DIR, "mean_score", "_clip.csv", MATCHED_PAIRS)
matched_musiq = get_matched_stats(MUSIQ_DIR, "musiq_score", "_musiq.csv", MATCHED_PAIRS)

if not matched_clip.empty:
    print("\nCLIP Matched Results:")
    print(matched_clip.to_string(index=False))
    matched_clip.to_csv(OUTPUT_DIR / "matched_clip_scores.csv", index=False)

if not matched_musiq.empty:
    print("\nMUSIQ Matched Results:")
    print(matched_musiq.to_string(index=False))
    matched_musiq.to_csv(OUTPUT_DIR / "matched_musiq_scores.csv", index=False)

# ─── GLOBAL MATCHED SUMMARY (5000 IDs reference) ─────────────────────────────
print("\n" + "─" * 60)
print("GLOBAL MATCHED SUMMARY (Filtered by 5000 Inpainting IDs)")
print("─" * 60)

# 1. Take the reference IDs (from any inpainting subset)
ref_file = CLIP_DIR / "flux_fill_real_rescaled_clip.csv"
if ref_file.exists():
    ref_ids = set(pd.read_csv(ref_file)['filename'].apply(lambda x: Path(x).stem))
    # Additionally restrict to the test split
    if test_ids:
        ref_ids = ref_ids.intersection(test_ids)
    print(f"Loaded {len(ref_ids)} reference IDs for matching (filtered by test set).")
    
    global_matched_data = []

    def get_filtered_mean(dir_path: Path, suffix: str, col: str, ref_set: set):
        stats = {}
        for f in dir_path.glob(f"*{suffix}"):
            name = f.stem.replace(suffix.replace(".csv", ""), "")
            df = pd.read_csv(f)
            df['file_id'] = df['filename'].apply(lambda x: Path(x).stem)
            filtered = df[df['file_id'].isin(ref_set)]
            if not filtered.empty:
                stats[name] = filtered[col].mean()
        return stats

    matched_clip_global = get_filtered_mean(CLIP_DIR, "_clip.csv", "mean_score", ref_ids)
    matched_musiq_global = get_filtered_mean(MUSIQ_DIR, "_musiq.csv", "musiq_score", ref_ids)
    
    all_models = sorted(set(matched_clip_global.keys()) | set(matched_musiq_global.keys()))
    
    for m in all_models:
        global_matched_data.append({
            "model": m,
            "display": display_name(m),
            "clip": matched_clip_global.get(m, np.nan),
            "musiq": matched_musiq_global.get(m, np.nan),
            "fid": fid_df.loc[m, "FID"] if m in fid_df.index else np.nan
        })
        
    global_matched_df = pd.DataFrame(global_matched_data).set_index("model")
    
    # Ranking
    valid_mask = global_matched_df["clip"].notna() & global_matched_df["musiq"].notna()
    subset_for_rank = global_matched_df[valid_mask].copy()
    
    subset_for_rank["CLIP rank"]  = ordinal_rank(subset_for_rank["clip"], ascending=False)
    subset_for_rank["MUSIQ rank"] = ordinal_rank(subset_for_rank["musiq"], ascending=False)
    # FID rank only for those who have it
    if subset_for_rank["fid"].notna().any():
        subset_for_rank["FID rank"] = ordinal_rank(subset_for_rank["fid"], ascending=True)
        subset_for_rank["avg rank"] = subset_for_rank[["CLIP rank", "MUSIQ rank", "FID rank"]].mean(axis=1)
    else:
        subset_for_rank["avg rank"] = subset_for_rank[["CLIP rank", "MUSIQ rank"]].mean(axis=1)
        
    subset_for_rank = subset_for_rank.sort_values("avg rank")
    print(subset_for_rank[["display", "clip", "musiq", "fid", "avg rank"]].to_string())
    
    subset_for_rank.to_csv(OUTPUT_DIR / "global_matched_summary.csv")
else:
    print("  [ERROR] Reference file not found. Skipping global matching.")

# ─── PLOTS ─────────────────────────────────────────────────────────────────
print("\n" + "─" * 60)
print("Generating plots...")
print("─" * 60)

plt.rcParams.update({
    "font.family":      "DejaVu Sans",
    "font.size":        11,
    "axes.spines.top":  False,
    "axes.spines.right": False,
    "figure.dpi":       150,
})

ALL_MAIN = ["real", "flux_1_dev", "sd_1_5", "sd_3_5_large", "sdxl_turbo", "z_image_turbo"]
ALL_INP  = ["real_rescaled", "flux_fill_real_rescaled", "flux_fill_flux_1_dev", "flux_fill_sd_3_5_large"]


# ── Plot 1: CLIP + MUSIQ side-by-side (main models) ───────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Image Quality Metrics — Main Generative Models", fontsize=14, fontweight="bold")

for ax, (df, metric, arrow) in zip(axes, [
    (clip_df,  "CLIP Score (↑)",  True),
    (musiq_df, "MUSIQ Score (↑)", True),
]):
    models = [m for m in ALL_MAIN if m in df.index]
    means  = [df.loc[m, "mean"]   for m in models]
    stds   = [df.loc[m, "std"]    for m in models]
    colors = [COLORS.get(m, "#888") for m in models]
    labels = [display_name(m) for m in models]

    bars = ax.bar(range(len(models)), means, yerr=stds, capsize=5,
                  color=colors, alpha=0.85, error_kw={"linewidth": 1.5})
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    ax.set_title(metric, fontsize=12)
    ax.set_ylabel("Score")

    # Annotate with value
    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                f"{val:.2f}", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
out1 = OUTPUT_DIR / "clip_musiq_comparison.png"
plt.savefig(out1, bbox_inches="tight")
plt.close()
print(f"  -> {out1}")


# ── Plot 2: FID bar chart ───────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
fid_sorted = fid_df.sort_values("FID")
models  = fid_sorted.index.tolist()
fids    = fid_sorted["FID"].tolist()
colors  = [COLORS.get(m, "#888") for m in models]
labels  = [display_name(m) for m in models]

bars = ax.barh(range(len(models)), fids, color=colors, alpha=0.85)
ax.set_yticks(range(len(models)))
ax.set_yticklabels(labels, fontsize=10)
ax.set_xlabel("FID (lower = better)")
ax.set_title("Fréchet Inception Distance (FID)\nvs. Real Flickr30k Images", fontweight="bold")
ax.invert_yaxis()

for bar, val in zip(bars, fids):
    ax.text(val + 0.1, bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}", ha="left", va="center", fontsize=9)

plt.tight_layout()
out2 = OUTPUT_DIR / "fid_comparison.png"
plt.savefig(out2, bbox_inches="tight")
plt.close()
print(f"  -> {out2}")


# ── Plot 3: Inpainting comparison ──────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Image Quality Metrics — Inpainting Variants", fontsize=14, fontweight="bold")

for ax, (df, metric) in zip(axes, [
    (clip_df,  "CLIP Score (↑)"),
    (musiq_df, "MUSIQ Score (↑)"),
]):
    models = [m for m in ALL_INP if m in df.index]
    means  = [df.loc[m, "mean"] for m in models]
    stds   = [df.loc[m, "std"]  for m in models]
    colors = [COLORS.get(m, "#888") for m in models]
    labels = [display_name(m) for m in models]

    bars = ax.bar(range(len(models)), means, yerr=stds, capsize=5,
                  color=colors, alpha=0.85, error_kw={"linewidth": 1.5})
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=9)
    ax.set_title(metric, fontsize=12)
    ax.set_ylabel("Score")

    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f"{val:.2f}", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
out3 = OUTPUT_DIR / "inpainting_comparison.png"
plt.savefig(out3, bbox_inches="tight")
plt.close()
print(f"  -> {out3}")


# ── Plot 4: Fourier 1D radial profile ──────────────────────────────────────
fourier_data_dir = ROOT / "quality_assesment" / "fft_analysis" / "data"
profiles_csv = fourier_data_dir / "profiles_1d.csv"

if profiles_csv.exists():
    prof_df = pd.read_csv(profiles_csv)
    fig, ax = plt.subplots(figsize=(12, 6))

    line_styles = {
        "real":                 ("-",  2.5, 1.0,  "#2ecc71"),
        "real_rescaled":        ("-",  2.0, 0.9,  "#27ae60"),
        "flux_1_dev":           ("--", 1.8, 0.85, "#3498db"),
        "sd_1_5":               ("--", 1.8, 0.85, "#e74c3c"),
        "sd_3_5_large":         ("--", 1.8, 0.85, "#e67e22"),
        "sdxl_turbo":           ("--", 1.8, 0.85, "#9b59b6"),
        "z_image_turbo":        ("--", 1.8, 0.85, "#1abc9c"),
        "flux_fill_real_rescaled": (":", 1.5, 0.8, "#16a085"),
        "flux_fill_flux_1_dev": (":", 1.5, 0.8, "#2980b9"),
        "flux_fill_sd_3_5_large": (":", 1.5, 0.8, "#d35400"),
    }

    for col in prof_df.columns:
        profile = prof_df[col].dropna().values
        ls, lw, alpha, color = line_styles.get(col, ("-", 1.2, 0.7, "#888"))
        ax.plot(profile, label=display_name(col), linestyle=ls,
                linewidth=lw, alpha=alpha, color=color)

    ax.set_title("1D Radial Frequency Profile (log magnitude)\nmean over n=1000 image pairs", fontweight="bold")
    ax.set_xlabel("Spatial frequency (low → high)")
    ax.set_ylabel("Log Energy")
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out4 = OUTPUT_DIR / "fourier_1d_profiles.png"
    plt.savefig(out4, bbox_inches="tight", dpi=150)
    plt.close()
    print(f"  -> {out4}")
else:
    print(f"  [SKIP] No profiles_1d.csv found in {fourier_data_dir}")


# ── Save the aggregated statistics ────────────────────────────────────────────────
print("\n" + "─" * 60)
print("Writing aggregated statistics to CSV...")
print("─" * 60)

clip_df.to_csv(OUTPUT_DIR / "summary_clip_scores.csv")
musiq_df.to_csv(OUTPUT_DIR / "summary_musiq_scores.csv")
hps_df.to_csv(OUTPUT_DIR / "summary_hpsv2_scores.csv")
print(f"  -> summaries written to {OUTPUT_DIR}/")

print("\n" + "=" * 60)
print(f"Analysis finished. Results in: {OUTPUT_DIR}")
print("=" * 60)
