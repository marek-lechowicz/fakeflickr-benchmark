"""Compare the mirror and distinct training scenarios.

Implements "Validation of the paired design" (main paper): the two-sample t-test over
per-run mean AUC that shows detectors do not exploit semantic shortcuts
(0.750 distinct vs. 0.747 mirror, p = 0.20).
"""

import pandas as pd
import numpy as np
import os
from scipy import stats
import tabulate  # noqa: F401  -- required at runtime by DataFrame.to_markdown()

SEMANTICS_DIR = os.path.dirname(os.path.abspath(__file__))

def load_results(path):
    files = sorted([f for f in os.listdir(path) if f.endswith('.csv')])
    dfs = []
    order_info = None
    for f in files:
        df = pd.read_csv(os.path.join(path, f), index_col=0)
        dfs.append(df)
        if order_info is None:
            order_info = (df.index.tolist(), df.columns.tolist())
    return dfs, order_info

def analyze():
    path_a = os.path.join(SEMANTICS_DIR, 'A')
    path_b = os.path.join(SEMANTICS_DIR, 'B')
    
    dfs_a, order_a = load_results(path_a)
    dfs_b, order_b = load_results(path_b)
    
    if not dfs_a or not dfs_b:
        print("No CSV files in folders A or B.")
        return

    # Use the first CSV as the master order
    rows_order, cols_order = order_a

    # Calculate means for each set
    # We use groupby(level=0) but then reindex to preserve original order
    mean_a = pd.concat(dfs_a).groupby(level=0).mean().reindex(index=rows_order, columns=cols_order)
    mean_b = pd.concat(dfs_b).groupby(level=0).mean().reindex(index=rows_order, columns=cols_order)
    
    # Global average score for each run
    scores_a = [df.values.mean() for df in dfs_a]
    scores_b = [df.values.mean() for df in dfs_b]
    
    avg_a = np.mean(scores_a)
    avg_b = np.mean(scores_b)
    
    std_a = np.std(scores_a)
    std_b = np.std(scores_b)
    
    # Statistical test (t-test)
    t_stat, p_value = stats.ttest_ind(scores_a, scores_b)
    
    if p_value < 0.05:
        significance = "The results are STATISTICALLY SIGNIFICANTLY different (p < 0.05)."
        if avg_b > avg_a:
            comparison = "The results in B are HIGHER than in A."
        else:
            comparison = "The results in A are HIGHER than in B."
    else:
        significance = "No statistically significant difference (p >= 0.05)."
        comparison = "The results are comparable."

    print("=== Analysis Results ===")
    print(f"Mean A: {avg_a:.4f} (std: {std_a:.4f})")
    print(f"Mean B: {avg_b:.4f} (std: {std_b:.4f})")
    print(f"Difference (B - A): {avg_b - avg_a:.4f}")
    print(f"p-value: {p_value:.4f}")
    print(significance)
    print(comparison)
    
    # Save to Markdown
    diff_matrix = mean_b - mean_a
    
    with open(os.path.join(SEMANTICS_DIR, 'analysis.md'), 'w') as f:
        f.write("# Results analysis: Mirror (A) vs Distinct (B)\n\n")
        f.write("## 1. Statistical Summary\n\n")
        f.write("| Metric | Set A (mirror) | Set B (distinct) | Difference (B - A) |\n")
        f.write("| :--- | :---: | :---: | :---: |\n")
        f.write(f"| **Mean AUC** | {avg_a:.4f} | {avg_b:.4f} | **{avg_b - avg_a:+.4f}** |\n")
        f.write(f"| **Std. deviation** | {std_a:.4f} | {std_b:.4f} | - |\n")
        f.write(f"| **p-value** | - | - | **{p_value:.4f}** |\n\n")
        f.write(f"> [!NOTE]\n")
        f.write(f"> **Conclusion:** {significance} {comparison}\n\n")
        f.write("---\n\n")
        f.write("## 2. Per-cell differences (B - A)\n\n")
        f.write("The table lists the differences per model and per test scenario (order preserved from the source files).\n\n")
        
        # Format the matrix as MD table
        md_table = diff_matrix.to_markdown()
        f.write(md_table)
        f.write("\n\n---\n*Generated automatically by analyze_results.py*")

    print(f"\nResults written to {os.path.join(SEMANTICS_DIR, 'analysis.md')}")

if __name__ == "__main__":
    analyze()
