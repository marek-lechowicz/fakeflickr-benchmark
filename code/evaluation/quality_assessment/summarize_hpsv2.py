"""Aggregate the per-image HPSv2 scores into the reported per-model means.

Feeds "Dataset quality and generation metrics" (main paper, Table 2).
"""

import os
import pandas as pd

RESULTS_DIR = "/absolute/path/to/FakeFlickr/data/image_quality_scores/results_hpsv2"

def summarize_results():
    if not os.path.exists(RESULTS_DIR):
        print(f"Directory {RESULTS_DIR} not found.")
        return

    csv_files = [f for f in os.listdir(RESULTS_DIR) if f.endswith("_hpsv2_detailed.csv")]
    csv_files.sort()

    summary_data = []

    for csv_file in csv_files:
        model_name = csv_file.replace("_hpsv2_detailed.csv", "")
        file_path = os.path.join(RESULTS_DIR, csv_file)
        
        try:
            df = pd.read_csv(file_path)
            if "mean_score" in df.columns:
                avg_score = df["mean_score"].mean()
                num_images = len(df)
                summary_data.append({
                    "Model": model_name,
                    "Avg HPSv2 Score": avg_score,
                    "Images": num_images
                })
            else:
                print(f"Warning: 'mean_score' column missing in {csv_file}")
        except Exception as e:
            print(f"Error reading {csv_file}: {e}")

    if summary_data:
        df_summary = pd.DataFrame(summary_data)
        # Sort by score descending
        df_summary = df_summary.sort_values(by="Avg HPSv2 Score", ascending=False)
        
        print("\n=== HPSv2 Quality Scores Summary ===")
        print(df_summary.to_string(index=False, float_format="{:.4f}".format))
        print("====================================\n")
    else:
        print("No valid results found to summarize.")

if __name__ == "__main__":
    summarize_results()
