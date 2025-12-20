import pandas as pd
import numpy as np
import os
import ast
from scipy.stats import pearsonr
from data_utils import load_and_split_data

# ================= User Configuration Area =================
TARGET_SPLIT = 'A'  # Scheme
TARGET_METHOD = 'AL'  # Method
TARGET_REPEAT = 2  # Repeat number
SOURCE_LOG_DIR = "results_final/logs"

# Column name definitions
INPUT_NAMES = ['Power', 'Flow', 'Gap', 'Length']
OUTPUT_NAMES = ["Conversion", "Energy eff"]


def calculate_pcc_percentage_evolution():
    print(f"=== PCC Relative Influence Percentage Analysis (Normalized to 100%) ===")
    print(f"=== Configuration: {TARGET_SPLIT}-{TARGET_METHOD}-Rep{TARGET_REPEAT} ===")
    print(f"=== Logic:|PCC_i| / Sum(|PCC|) * 100% ===\n")

    # 1. Read log file
    log_filename = f"{TARGET_SPLIT}_{TARGET_METHOD}_{TARGET_REPEAT}.xlsx"
    log_path = os.path.join(SOURCE_LOG_DIR, log_filename)

    if not os.path.exists(log_path):
        raise FileNotFoundError(f"Cannot find log file: {log_path}")

    df_log = pd.read_excel(log_path)
    steps = sorted(df_log['Points_Added'].unique())

    # 2. Load base data
    data = load_and_split_data(TARGET_SPLIT)

    x_scaler = data['x_scaler']
    y_scaler = data['y_scaler']

    x_paper_norm = data['x_paper']
    y_paper_norm = data['y_paper']
    x_pool_norm = data['x_pool']
    y_pool_norm = data['y_pool']
    pool_indices_original = data['pool_indices_original']

    # 3. Inverse normalization
    x_paper_raw = x_scaler.inverse_transform(x_paper_norm)
    y_paper_raw = y_scaler.inverse_transform(y_paper_norm)
    x_pool_raw = x_scaler.inverse_transform(x_pool_norm)
    y_pool_raw = y_scaler.inverse_transform(y_pool_norm)

    # Store results
    results = {}

    # 4. Loop through each point addition stage
    for step in steps:
        # --- Reconstruct dataset ---
        history_rows = df_log[df_log['Points_Added'] <= step].sort_values('Points_Added')

        indices_accumulated = []
        for idx, row in history_rows.iterrows():
            val = row['Added_Indices']
            if val == "Initial":
                continue
            try:
                batch_indices = ast.literal_eval(str(val))
                indices_accumulated.extend(batch_indices)
            except:
                continue

        added_x_list = []
        added_y_list = []

        for original_idx in indices_accumulated:
            if original_idx in pool_indices_original:
                pos = np.where(pool_indices_original == original_idx)[0][0]
                added_x_list.append(x_pool_raw[pos])
                added_y_list.append(y_pool_raw[pos])

        if len(added_x_list) > 0:
            current_x = np.vstack([x_paper_raw, np.array(added_x_list)])
            current_y = np.vstack([y_paper_raw, np.array(added_y_list)])
        else:
            current_x = x_paper_raw.copy()
            current_y = y_paper_raw.copy()

        # --- Calculate PCC and normalize ---

        # Temporarily store raw PCC for this step
        raw_pcc_conv = []
        raw_pcc_eff = []

        # 1. Calculate raw PCC for Conversion
        for i in range(4):
            r, _ = pearsonr(current_x[:, i], current_y[:, 0])
            raw_pcc_conv.append(abs(r))  # Take absolute value

        # 2. Calculate raw PCC for Efficiency
        for i in range(4):
            r, _ = pearsonr(current_x[:, i], current_y[:, 1])
            raw_pcc_eff.append(abs(r))  # Take absolute value

        # 3. Normalization
        sum_conv = sum(raw_pcc_conv)
        sum_eff = sum(raw_pcc_eff)

        # Prevent denominator being 0 (rare cases)
        if sum_conv == 0: sum_conv = 1e-9
        if sum_eff == 0: sum_eff = 1e-9

        pct_conv = [(x / sum_conv * 100) for x in raw_pcc_conv]
        pct_eff = [(x / sum_eff * 100) for x in raw_pcc_eff]

        results[step] = {'conv': pct_conv, 'eff': pct_eff}

    # 5. Print result table 1: Conversion
    print(f"\nTarget 1: {OUTPUT_NAMES[0]} (Influence %)")
    header = f"{'Step':<6} | {'Power(%)':<10} {'Flow(%)':<10} {'Gap(%)':<10} {'Length(%)':<10}"
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    for step in steps:
        vals = results[step]['conv']
        # Print keeping 1 decimal place, consistent with pie chart logic
        print(f"{step:<6} | {vals[0]:<10.1f} {vals[1]:<10.1f} {vals[2]:<10.1f} {vals[3]:<10.1f}")

    # 6. Print result table 2: Energy efficiency
    print(f"\n{'=' * 50}")
    print(f"\nTarget 2: {OUTPUT_NAMES[1]} (Influence %)")
    header = f"{'Step':<6} | {'Power(%)':<10} {'Flow(%)':<10} {'Gap(%)':<10} {'Length(%)':<10}"
    print("-" * len(header))
    print(header)
    print("-" * len(header))

    for step in steps:
        vals = results[step]['eff']
        print(f"{step:<6} | {vals[0]:<10.1f} {vals[1]:<10.1f} {vals[2]:<10.1f} {vals[3]:<10.1f}")

    print("\nNote: PCC taken as absolute values and normalized, sum of four values in each row approximately 100%.")


if __name__ == "__main__":
    calculate_pcc_percentage_evolution()