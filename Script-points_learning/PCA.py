import pandas as pd
import numpy as np
import os
import ast
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from data_utils import load_and_split_data

# ================= User Configuration Area =================
TARGET_SPLIT = 'A'  # Scheme
TARGET_METHOD = 'AL'  # Method
TARGET_REPEAT = 2  # Repeat number
SOURCE_LOG_DIR = "results_final/logs"

# Feature column names (corresponding to column order in data_utils)
FEATURE_NAMES = ['Power', 'Flow', 'Gap', 'Length']


def calculate_pca_full_details():
    print(f"=== PCA Complete Analysis (PC1 & PC2 & Contribution Ratios) ===")
    print(f"=== Configuration: {TARGET_SPLIT}-{TARGET_METHOD}-Rep{TARGET_REPEAT} ===")
    print(f"=== Process: MinMax data -> Inverse normalization (Raw) -> StandardScaler -> PCA ===\n")

    # 1. Read log file
    log_filename = f"{TARGET_SPLIT}_{TARGET_METHOD}_{TARGET_REPEAT}.xlsx"
    log_path = os.path.join(SOURCE_LOG_DIR, log_filename)

    if not os.path.exists(log_path):
        raise FileNotFoundError(f"Cannot find log file: {log_path}")

    df_log = pd.read_excel(log_path)
    steps = sorted(df_log['Points_Added'].unique())

    # 2. Load base data (MinMax normalized state)
    data = load_and_split_data(TARGET_SPLIT)

    x_scaler = data['x_scaler']
    x_paper_norm = data['x_paper']
    x_pool_norm = data['x_pool']
    pool_indices_original = data['pool_indices_original']

    # 3. Inverse normalization: restore to original physical values
    x_paper_raw = x_scaler.inverse_transform(x_paper_norm)
    x_pool_raw = x_scaler.inverse_transform(x_pool_norm)

    # Set up print header
    # P1_xxx represents Loading of feature xxx under PC1
    # V_PC1 represents variance ratio of PC1
    header = (
        f"{'Step':<6} | "
        f"{'V_PC1(%)':<9} {'V_PC2(%)':<9} | "
        f"{'P1_Power':<9} {'P1_Flow':<9} {'P1_Gap':<9} {'P1_Len':<9} | "
        f"{'P2_Power':<9} {'P2_Flow':<9} {'P2_Gap':<9} {'P2_Len':<9}"
    )
    print(header)
    print("-" * len(header))

    # 4. Loop through each point addition stage
    for step in steps:
        # --- (A) Reconstruct training set for current Step ---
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

        # Extract data (Raw)
        added_x_list = []
        for original_idx in indices_accumulated:
            if original_idx in pool_indices_original:
                pos = np.where(pool_indices_original == original_idx)[0][0]
                added_x_list.append(x_pool_raw[pos])

        # Merge (Raw Data)
        if len(added_x_list) > 0:
            current_x_train_raw = np.vstack([x_paper_raw, np.array(added_x_list)])
        else:
            current_x_train_raw = x_paper_raw.copy()

        # --- (B) Standardization (StandardScaler) ---
        std_scaler = StandardScaler()
        current_x_train_std = std_scaler.fit_transform(current_x_train_raw)

        # --- (C) Calculate PCA (2 principal components)  ---
        pca = PCA(n_components=2)
        pca.fit(current_x_train_std)

        # Get variance ratios (convert to percentage)
        ratios = pca.explained_variance_ratio_ * 100

        # Get Loadings (absolute values)
        # components_[0] is PC1, components_[1] is PC2
        loadings_pc1 = pca.components_[0]
        loadings_pc2 = pca.components_[1]

        # --- (D) Format and print ---
        row_str = (
            f"{step:<6} | "
            f"{ratios[0]:<9.2f} {ratios[1]:<9.2f} | "
            f"{loadings_pc1[0]:<9.4f} {loadings_pc1[1]:<9.4f} {loadings_pc1[2]:<9.4f} {loadings_pc1[3]:<9.4f} | "
            f"{loadings_pc2[0]:<9.4f} {loadings_pc2[1]:<9.4f} {loadings_pc2[2]:<9.4f} {loadings_pc2[3]:<9.4f}"
        )
        print(row_str)

    print("-" * len(header))
    print("Note: Loadings have been taken as absolute values, reflecting feature contribution size to principal components.")


if __name__ == "__main__":
    calculate_pca_full_details()