import numpy as np
import pandas as pd
import os
import warnings
import ast
import itertools
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from data_utils import load_and_split_data

# Ignore warnings
warnings.filterwarnings("ignore")

# ================= 1. User Configuration Area =================
TARGET_SPLIT = 'A'  # Scheme
TARGET_METHOD = 'AL'  # Method
TARGET_REPEAT = 2  # Repeat number
TARGET_POINTS_ADDED = 55  # Time point to re-run

# Best base structure
BASE_ARCH = (46, 12, 5)

BASE_LR = 1e-4

SOURCE_LOG_DIR = "results_final/logs"
OUTPUT_DIR = "sensitivity_test_results"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)


# ================= 2. Model Definition =================
class MyMLPRegressor:

    def __init__(self, hidden_sizes, lr_init=1e-4, random_state=1):
        self.model = MLPRegressor(
            hidden_layer_sizes=hidden_sizes,
            solver='lbfgs',
            activation='relu',
            alpha=1e-4,
            random_state=random_state,
            max_iter=4000,
            learning_rate='invscaling',
            learning_rate_init=lr_init  # Explicitly pass learning rate
        )

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)


# ================= 3. Helper Function: Generate Parameter Variation Ranges =================
def get_layer_variations(base_val):
    """
    Generate integer variation values of ±10% and ±20%
    """
    percentages = [-0.20, -0.10, 0.0, 0.10, 0.20]
    variations = set()
    for p in percentages:
        # Calculate and round to integer
        val = int(round(base_val * (1 + p)))
        if val > 0:
            variations.add(val)
    return sorted(list(variations))


def generate_test_params():
    """
    Generate all test combinations needed
    """
    # 1. Neuron variations
    h1_opts = get_layer_variations(BASE_ARCH[0])
    h2_opts = get_layer_variations(BASE_ARCH[1])
    h3_opts = get_layer_variations(BASE_ARCH[2])

    # 2. Learning rate variations (one order of magnitude up and down)
    lr_opts = [BASE_LR * 0.1, BASE_LR, BASE_LR * 10.0]  # [0.0001, 0.001, 0.01]

    # 3. Combine all cases
    # Use itertools.product to generate Cartesian product
    combinations = list(itertools.product(h1_opts, h2_opts, h3_opts, lr_opts))

    print(f"Base architecture: {BASE_ARCH}, Base LR: {BASE_LR}")
    print(f"H1 variation range: {h1_opts}")
    print(f"H2 variation range: {h2_opts}")
    print(f"H3 variation range: {h3_opts}")
    print(f"LR variation range: {lr_opts}")
    print(f"Total test combinations generated: {len(combinations)} 组")

    return combinations


# ================= 4. Main Logic =================
def run_sensitivity_test():
    print(f"=== Starting Sensitivity Analysis: {TARGET_SPLIT}-{TARGET_METHOD}-Rep{TARGET_REPEAT} @ Step {TARGET_POINTS_ADDED} ===")

    # --- A. Data Loading  ---
    source_log_filename = f"{TARGET_SPLIT}_{TARGET_METHOD}_{TARGET_REPEAT}.xlsx"
    source_log_path = os.path.join(SOURCE_LOG_DIR, source_log_filename)

    if not os.path.exists(source_log_path):
        print(f"❌ Error: Cannot find original log file {source_log_path}")
        return

    df_log = pd.read_excel(source_log_path)

    # Load base data
    data = load_and_split_data(TARGET_SPLIT)
    x_train = data['x_paper'].copy()
    y_train = data['y_paper'].copy()
    x_test = data['x_test']
    y_test = data['y_test']
    y_scaler = data['y_scaler']
    x_pool_all = data['x_pool']
    y_pool_all = data['y_pool']
    pool_indices_original = data['pool_indices_original']

    # --- B. Reconstruct Training Set ---
    history_rows = df_log[df_log['Points_Added'] <= TARGET_POINTS_ADDED].sort_values('Points_Added')

    indices_count = 0
    for idx, row in history_rows.iterrows():
        val = row['Added_Indices']
        if val == "Initial":
            continue
        try:
            batch_indices = ast.literal_eval(str(val))
            for original_idx in batch_indices:
                pos = np.where(pool_indices_original == original_idx)[0][0]
                x_train = np.vstack([x_train, x_pool_all[pos]])
                y_train = np.vstack([y_train, y_pool_all[pos]])
                indices_count += 1
        except Exception as e:
            print(f"Parsing error: {val}, {e}")
            continue

    print(f"Dataset reconstruction completed: Total({len(x_train)})")
    print("-" * 50)

    # --- C. Batch Testing ---
    combinations = generate_test_params()
    results = []
    y_test_real = y_scaler.inverse_transform(y_test)

    total_runs = len(combinations)

    print("Starting batch training and evaluation...")

    for i, (h1, h2, h3, lr) in enumerate(combinations):
        current_arch = (h1, h2, h3)

        # Show progress, print every 20 to avoid flooding screen
        if i % 20 == 0 or i == total_runs - 1:
            print(f"Processing {i + 1}/{total_runs}: Arch={current_arch}, LR={lr}")

        # Initialize model
        model = MyMLPRegressor(hidden_sizes=current_arch, lr_init=lr, random_state=1)
        model.fit(x_train, y_train)

        # Predict
        y_pred_norm = model.predict(x_test)
        y_pred_real = y_scaler.inverse_transform(y_pred_norm)

        # Calculate metrics
        # 1. Overall average
        r2_avg = r2_score(y_test_real, y_pred_real)
        mae_avg = mean_absolute_error(y_test_real, y_pred_real)
        rmse_avg = np.sqrt(mean_squared_error(y_test_real, y_pred_real))

        # 2. Conversion (idx 0)
        r2_conv = r2_score(y_test_real[:, 0], y_pred_real[:, 0])
        mae_conv = mean_absolute_error(y_test_real[:, 0], y_pred_real[:, 0])
        rmse_conv = np.sqrt(mean_squared_error(y_test_real[:, 0], y_pred_real[:, 0]))

        # 3. Efficiency (idx 1)
        r2_eff = r2_score(y_test_real[:, 1], y_pred_real[:, 1])
        mae_eff = mean_absolute_error(y_test_real[:, 1], y_pred_real[:, 1])
        rmse_eff = np.sqrt(mean_squared_error(y_test_real[:, 1], y_pred_real[:, 1]))

        results.append({
            'Structure': str(current_arch),
            'LR': lr,
            'R2_Mean': r2_avg,
            'MAE_Mean': mae_avg,
            'RMSE_Mean': rmse_avg,
            'R2_Conv': r2_conv,
            'MAE_Conv': mae_conv,
            'RMSE_Conv': rmse_conv,
            'R2_Eff': r2_eff,
            'MAE_Eff': mae_eff,
            'RMSE_Eff': rmse_eff
        })

    # --- D. Organize and Output ---
    df_results = pd.DataFrame(results)

    # Sort by R2_Mean descending, to easily see which is best
    df_results = df_results.sort_values(by='R2_Mean', ascending=False)

    # Format output settings
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    pd.set_option('display.max_rows', 100)
    pd.set_option('display.float_format', lambda x: '%.5f' % x)

    # Specify column order
    cols = ['Structure', 'LR',
            'R2_Mean', 'MAE_Mean', 'RMSE_Mean',
            'R2_Conv', 'MAE_Conv', 'RMSE_Conv',
            'R2_Eff', 'MAE_Eff', 'RMSE_Eff']

    df_results = df_results[cols]

    print("\n=== Sensitivity Test Results  (Top 20) ===")
    print(df_results.head(20).to_string(index=False))

    # Save complete Excel
    out_filename = f"Sensitivity_{TARGET_SPLIT}_{TARGET_METHOD}_Step{TARGET_POINTS_ADDED}.xlsx"
    out_path = os.path.join(OUTPUT_DIR, out_filename)
    df_results.to_excel(out_path, index=False)
    print(f"\nComplete results saved to: {out_path}")


if __name__ == "__main__":
    run_sensitivity_test()