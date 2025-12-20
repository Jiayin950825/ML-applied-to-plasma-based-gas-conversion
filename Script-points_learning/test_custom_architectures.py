import numpy as np
import pandas as pd
import os
import warnings
import ast
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from data_utils import load_and_split_data

# Ignore warnings
warnings.filterwarnings("ignore")

# ================= 1. User Configuration Area =================
TARGET_SPLIT = 'A'  # Scheme
TARGET_METHOD = 'RS'  # Method
TARGET_REPEAT = 3  # Repeat number
TARGET_POINTS_ADDED = 45  # Time point to re-run

# Specify a batch of network architectures (h1, h2, h3)
ARCHITECTURES_TO_TEST = [
    (12, 39, 11),

]

SOURCE_LOG_DIR = "results_final/logs"
OUTPUT_DIR = "custom_test_results"

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)


# ================= 2. Model Definition (Strictly Restored) =================
class MyMLPRegressor:
    # Default random_state must be 1
    def __init__(self, hidden_size1, hidden_size2, hidden_size3, random_state=1):
        self.model = MLPRegressor(
            hidden_layer_sizes=(hidden_size1, hidden_size2, hidden_size3),
            solver='lbfgs', activation='relu', alpha=1e-4,
            random_state=random_state, max_iter=4000,
            learning_rate='invscaling'
        )

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)


# ================= 3. Main Logic =================
def run_custom_test():
    print(f"=== Restoring Experimental State: {TARGET_SPLIT}-{TARGET_METHOD}-Rep{TARGET_REPEAT} @ Step {TARGET_POINTS_ADDED} ===")

    # --- A. Data Loading ---
    source_log_filename = f"{TARGET_SPLIT}_{TARGET_METHOD}_{TARGET_REPEAT}.xlsx"
    source_log_path = os.path.join(SOURCE_LOG_DIR, source_log_filename)

    if not os.path.exists(source_log_path):
        print(f"❌ Error: Cannot find original log file {source_log_path}")
        return

    df_log = pd.read_excel(source_log_path)

    # Load base data
    data = load_and_split_data(TARGET_SPLIT)

    # Initial training set (literature data)
    x_train = data['x_paper'].copy()
    y_train = data['y_paper'].copy()

    # Validation set
    x_test = data['x_test']
    y_test = data['y_test']
    y_scaler = data['y_scaler']

    # Experimental data pool
    x_pool_all = data['x_pool']
    y_pool_all = data['y_pool']
    pool_indices_original = data['pool_indices_original']

    # --- B. Strictly Reconstruct Training Set in Time Order ---
    # Filter records <= target point, sorted by addition order
    history_rows = df_log[df_log['Points_Added'] <= TARGET_POINTS_ADDED].sort_values('Points_Added')

    indices_count = 0
    for idx, row in history_rows.iterrows():
        val = row['Added_Indices']
        if val == "Initial":
            continue

        try:
            # Parse index list (maintain order within list)
            batch_indices = ast.literal_eval(str(val))

            # Append one by one, ensuring physical memory row order is exactly the same as original experiment
            for original_idx in batch_indices:
                # Find corresponding data row in original pool
                pos = np.where(pool_indices_original == original_idx)[0][0]

                # Vertically stack to end of x_train
                x_train = np.vstack([x_train, x_pool_all[pos]])
                y_train = np.vstack([y_train, y_pool_all[pos]])
                indices_count += 1
        except Exception as e:
            print(f"Parsing error: {val}, {e}")
            continue

    print(f"Dataset reconstruction completed: Base({len(data['x_paper'])}) + Added({indices_count}) = Total({len(x_train)})")
    print("-" * 50)

    # --- C. Loop Testing Network Architectures ---
    results = []

    # Prepare true values (for metric calculation)
    y_test_real = y_scaler.inverse_transform(y_test)

    for arch in ARCHITECTURES_TO_TEST:
        h1, h2, h3 = arch
        print(f"Testing architecture: ({h1}, {h2}, {h3})...")

        # Initialize model (using random_state=1)
        model = MyMLPRegressor(h1, h2, h3, random_state=1)
        model.fit(x_train, y_train)

        # Predict
        y_pred_norm = model.predict(x_test)
        y_pred_real = y_scaler.inverse_transform(y_pred_norm)

        # --- Calculate Detailed Metrics ---

        # 1. Average of outputs
        r2_avg = r2_score(y_test_real, y_pred_real)
        mae_avg = mean_absolute_error(y_test_real, y_pred_real)
        rmse_avg = np.sqrt(mean_squared_error(y_test_real, y_pred_real))

        # 2. CO2 Conversion (idx 0)
        r2_conv = r2_score(y_test_real[:, 0], y_pred_real[:, 0])
        mae_conv = mean_absolute_error(y_test_real[:, 0], y_pred_real[:, 0])
        rmse_conv = np.sqrt(mean_squared_error(y_test_real[:, 0], y_pred_real[:, 0]))

        # 3. Energy Efficiency (idx 1)
        r2_eff = r2_score(y_test_real[:, 1], y_pred_real[:, 1])
        mae_eff = mean_absolute_error(y_test_real[:, 1], y_pred_real[:, 1])
        rmse_eff = np.sqrt(mean_squared_error(y_test_real[:, 1], y_pred_real[:, 1]))

        results.append({
            'Structure': str(arch),
            # Average
            'R2_Mean': r2_avg,
            'MAE_Mean': mae_avg,
            'RMSE_Mean': rmse_avg,
            # Conversion
            'R2_Conv': r2_conv,
            'MAE_Conv': mae_conv,
            'RMSE_Conv': rmse_conv,
            # Efficiency
            'R2_Eff': r2_eff,
            'MAE_Eff': mae_eff,
            'RMSE_Eff': rmse_eff
        })

    # --- D. Output and Save  ---
    df_results = pd.DataFrame(results)

    # Format output to console
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 1000)
    pd.set_option('display.float_format', lambda x: '%.5f' % x)

    print("\n=== Detailed Test Results ===")
    print(df_results.to_string(index=False))



if __name__ == "__main__":
    run_custom_test()