
import numpy as np
import pandas as pd
import os
import warnings
import ast
import time
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from skopt import gp_minimize
from skopt.space import Integer
from data_utils import load_and_split_data

# Ignore warnings
warnings.filterwarnings("ignore")

# ================= User Configuration Area (Modify here to specify re-run target) =================
TARGET_SPLIT = 'A'  # Scheme
TARGET_METHOD = 'AL'  # Method
TARGET_REPEAT = 3  # Repeat number
TARGET_POINTS_ADDED = 10  # Time point to re-run

# ================= Directory Settings =================
SOURCE_LOG_DIR = "results_final/logs"
RERUN_ROOT = "results_rerun"

base_log_dir = os.path.join(RERUN_ROOT, "logs")
base_pred_dir = os.path.join(RERUN_ROOT, "predictions")
base_opt_log_dir = os.path.join(RERUN_ROOT, "opt_logs")

for d in [base_log_dir, base_pred_dir, base_opt_log_dir]:
    if not os.path.exists(d):
        os.makedirs(d)


# ================= Model Definition (Consistent) =================
class MyMLPRegressor:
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


# ================= Global Context Variables =================
context_train_x = None
context_train_y = None
context_test_x = None
context_test_y = None
context_log_file = None
context_iter_counter = 0


# ================= Bayesian Optimization Objective Function =================
def objective(params):
    global context_iter_counter
    hidden_size1, hidden_size2, hidden_size3 = params

    # Train model
    clf = MyMLPRegressor(hidden_size1, hidden_size2, hidden_size3)
    clf.fit(context_train_x, context_train_y)
    y_predict = clf.predict(context_test_x)

    # Calculate R2
    r2 = r2_score(context_test_y, y_predict)

    # Log record

    log_msg = f"Iter: {context_iter_counter}, R2: {r2:.5f}, Params: ({hidden_size1}, {hidden_size2}, {hidden_size3})"

    if context_log_file:
        with open(context_log_file, 'a', encoding='utf-8') as f:
            f.write(log_msg + '\n')

    context_iter_counter += 1
    return -r2


# ================= Main Logic =================
def run_rerun():
    global context_train_x, context_train_y, context_test_x, context_test_y
    global context_log_file, context_iter_counter

    print(
        f"=== Starting Re-run (Strict Order Mode): {TARGET_SPLIT}-{TARGET_METHOD}-Rep{TARGET_REPEAT} @ Step {TARGET_POINTS_ADDED} ===")

    # 1. Read original log
    source_log_filename = f"{TARGET_SPLIT}_{TARGET_METHOD}_{TARGET_REPEAT}.xlsx"
    source_log_path = os.path.join(SOURCE_LOG_DIR, source_log_filename)

    if not os.path.exists(source_log_path):
        raise FileNotFoundError(f"Cannot find original log file: {source_log_path}")

    df_log = pd.read_excel(source_log_path)

    if TARGET_POINTS_ADDED not in df_log['Points_Added'].values:
        raise ValueError(f"Target point {TARGET_POINTS_ADDED} does not exist in log.")

    # 2. Load base data
    data = load_and_split_data(TARGET_SPLIT)

    x_train = data['x_paper'].copy()  # Base literature data
    y_train = data['y_paper'].copy()
    x_test = data['x_test']
    y_test = data['y_test']
    y_scaler = data['y_scaler']

    x_pool_all = data['x_pool']  # All data in original pool
    y_pool_all = data['y_pool']
    pool_indices_original = data['pool_indices_original']  # Index table corresponding to 0-89

    # 3. Strictly Reconstruct Training Set in Time Order
    print("Strictly reconstructing dataset in addition order...")

    # Filter all records up to current node, sorted by Points_Added ascending
    # Ensure Batch 1 enters first, Batch 2 later, order absolutely cannot be wrong
    history_rows = df_log[df_log['Points_Added'] <= TARGET_POINTS_ADDED].sort_values('Points_Added')

    indices_accumulated = []

    for idx, row in history_rows.iterrows():
        val = row['Added_Indices']
        if val == "Initial":
            continue

        # Parse index list, e.g., [42, 10, 5]
        # Note: The order within this list is also meaningful (order selected by AL/RS)
        try:
            batch_indices = ast.literal_eval(str(val))
        except:
            print(f"Cannot parse: {val}")
            continue

        indices_accumulated.extend(batch_indices)

        # Extract data one by one and append
        # Cannot use boolean indexing, must use loop or specified order indexing
        batch_x_list = []
        batch_y_list = []

        for original_idx in batch_indices:
            # Find position of this index in pool_indices_original
            # np.where returns (array([pos]),)
            pos = np.where(pool_indices_original == original_idx)[0][0]

            batch_x_list.append(x_pool_all[pos])
            batch_y_list.append(y_pool_all[pos])

        # Convert to numpy array
        batch_x_arr = np.array(batch_x_list)
        batch_y_arr = np.array(batch_y_list)

        # Vertically stack (maintains vstack behavior from run_all_experiments.py)
        x_train = np.vstack([x_train, batch_x_arr])
        y_train = np.vstack([y_train, batch_y_arr])

    print(f" -> Reconstruction completed: Train Size = {len(x_train)} (Paper + {len(indices_accumulated)} Exp)")

    # 4. Set optimization context
    context_train_x = x_train
    context_train_y = y_train
    context_test_x = x_test
    context_test_y = y_test
    context_iter_counter = 0

    opt_log_filename = f"Opt_Split-{TARGET_SPLIT}_Method-{TARGET_METHOD}_Rep-{TARGET_REPEAT}_Step-{TARGET_POINTS_ADDED}.txt"
    context_log_file = os.path.join(base_opt_log_dir, opt_log_filename)

    with open(context_log_file, 'w', encoding='utf-8') as f:
        f.write(
            f"Rerun Optimization Log for {TARGET_SPLIT}-{TARGET_METHOD}-Rep{TARGET_REPEAT} at Step {TARGET_POINTS_ADDED}\n")
        f.write("Iteration, R2_Test, Hidden_Layers\n")
        f.write("-" * 50 + "\n")

    # 5. Execute Bayesian Optimization

    print("\nStarting Bayesian Optimization (200 rounds)...")
    space = [Integer(10, 50, name='h1'), Integer(10, 40, name='h2'), Integer(5, 30, name='h3')]

    res = gp_minimize(objective, space, n_calls=200, random_state=42, n_jobs=-1)

    best_params = res.x
    best_r2_opt = -res.fun

    with open(context_log_file, 'a', encoding='utf-8') as f:
        f.write("\n" + "=" * 30 + "\n")
        f.write(f"BEST RESULT THIS RERUN:\n")
        f.write(f"Best Params: {tuple(best_params)}\n")
        f.write(f"Best R2 Score: {best_r2_opt:.5f}\n")
        f.write("=" * 30 + "\n")

    print(f" -> Optimization completed. Best Params: {best_params}, R2: {best_r2_opt:.5f}")

    # 6. Final training and saving
    model = MyMLPRegressor(*best_params)
    model.fit(x_train, y_train)

    # Predict & inverse normalize
    y_pred_test_real = y_scaler.inverse_transform(model.predict(x_test))
    y_test_real = y_scaler.inverse_transform(y_test)
    y_pred_train_real = y_scaler.inverse_transform(model.predict(x_train))
    y_train_real = y_scaler.inverse_transform(y_train)

    # Save .npz
    save_subdir = os.path.join(base_pred_dir, f"{TARGET_SPLIT}_{TARGET_METHOD}_Rep{TARGET_REPEAT}")
    if not os.path.exists(save_subdir):
        os.makedirs(save_subdir)

    npz_path = os.path.join(save_subdir, f"step_{TARGET_POINTS_ADDED}.npz")
    np.savez(
        npz_path,
        y_test=y_test_real,
        y_pred=y_pred_test_real,
        y_train=y_train_real,
        y_pred_train=y_pred_train_real,
        best_params=best_params
    )

    # Calculate metrics and save .xlsx (single row record)
    r2_test_avg = r2_score(y_test_real, y_pred_test_real)
    r2_train_avg = r2_score(y_train_real, y_pred_train_real)

    log_entry = {
        'Split': TARGET_SPLIT,
        'Method': TARGET_METHOD,
        'Repeat': TARGET_REPEAT,
        'Points_Added': TARGET_POINTS_ADDED,
        'R2_Test_Avg': r2_test_avg,
        'R2_Train_Avg': r2_train_avg,
        'Best_Hidden_Layers': str(tuple(best_params)),
        # ... Add other metrics as needed
    }

    log_save_filename = f"{TARGET_SPLIT}_{TARGET_METHOD}_{TARGET_REPEAT}_{TARGET_POINTS_ADDED}.xlsx"
    pd.DataFrame([log_entry]).to_excel(os.path.join(base_log_dir, log_save_filename), index=False)

    print(f"=== Re-run completed, results saved ===")


if __name__ == "__main__":
    run_rerun()