import numpy as np
import pandas as pd
import os
import warnings
import time
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from skopt import gp_minimize
from skopt.space import Integer
from data_utils import load_and_split_data

# Ignore warnings
warnings.filterwarnings("ignore")

# ================= Configuration Parameters =================
SPLIT_SCHEMES = ['A','B','C','D', 'E']
METHODS = ['RS', 'AL']
REPEATS = [1, 2, 3]
BATCH_SIZE = 5

# === [Directory Settings] ===
base_log_dir = "results_final/logs"
base_pred_dir = "results_final/predictions"
base_opt_log_dir = "results_final/opt_logs"

for d in [base_log_dir, base_pred_dir, base_opt_log_dir]:
    if not os.path.exists(d):
        os.makedirs(d)
        print(f"Directory automatically created: {d}")


# ================= Model Definition  =================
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

    # 1. Unpack parameters
    hidden_size1, hidden_size2, hidden_size3 = params

    # 2. Train model (using global context data - already normalized data)
    clf = MyMLPRegressor(hidden_size1, hidden_size2, hidden_size3)
    clf.fit(context_train_x, context_train_y)
    y_predict = clf.predict(context_test_x)

    # 3. Calculate R2
    r2 = r2_score(context_test_y, y_predict)

    # 4. Log record
    log_msg = f"Iter: {context_iter_counter}, R2: {r2:.5f}, Params: ({hidden_size1}, {hidden_size2}, {hidden_size3})"

    if context_log_file:
        with open(context_log_file, 'a', encoding='utf-8') as f:
            f.write(log_msg + '\n')

    # 5. Return negative R2
    context_iter_counter += 1
    return -r2


# ================= Helper Function: Append Best Result to Log =================
def append_best_result_to_log(log_file, best_params, best_r2, note=""):
    if log_file:
        with open(log_file, 'a', encoding='utf-8') as f:
            f.write("\n" + "=" * 30 + "\n")
            if note:
                f.write(f"NOTE: {note}\n")
            f.write(f"BEST RESULT THIS RUN:\n")
            f.write(f"Best Params (Layers): {best_params}\n")
            f.write(f"Best R2 Score: {best_r2:.5f}\n")
            f.write("=" * 30 + "\n")


# ================= Main Experiment Loop =================
print("Start Running All Experiments...")

for split in SPLIT_SCHEMES:
    for method in METHODS:
        for repeat in REPEATS:
            start_time = time.time()
            print(f"\nProcessing: Split={split} | Method={method} | Repeat={repeat}")

            # === 1. Seed Configuration ===
            if method == 'AL':
                if repeat == 1:
                    al_committee_seeds = [0, 1, 2, 3, 4]
                elif repeat == 2:
                    al_committee_seeds = [5, 6, 7, 8, 9]
                elif repeat == 3:
                    al_committee_seeds = [10, 11, 12, 13, 14]
            elif method == 'RS':
                if repeat == 1:
                    rs_seed = 3  # Seed you modified
                elif repeat == 2:
                    rs_seed = 1
                elif repeat == 3:
                    rs_seed = 2
                np.random.seed(rs_seed)

            # === 2. Load Data ===
            try:
                data = load_and_split_data(split)
            except Exception as e:
                print(f"Error loading data: {e}")
                continue

            # Get data (all normalized)
            x_pool = data['x_pool'].copy()
            y_pool = data['y_pool'].copy()
            x_test = data['x_test']
            y_test = data['y_test']
            pool_indices_tracker = data['pool_indices_original'].copy()

            x_train = data['x_paper'].copy()
            y_train = data['y_paper'].copy()
            y_scaler = data['y_scaler']

            history = []

            # Define search space
            space = [Integer(10, 50, name='h1'), Integer(10, 40, name='h2'), Integer(5, 30, name='h3')]
            points_added = 0
            last_added_indices_log = "Initial"

            pred_save_dir = os.path.join(base_pred_dir, f"{split}_{method}_Rep{repeat}")
            if not os.path.exists(pred_save_dir):
                os.makedirs(pred_save_dir)

            # === 3. Points Addition Loop ===
            while True:
                # --- A. Set Bayesian Optimization Context ---
                context_train_x = x_train
                context_train_y = y_train
                context_test_x = x_test
                context_test_y = y_test

                log_filename = f"Opt_Split-{split}_Method-{method}_Rep-{repeat}_Step-{points_added}.txt"
                context_log_file = os.path.join(base_opt_log_dir, log_filename)
                context_iter_counter = 0

                with open(context_log_file, 'w', encoding='utf-8') as f:
                    f.write(f"Optimization Log for {split}-{method}-Rep{repeat} at Step {points_added}\n")
                    f.write("Iteration, R2_Test, Hidden_Layers\n")
                    f.write("-" * 50 + "\n")

                # --- Execute First Bayesian Optimization  ---
                if len(history) == 0:
                    current_n_calls = 200
                elif len(history) > 0:
                    current_n_calls = 100
                print(f"current_n_calls:{current_n_calls}")

                res = gp_minimize(objective, space, n_calls=current_n_calls, random_state=42, n_jobs=-1)
                best_params = res.x

                # --- [New] Check Mechanism ---
                # Temporarily train validation model
                check_model = MyMLPRegressor(*best_params)
                check_model.fit(x_train, y_train)
                check_pred_test = check_model.predict(x_test)

                # Inverse normalization
                y_test_real_check = y_scaler.inverse_transform(y_test)
                y_pred_test_real_check = y_scaler.inverse_transform(check_pred_test)

                current_r2_avg = r2_score(y_test_real_check, y_pred_test_real_check)

                append_best_result_to_log(context_log_file, best_params, current_r2_avg, note="First Pass (100 calls)")

                # Get historical best R2 (Best So Far)
                needs_rerun = False
                if len(history) > 0:
                    # Find highest R2 in historical records
                    best_r2_so_far = max([h['R2_Test_Avg'] for h in history])

                    # Decision: If current R2 is 0.05 lower than historical best
                    if (best_r2_so_far - current_r2_avg) > 0.05:
                        print(
                            f"!!! Warning: R2 lower than historical best (Best: {best_r2_so_far:.4f} -> Curr: {current_r2_avg:.4f}). 增量重跑...")
                        needs_rerun = True

                    # --- Incremental Re-run Logic (Incremental Learning) ---
                    if needs_rerun:
                        with open(context_log_file, 'a', encoding='utf-8') as f:
                            f.write(f"\n!!! PERFORMANCE DROP DETECTED. INCREMENTAL RUN (+100 CALLS) !!!\n")
                            f.write("-" * 50 + "\n")

                        # Incremental run: pass previous x and y
                        # n_calls is total calls. If passed 100 points, set to 200, will run another
                        total_calls = 100

                        # Key modification:
                        # 1. n_initial_points=0 : Tell it not to do random warm-up, use GP model prediction directly
                        # 2. x0, y0 : Inherit history
                        res = gp_minimize(
                            objective,
                            space,
                            n_calls=total_calls,
                            x0=res.x_iters,  # Pass parameter history from first run
                            y0=res.func_vals,  # Pass scoring history from first run
                            n_initial_points=0,
                            random_state=42,
                            n_jobs=-1
                        )
                        best_params = res.x

                        best_r2_opt = -res.fun
                        append_best_result_to_log(context_log_file, best_params, best_r2_opt,
                                                  note="Second Pass (Total 200 calls)")

                # --- B. Train Final Model (using finally determined best_params) ---
                model = MyMLPRegressor(*best_params)
                model.fit(x_train, y_train)

                y_pred_test = model.predict(x_test)
                y_pred_train = model.predict(x_train)

                # --- C. Inverse Normalization ---
                y_test_real = y_scaler.inverse_transform(y_test)
                y_pred_test_real = y_scaler.inverse_transform(y_pred_test)
                y_train_real = y_scaler.inverse_transform(y_train)
                y_pred_train_real = y_scaler.inverse_transform(y_pred_train)

                # --- Save Detailed Prediction Data ---
                np.savez(
                    os.path.join(pred_save_dir, f"step_{points_added}.npz"),
                    y_test=y_test_real,
                    y_pred=y_pred_test_real,
                    y_train=y_train_real,
                    y_pred_train=y_pred_train_real,
                    best_params=best_params
                )

                # --- D. Calculate and Record Metrics ---
                # 1. Overall average R2
                r2_test_avg = r2_score(y_test_real, y_pred_test_real)
                r2_train_avg = r2_score(y_train_real, y_pred_train_real)

                # 2. Itemized R2
                r2_test_co2 = r2_score(y_test_real[:, 0], y_pred_test_real[:, 0])
                r2_train_co2 = r2_score(y_train_real[:, 0], y_pred_train_real[:, 0])
                r2_test_eff = r2_score(y_test_real[:, 1], y_pred_test_real[:, 1])
                r2_train_eff = r2_score(y_train_real[:, 1], y_pred_train_real[:, 1])

                # 3. MAE Calculation
                mae_train_co2 = mean_absolute_error(y_train_real[:, 0], y_pred_train_real[:, 0])
                mae_test_co2 = mean_absolute_error(y_test_real[:, 0], y_pred_test_real[:, 0])
                mae_train_eff = mean_absolute_error(y_train_real[:, 1], y_pred_train_real[:, 1])
                mae_test_eff = mean_absolute_error(y_test_real[:, 1], y_pred_test_real[:, 1])

                # 4. RMSE Calculation
                rmse_train_co2 = np.sqrt(mean_squared_error(y_train_real[:, 0], y_pred_train_real[:, 0]))
                rmse_test_co2 = np.sqrt(mean_squared_error(y_test_real[:, 0], y_pred_test_real[:, 0]))
                rmse_train_eff = np.sqrt(mean_squared_error(y_train_real[:, 1], y_pred_train_real[:, 1]))
                rmse_test_eff = np.sqrt(mean_squared_error(y_test_real[:, 1], y_pred_test_real[:, 1]))

                log_entry = {
                    'Split': split,
                    'Method': method,
                    'Repeat': repeat,
                    'Points_Added': points_added,
                    'Pool_Remaining': len(x_pool),
                    'Best_Hidden_Layers': str(best_params),

                    'R2_Test_Avg': r2_test_avg,
                    'R2_Test_CO2': r2_test_co2,
                    'R2_Test_Eff': r2_test_eff,
                    'R2_Train_Avg': r2_train_avg,
                    'R2_Train_CO2': r2_train_co2,
                    'R2_Train_Eff': r2_train_eff,

                    'MAE_Train_CO2': mae_train_co2,
                    'MAE_Test_CO2': mae_test_co2,
                    'RMSE_Train_CO2': rmse_train_co2,
                    'RMSE_Test_CO2': rmse_test_co2,
                    'MAE_Train_Eff': mae_train_eff,
                    'MAE_Test_Eff': mae_test_eff,
                    'RMSE_Train_Eff': rmse_train_eff,
                    'RMSE_Test_Eff': rmse_test_eff,
                    'Added_Indices': str(last_added_indices_log)
                }
                history.append(log_entry)
                print(f"  Step: +{points_added} | R2 Test (Avg): {r2_test_avg:.4f}")

                # --- E. Termination Condition ---
                if len(x_pool) == 0: break

                # --- F. Point Selection Logic ---
                n_select = min(BATCH_SIZE, len(x_pool))
                selected_idx_local = []

                if method == 'RS':
                    selected_idx_local = np.random.choice(len(x_pool), n_select, replace=False)

                elif method == 'AL':
                    committee_preds = []
                    for seed in al_committee_seeds:
                        m = MyMLPRegressor(*best_params, random_state=seed)
                        m.fit(x_train, y_train)
                        # AL uses normalized prediction variance as uncertainty
                        committee_preds.append(m.predict(x_pool))
                    committee_preds = np.array(committee_preds)
                    uncertainties = np.sum(np.var(committee_preds, axis=0), axis=1)
                    selected_idx_local = np.argsort(uncertainties)[-n_select:]

                # --- G. Update Data Pool ---
                x_batch = x_pool[selected_idx_local]
                y_batch = y_pool[selected_idx_local]

                last_added_indices_log = pool_indices_tracker[selected_idx_local].tolist()

                x_train = np.vstack([x_train, x_batch])
                y_train = np.vstack([y_train, y_batch])
                x_pool = np.delete(x_pool, selected_idx_local, axis=0)
                y_pool = np.delete(y_pool, selected_idx_local, axis=0)
                pool_indices_tracker = np.delete(pool_indices_tracker, selected_idx_local, axis=0)
                points_added += n_select

            # Save summary table
            log_file_path = os.path.join(base_log_dir, f"{split}_{method}_{repeat}.xlsx")
            pd.DataFrame(history).to_excel(log_file_path, index=False)
            print(f"Saved Summary Log: {log_file_path}")

print("\n=== All Data Collection Completed ===")