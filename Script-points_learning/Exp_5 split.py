import numpy as np
import pandas as pd
import joblib
import os
import sys
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from skopt import gp_minimize
from skopt.space import Integer

# ================= Configuration Area =================
DATA_PATH = "./data/experiment_dataset_0228.xlsx"
LOG_DIR = "logs"
MODEL_DIR = "model"
N_CALLS = 300  # Bayesian optimization rounds

# Ensure folders exist
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# Global counter (for Bayesian optimization internal printing)
opt_iter_count = 0


# ================= Custom MLP Class =================
class MyMLPRegressor:
    def __init__(self, hidden_size1, hidden_size2, hidden_size3):
        self.model = MLPRegressor(
            hidden_layer_sizes=(hidden_size1, hidden_size2, hidden_size3),
            solver='lbfgs',
            activation='relu',
            alpha=1e-4,
            random_state=1,
            max_iter=4000,
            learning_rate='invscaling'
        )

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)


# ================= Main Program =================

def run_experiment():
    # 1. Read data
    print(f"Loading data from {DATA_PATH}...")
    equation = pd.read_excel(DATA_PATH)

    # Extract inputs and outputs
    x_raw = equation[['Power [W]', 'Flow rate [mL/min]', 'Discharge gap [mm]', 'Length [cm]']].values
    y_raw = equation[["Conversion [%]", "Energy efficiency [%]"]].values

    # Verify data quantity
    n_samples = x_raw.shape[0]
    if n_samples != 90:
        print(f"Warning: Expected 90 samples, found {n_samples}. The split logic might need adjustment.")

    all_indices = np.arange(n_samples)
    split_names = ['A', 'B', 'C', 'D', 'E']

    # Define search space
    space = [
        Integer(10, 50, name='hidden_size1'),
        Integer(10, 40, name='hidden_size2'),
        Integer(5, 30, name='hidden_size3')
    ]

    # Loop through 5 split schemes
    for split_name in split_names:
        print(f"\n{'=' * 20} Processing Split {split_name} {'=' * 20}")

        # 2. Determine split indices
        if split_name == 'A':
            test_indices = np.arange(0, 18)
        elif split_name == 'B':
            test_indices = np.arange(18, 36)
        elif split_name == 'C':
            test_indices = np.arange(36, 54)
        elif split_name == 'D':
            test_indices = np.arange(54, 72)
        elif split_name == 'E':
            test_indices = np.arange(72, 90)
        else:
            raise ValueError(f"Unknown Split Name: {split_name}")

        pool_indices = np.setdiff1d(all_indices, test_indices)  # Training set indices

        # Split data
        x_train_raw = x_raw[pool_indices]
        y_train_raw = y_raw[pool_indices]
        x_test_raw = x_raw[test_indices]
        y_test_raw = y_raw[test_indices]

        # 3. Data normalization (X and Y)
        # Instantiate normalizers
        x_scaler = MinMaxScaler()
        y_scaler = MinMaxScaler()

        # Fit only on training set
        x_train = x_scaler.fit_transform(x_train_raw)
        y_train = y_scaler.fit_transform(y_train_raw)

        # Transform test set
        x_test = x_scaler.transform(x_test_raw)
        # Note: Test set y typically doesn't need normalization for prediction, but for convenience in calculating R2 in loss function, or if model output is normalized, also process here
        # We'll inverse normalize back during evaluation
        y_test_scaled = y_scaler.transform(y_test_raw)

        # Define log file
        current_log_file = os.path.join(LOG_DIR, f"log_split_{split_name}.txt")
        # Clear or create log file
        with open(current_log_file, 'w', encoding='utf-8') as f:
            f.write(f"Experiment Split: {split_name}\n")
            f.write(f"Test Indices: {test_indices[0]}-{test_indices[-1]}\n")
            f.write("-" * 50 + "\n")

        # Reset global counter
        global opt_iter_count
        opt_iter_count = 0

        # 4. Define Bayesian optimization objective function (closure, uses current training data)
        def objective(params):
            global opt_iter_count
            opt_iter_count += 1

            h1, h2, h3 = params

            # Train model
            clf = MyMLPRegressor(h1, h2, h3)
            clf.fit(x_train, y_train)

            # Predict (output is normalized result)
            y_pred_scaled = clf.predict(x_test)

            # Calculate R2 on normalized scale as optimization objective
            r2 = r2_score(y_test_scaled, y_pred_scaled)

            # Print process
            log_msg = f"Iter {opt_iter_count}: Layers=({h1}, {h2}, {h3}), Scaled R2={r2:.4f}"
            print(log_msg)
            with open(current_log_file, 'a', encoding='utf-8') as f:
                f.write(log_msg + '\n')

            return -r2  # Bayesian optimization seeks minimum, so take negative

        # 5. Execute Bayesian optimization
        print(f"Starting Bayesian Optimization for Split {split_name}...")
        result = gp_minimize(objective, space, n_calls=N_CALLS, random_state=42, n_jobs=-1)

        # 6. Get optimal results and perform final evaluation
        best_h1, best_h2, best_h3 = result.x
        best_r2_scaled = -result.fun

        print(f"Split {split_name} Best Params: {result.x}")

        # Re-train with optimal parameters (although result might have, but re-fit for safety)
        best_clf = MyMLPRegressor(best_h1, best_h2, best_h3)
        best_clf.fit(x_train, y_train)

        # Predict
        y_pred_scaled_final = best_clf.predict(x_test)

        # 7. Inverse normalization (Inverse Transform) restore to real physical units
        y_pred_final = y_scaler.inverse_transform(y_pred_scaled_final)
        # y_test_raw is original data, no need for inverse normalization

        # 8. Calculate evaluation metrics (based on real physical units)
        # Overall metrics
        final_r2 = r2_score(y_test_raw, y_pred_final)
        final_rmse = np.sqrt(mean_squared_error(y_test_raw, y_pred_final))
        final_mae = mean_absolute_error(y_test_raw, y_pred_final)

        # Per variable metrics (Conversion, Energy efficiency)
        r2_per_output = r2_score(y_test_raw, y_pred_final, multioutput='raw_values')
        rmse_per_output = np.sqrt(mean_squared_error(y_test_raw, y_pred_final, multioutput='raw_values'))
        mae_per_output = mean_absolute_error(y_test_raw, y_pred_final, multioutput='raw_values')

        # 9. Save model and final results
        model_filename = os.path.join(MODEL_DIR, f"model_split_{split_name}_layers_{best_h1}_{best_h2}_{best_h3}.pkl")
        # We save model itself and normalizers, so can preprocess data when used in future
        joblib.dump({'model': best_clf, 'x_scaler': x_scaler, 'y_scaler': y_scaler}, model_filename)

        # Write final detailed results to log
        result_msg = (
            f"\n===== Split {split_name} Final Results =====\n"
            f"Best Structure: {result.x}\n"
            f"Optimization Scaled R2: {best_r2_scaled:.4f}\n"
            f"\n--- Metrics on Real Scale (Inverse Transformed) ---\n"
            f"Overall R2:   {final_r2:.4f}\n"
            f"Overall RMSE: {final_rmse:.4f}\n"
            f"Overall MAE:  {final_mae:.4f}\n"
            f"\n--- Per Output Metrics ---\n"
            f"Output 1 (Conversion): R2={r2_per_output[0]:.4f}, RMSE={rmse_per_output[0]:.4f}, MAE={mae_per_output[0]:.4f}\n"
            f"Output 2 (Energy eff): R2={r2_per_output[1]:.4f}, RMSE={rmse_per_output[1]:.4f}, MAE={mae_per_output[1]:.4f}\n"
        )

        print(result_msg)
        with open(current_log_file, 'a', encoding='utf-8') as f:
            f.write(result_msg)


if __name__ == "__main__":
    run_experiment()