import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import os


def load_and_split_data(split_name):
    """
    Return training pool(Pool) and test set(Test) based on scheme name (A, B, C, D, E)
    Literature data as initial training set (Base Train)
    """
    # Path setting: assume code in 'points_learning', data in parent 'data' folder
    base_path = "./data"
    paper_path = os.path.join(base_path, "paper_dataset_0228.xlsx")
    exp_path = os.path.join(base_path, "experiment_dataset_0228.xlsx")

    # 1. Read data
    if not os.path.exists(paper_path) or not os.path.exists(exp_path):
        raise FileNotFoundError(f"Data files not found at {base_path}. Please check directory structure.")

    paper_data = pd.read_excel(paper_path)
    exp_data = pd.read_excel(exp_path)

    # Extract features and targets (ensure column names exactly match Excel)
    x_paper = paper_data[['Power [W]', 'Flow rate [mL/min]', 'Discharge gap [mm]', 'Length [cm]']].values
    y_paper = paper_data[["Conversion [%]", "Energy efficiency [%]"]].values

    x_exp = exp_data[['Power [W]', 'Flow rate [mL/min]', 'Discharge gap [mm]', 'Length [cm]']].values
    y_exp = exp_data[["Conversion [%]", "Energy efficiency [%]"]].values

    # 2. Normalization (strictly follow document: use literature data to fit scaler)
    # --- X normalization ---
    x_scaler = MinMaxScaler()
    x_scaler.fit(x_paper)
    x_paper_norm = x_scaler.transform(x_paper)
    x_exp_norm = x_scaler.transform(x_exp)

    # --- Y normalization ---
    y_scaler = MinMaxScaler()
    y_scaler.fit(y_paper) # Fit Y range based on literature data
    y_paper_norm = y_scaler.transform(y_paper)
    y_exp_norm = y_scaler.transform(y_exp)

    # 3. Define 5 Splits (each test set 18 points, mutually exclusive; remaining 72 points enter Pool)
    # Experimental data index range 0-89 (total 90 points)
    all_indices = np.arange(90)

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

    # Pool Indices = all indices - test set indices
    pool_indices = np.setdiff1d(all_indices, test_indices)

    # 构Build return dictionary (note: returns normalized y now)
    data = {
        'x_paper': x_paper_norm, 'y_paper': y_paper_norm,
        'x_pool': x_exp_norm[pool_indices], 'y_pool': y_exp_norm[pool_indices],
        'x_test': x_exp_norm[test_indices], 'y_test': y_exp_norm[test_indices],
        'pool_indices_original': pool_indices,
        'x_scaler': x_scaler,
        'y_scaler': y_scaler
    }

    return data