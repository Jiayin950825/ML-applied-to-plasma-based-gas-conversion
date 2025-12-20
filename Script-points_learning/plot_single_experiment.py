import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

# ================= Configuration Area  =================
TARGET_SPLIT = 'A'  # Scheme
TARGET_METHOD = 'RS'  # Method
TARGET_REPEAT = 3  # Repeat number
TARGET_POINTS_ADDED = 45  # Points added

# --- [New] Enhanced plotting configuration ---
ENHANCE_R2_PLOT = True  # Whether to enable enhanced plotting (error bars + confidence intervals)
EXP_UNCERTAINTY = 0.03  # Experimental uncertainty (±3% relative error)
CONFIDENCE_LEVEL = 1.96  # 95% confidence interval coefficient (Normal Distribution)

# Image save path
OUTPUT_DIR = "analysis_plots_enhanced"


# ===========================================

def calculate_coverage(y_true, y_pred, rmse):
    """
    Calculate coverage：
    Determine if model prediction interval (y_pred ± 1.96*RMSE) overlaps with experimental error interval (y_true ± 3%)
    """
    n_covered = 0
    total = len(y_true)

    # Model 95% prediction bandwidth (assuming homoscedasticity)
    model_ci_half_width = CONFIDENCE_LEVEL * rmse

    for yt, yp in zip(y_true, y_pred):
        # 1.  Define experimental interval (X-axis value projected to Y-axis for comparison)
        exp_min = yt * (1 - EXP_UNCERTAINTY)
        exp_max = yt * (1 + EXP_UNCERTAINTY)

        # 2. Define model interval (Y-axis direction)
        model_min = yp - model_ci_half_width
        model_max = yp + model_ci_half_width

        # 3. Determine interval overlap
        # Overlap condition: max(min1, min2) <= min(max1, max2)
        overlap_start = max(exp_min, model_min)
        overlap_end = min(exp_max, model_max)

        if overlap_start <= overlap_end:
            n_covered += 1

    coverage_rate = (n_covered / total) * 100
    return coverage_rate


def analyze_and_plot():
    # 1. Construct file path
    base_pred_dir = "results_final/predictions"
    folder_name = f"{TARGET_SPLIT}_{TARGET_METHOD}_Rep{TARGET_REPEAT}"
    file_name = f"step_{TARGET_POINTS_ADDED}.npz"

    file_path = os.path.join(base_pred_dir, folder_name, file_name)

    print(f"Reading file: {file_path}")
    if not os.path.exists(file_path):
        print(f"❌  Error: File does not exist! Please check configuration.")
        return

    # 2. Load data
    data = np.load(file_path)
    y_test = data['y_test']
    y_pred = data['y_pred']

    y_test_conv = y_test[:, 0]
    y_pred_conv = y_pred[:, 0]
    y_test_eff = y_test[:, 1]
    y_pred_eff = y_pred[:, 1]

    # 3. Calculate basic metrics
    metrics = {
        "Conversion": {
            "MAE": mean_absolute_error(y_test_conv, y_pred_conv),
            "RMSE": np.sqrt(mean_squared_error(y_test_conv, y_pred_conv)),
            "R2": r2_score(y_test_conv, y_pred_conv),
            "Data": (y_test_conv, y_pred_conv)
        },
        "Energy Efficiency": {
            "MAE": mean_absolute_error(y_test_eff, y_pred_eff),
            "RMSE": np.sqrt(mean_squared_error(y_test_eff, y_pred_eff)),
            "R2": r2_score(y_test_eff, y_pred_eff),
            "Data": (y_test_eff, y_pred_eff)
        }
    }

    # 4. Print metrics
    print("\n" + "=" * 60)
    print(f"强化分析模式: {'开启' if ENHANCE_R2_PLOT else '关闭'}")
    print(f"配置: {TARGET_SPLIT} | {TARGET_METHOD} | Rep{TARGET_REPEAT} | +{TARGET_POINTS_ADDED} Points")
    print("=" * 60)

    coverage_dict = {}

    for target, info in metrics.items():
        rmse = info['RMSE']
        # Calculate coverage
        cov_rate = calculate_coverage(info['Data'][0], info['Data'][1], rmse)
        coverage_dict[target] = cov_rate

        print(f"[{target}]")
        print(f"  R2       : {info['R2']:.5f}")
        print(f"  RMSE     : {rmse:.5f}")
        print(f"  Coverage : {cov_rate:.2f}% (Model 95% CI vs Exp ±3%)")
        print("-" * 30)

    # 5. Plotting settings
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': 'Times New Roman',
        'font.size': 16,
        'axes.labelsize': 18,
        'xtick.labelsize': 16,
        'ytick.labelsize': 16,
        'axes.labelweight': 'bold',
        'axes.titleweight': 'bold'
    })

    def save_plot(name):
        filename = f"{TARGET_SPLIT}_{TARGET_METHOD}_{TARGET_REPEAT}_Step{TARGET_POINTS_ADDED}_{name}.tif"
        save_path = os.path.join(OUTPUT_DIR, filename)
        plt.savefig(save_path, bbox_inches='tight', format='tif', dpi=300)
        print(f"Image saved: {save_path}")
        plt.show()

    # ================= Core plotting function (supports enhancement) =================
    def plot_r2_enhanced(y_true, y_predict, target_name, metric_info, coverage):
        plt.figure(figsize=(10, 8))

        # Dynamic range
        max_val = max(y_true.max(), y_predict.max()) * 1.1
        min_val = 0  # Physical quantities typically  >= 0

        rmse = metric_info['RMSE']
        r2 = metric_info['R2']

        # --- A. Draw diagonal line ---
        plt.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=2, label='Identity Line')

        # --- B. Draw confidence interval (95% CI Band) ---
        if ENHANCE_R2_PLOT:
            # Define upper and lower bounds
            x_line = np.linspace(min_val, max_val, 100)
            y_upper = x_line + CONFIDENCE_LEVEL * rmse
            y_lower = x_line - CONFIDENCE_LEVEL * rmse

            # Fill shadow area
            plt.fill_between(x_line, y_lower, y_upper, color='gray', alpha=0.2, label='Model 95% CI')

        # --- C. Draw scatter plot (with error bars) ---
        if ENHANCE_R2_PLOT:
            # Calculate X-axis error (relative error 3%)
            x_errors = y_true * EXP_UNCERTAINTY

            plt.errorbar(y_true, y_predict, xerr=x_errors,
                         fmt='o',  #  Point shape
                         markersize=8,  # Point size
                         ecolor='black',  # Error bar color
                         elinewidth=1.5,  # Error bar line width
                         capsize=4,  # Error bar cap size
                         markerfacecolor='C0' if 'Conversion' in target_name else 'C0',
                         markeredgecolor='k',
                         alpha=0.9,
                         linestyle='None',  # No connecting lines
                         label='Experiment Data')
        else:
            # Regular scatter plot
            plt.scatter(y_true, y_predict, s=80, edgecolors='k', alpha=0.8,
                        color='C0' if 'Conversion' in target_name else 'C0')

        # --- D. Add text information ---
        text_str = f"$R^2$ = {r2:.4f}"

        # Place in top-left corner
        plt.text(0.05, 0.95, text_str, fontsize=18,
                 transform=plt.gca().transAxes, ha='left', va='top')

        # --- E. Decoration ---
        plt.title(f'{target_name} R2 Plot', pad=15)
        plt.xlabel('Experiment Value' + (' (±3%)' if ENHANCE_R2_PLOT else ''))
        plt.ylabel('Predicted Value')

        if 'Conversion' in target_name:
            plt.xlim(5, max_val)
            plt.ylim(5, max_val)
        else:
            plt.xlim(3, max_val)
            plt.ylim(3, max_val)

        # Show legend only in enhanced mode
        if ENHANCE_R2_PLOT:
            plt.legend(loc='lower right', fontsize=14, frameon=True)

        ax = plt.gca()
        ax.tick_params(axis='both', which='major', labelsize=20)

        save_plot(f"R2_{target_name.split()[0]}")

    # 1. Plot R2 Conversion
    plot_r2_enhanced(y_test_conv, y_pred_conv, "Conversion (%)",
                     metrics['Conversion'], coverage_dict['Conversion'])

    # 2. Plot R2 Energy Efficiency
    plot_r2_enhanced(y_test_eff, y_pred_eff, "Energy Efficiency (%)",
                     metrics['Energy Efficiency'], coverage_dict['Energy Efficiency'])

    # ================= Other plots remain unchanged (residual and histogram) =================

    # 3. Residual Plot (Conversion)
    plt.figure(figsize=(10, 8))
    res_conv = y_test_conv - y_pred_conv
    plt.scatter(y_pred_conv, res_conv, s=60, edgecolors='k', color='C0')
    plt.axhline(0, color='black', linestyle='--', linewidth=2)
    plt.title('Residual Plot (Conversion)', pad=15)
    plt.xlabel('Predicted Value')
    plt.ylabel('Residual')
    plt.gca().tick_params(labelsize=20)
    save_plot("Residuals_Conversion")

    # 4. Residual Plot (Energy Efficiency)
    plt.figure(figsize=(10, 8))
    res_eff = y_test_eff - y_pred_eff
    plt.scatter(y_pred_eff, res_eff, s=60, edgecolors='k', color='C0')
    plt.axhline(0, color='black', linestyle='--', linewidth=2)
    plt.title('Residual Plot (Energy Efficiency)', pad=15)
    plt.xlabel('Predicted Value')
    plt.ylabel('Residual')
    plt.gca().tick_params(labelsize=20)
    save_plot("Residuals_Energy")

    # 5. Error Distribution (Conversion)
    plt.figure(figsize=(10, 8))
    plt.hist(res_conv, bins=10, edgecolor='black', alpha=0.7, color='C0')
    plt.title('Error Distribution (Conversion)', pad=15)
    plt.xlabel('Residual Error')
    plt.ylabel('Frequency')
    plt.gca().tick_params(labelsize=20)
    save_plot("Error_Hist_Conversion")

    # 6. Error Distribution (Energy Efficiency)
    plt.figure(figsize=(10, 8))
    plt.hist(res_eff, bins=10, edgecolor='black', alpha=0.7, color='C0')
    plt.title('Error Distribution (Energy Efficiency)', pad=15)
    plt.xlabel('Residual Error')
    plt.ylabel('Frequency')
    plt.gca().tick_params(labelsize=20)
    save_plot("Error_Hist_Energy")


if __name__ == "__main__":
    analyze_and_plot()