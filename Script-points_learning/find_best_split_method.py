import pandas as pd
import os
import glob


def find_top_candidates():
    # 1. Set log directory
    log_dir = "results_final/logs"
    if not os.path.exists(log_dir):
        print(f"Error: Cannot find directory {log_dir}，Please run experiments first to generate data.")
        return

    # 2. Read all Excel files
    all_files = glob.glob(os.path.join(log_dir, "*.xlsx"))
    if not all_files:
        print("No .xlsx files found in directory.")
        return

    print(f"Analyzing {len(all_files)} experimental log files...")

    df_list = []
    for filename in all_files:
        try:
            # Read each file
            df = pd.read_excel(filename)
            df_list.append(df)
        except Exception as e:
            print(f"Failed to read file {filename} : {e}")

    if not df_list:
        return

    # 3. Merge into a large table
    full_data = pd.concat(df_list, ignore_index=True)

    # 4. Core logic: Group by Split, find Top 10 with highest R2_Test_Avg
    # Ensure required columns exist
    required_cols = ['Split', 'Method', 'Repeat', 'Points_Added', 'R2_Test_Avg']
    if not all(col in full_data.columns for col in required_cols):
        print("Error: Log files missing necessary columns. Please check column names.")
        print(f"Current column names: {full_data.columns.tolist()}")
        return

    # Get all unique Splits (A, B, C, D, E) and sort
    unique_splits = sorted(full_data['Split'].unique())

    print("\n" + "=" * 60)
    print("Top 10 Models Under Each Split Scheme (Sorted by Test R2 Descending)")
    print("=" * 60)

    for split in unique_splits:
        print(f"\n>>> Split Scheme: {split}")
        print("-" * 65)

        # Filter data for current Split
        split_data = full_data[full_data['Split'] == split].copy()

        # Sort by R2 descending
        top_10 = split_data.sort_values(by='R2_Test_Avg', ascending=False).head(10)

        # Format output
        # We only print columns of interest for easy visual screening
        cols_to_show = ['Method', 'Repeat', 'Points_Added', 'R2_Test_Avg', 'MAE_Test_CO2', 'MAE_Test_Eff','RMSE_Test_CO2','RMSE_Test_Eff','Best_Hidden_Layers']

        # Check if MAE columns exist (for safety)
        display_cols = [c for c in cols_to_show if c in top_10.columns]

        # Print table
        # formatters for neat R2 display
        print(top_10[display_cols].to_string(index=False, formatters={
            'R2_Test_Avg': '{:.5f}'.format,
            'MAE_Test_CO2': '{:.4f}'.format,
            'MAE_Test_Eff': '{:.4f}'.format,
            'RMSE_Test_CO2': '{:.4f}'.format,
            'RMSE_Test_Eff': '{:.4f}'.format
        }))

        # Simple statistics for this Split's difficulty
        max_r2 = split_data['R2_Test_Avg'].max()
        print(f"\n[Maximum R2 for this Split: {max_r2:.5f}]")
        print("-" * 65)


if __name__ == "__main__":
    find_top_candidates()