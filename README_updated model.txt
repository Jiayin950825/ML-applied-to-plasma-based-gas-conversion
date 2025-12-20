
### Core Python Scripts

#### 1. Main Experiment Pipeline
- **run_all_experiments.py** - Main driver for comprehensive experiments across 5 splits, 2 methods (RS/AL), and 3 repeats
- **data_utils.py** - Data loading and preprocessing utility functions

#### 2. Analysis and Visualization
- **plot_single_experiment.py** - Plot a series of images under optimal conditions (or any conditions, such as without adding points)
- **PCA.py** - Principal Component Analysis for feature space evolution
- **PCC.py** - Pearson Correlation Coefficient analysis for feature influence

#### 3. Model Testing and Validation
- **test_custom_architectures.py** - Custom MLP architecture testing
- **Grid Search.py** - Sensitivity analysis for hyperparameters
- **run_return.py** - Re-run specific experiments for verification
- **find_best_split_method.py** - Find top-performing configurations

#### 4. Baseline Experiments
- **Exp_5 split.py** - Baseline 5-fold split validation experiments


## Usage Instructions

### 1. Running Main Experiments
```bash
python run_all_experiments.py