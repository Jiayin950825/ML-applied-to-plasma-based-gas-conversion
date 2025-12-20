
## Script Descriptions

### 1. Lit_test.py
- **Purpose**: Train and test MLP model on literature data
- **Functionality**:
  - Loads literature dataset
  - Splits data (80% train, 20% test)
  - Normalizes features using MinMaxScaler
  - Trains 3-layer MLP with fixed architecture (18, 38, 30)
  - Evaluates model performance (MSE, R²)
  - Generates R² plots for both targets
- **Output**: Saved model, normalization scaler, and visualization plots

### 2. Lit_find.py
- **Purpose**: Find optimal hidden layer sizes for literature data
- **Functionality**:
  - Uses Bayesian optimization (gp_minimize)
  - Searches for best 3-layer architecture
  - Logs optimization progress
  - Saves best model automatically
- **Search Space**: Layer1: 10-50, Layer2: 10-40, Layer3: 5-30
- **Output**: Optimal model and optimization log

### 3. Exp_test.py
- **Purpose**: Train and test MLP model on experimental data
- **Functionality**:
  - Loads experimental dataset with sample IDs
  - Preserves ID information during train/test split
  - Trains 3-layer MLP with architecture (38, 27, 12)
  - Evaluates and visualizes results
- **Note**: Includes ID tracking for experimental samples

### 4. Exp_find.py
- **Purpose**: Find optimal hidden layer sizes for experimental data
- **Functionality**:
  - Bayesian optimization for experimental data
  - Same search space as Lit_find.py
  - Automatic model saving
- **Output**: Optimized model for experimental data

### 5. only_test.py
- **Purpose**: Cross-dataset testing (Exp model test on Lit dataset)
- **Functionality**:
  - Tests experimental model on literature data
  - Loads pre-trained model and scaler
  - Evaluates generalization capability
  - Generates comparison plots
- **Use Case**: Model transferability assessment 
- For Lit model test on Exp dataset, please load different test data, normalizer and model.

### 6. plot_training.py
- **Purpose**: Visualize training process 
- **Functionality**:
  - Implements custom training loop with early stopping
  - Tracks loss per epoch
  - Generates training loss curve
- For Exp model training, please load different dataset and model.

## Model Architecture

All models use the following MLP configuration:
- **Solver**: LBFGS (Limited-memory BFGS)
- **Activation**: ReLU (Rectified Linear Unit)
- **Regularization**: α = 1e-4
- **Learning Rate**: Inverse scaling
- **Random State**: 1 (for reproducibility)
- **Max Iterations**: 10,000 (4,000 for Exp_test.py)

