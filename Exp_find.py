# Part 2: Three hidden layers
# Normalize training set, then apply same normalization to test set
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from skopt import gp_minimize  # Import Bayesian optimization library
from skopt.space import Integer
# Define log file path at the beginning
LOG_FILE = "logs/Exp_find_1.txt"
i=1
# Custom MLP class with fixed parameters and adjustable hidden layer sizes
class MyMLPRegressor:
    def __init__(self, hidden_size1, hidden_size2,hidden_size3):
        self.model = MLPRegressor(
            hidden_layer_sizes=(hidden_size1, hidden_size2,hidden_size3),
            solver='lbfgs',
            activation='relu',
            alpha=1e-4,
            random_state=1,
            max_iter=10000,
            learning_rate='invscaling'
        )

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    @property
    def n_layers_(self):
        return self.model.n_layers_


# Modified objective function
def objective(params):
    global i
    hidden_size1, hidden_size2, hidden_size3 = params

    clf = MyMLPRegressor(hidden_size1, hidden_size2, hidden_size3)
    clf.fit(x_train, y_train)
    y_predict = clf.predict(x_test)
    r2 = r2_score(y_test, y_predict)

    # Build log message
    log_msg = f"{i} Current layers: ({hidden_size1}, {hidden_size2}, {hidden_size3}), R²: {r2:.4f}"

    # Print to console and write to file
    print(log_msg)
    with open(LOG_FILE, 'a',encoding='utf-8') as f:
        f.write(log_msg + '\n')

    i += 1
    return -r2


plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': 'Times New Roman',
    'font.size': 12,
    'axes.labelsize': 16,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'axes.labelweight': 'bold',
    'axes.titleweight': 'bold'
})

np.random.seed(0)  # Ensure data reproducibility

# Load data
equation = pd.read_excel("./data/experiment_dataset_0228.xlsx")
x = equation[['Power [W]' ,'Flow rate [mL/min]', 'Discharge gap [mm]', 'Length [cm]']].values
y = equation[["Conversion [%]", "Energy efficiency [%]"]].values


print(f"First test sample:{x[0]}")
print(f"Last test sample:{x[-1]}")
print(f"Total samples:{len(x)}")

# Split data first
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
# print("x_train range（every feature）:")
# print("minimum:", np.min(x_train, axis=0))
# print("maximum:", np.max(x_train, axis=0))
#
# print("x_test range（every feature）:")
# print("minimum:", np.min(x_test, axis=0))
# print("maximum:", np.max(x_test, axis=0))


# Fit scaler only on training data
x_scaler = MinMaxScaler()
x_train = x_scaler.fit_transform(x_train)
# # Save the normalizer to a file
# joblib.dump(x_scaler, './normalizer/minmax_scaler_2.pkl')
x_test = x_scaler.transform(x_test)

# print("x_train range（every feature）:")
# print("minimum:", np.min(x_train, axis=0))
# print("maximum:", np.max(x_train, axis=0))
#
# print("x_test range（every feature）:")
# print("minimum:", np.min(x_test, axis=0))
# print("maximum:", np.max(x_test, axis=0))

# Define search space for hidden layer sizes

space = [Integer(10, 50, name='hidden_size1'),  # First layer range
    Integer(10, 40, name='hidden_size2'),  # Second layer range
    Integer(5,  30, name='hidden_size3')   # Third layer range
]

# Perform Bayesian optimization
result = gp_minimize(objective, space, n_calls=400, random_state=0)  # n_calls = optimization iterations

# Log final results
with open(LOG_FILE, 'a',encoding='utf-8') as f:
    f.write("\n===== Final Optimization Results =====\n")
    f.write(f"Optimal hidden layers: {result.x}\n")
    f.write(f"Max R² Score: {-result.fun:.4f}\n")
# Print optimal results
print("Optimal hidden layer sizes:", result.x)
print("Max R² score:", -result.fun)

# Train and save model with optimal parameters
best_hidden_size1, best_hidden_size2, best_hidden_size3 = result.x
best_clf = MyMLPRegressor(best_hidden_size1, best_hidden_size2, best_hidden_size3)
best_clf.fit(x_train, y_train)
joblib.dump(best_clf, './model/Exp_'+f"{result.x}"+'.pkl')

