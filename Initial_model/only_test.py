#Test on separate dataset only
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from skopt import gp_minimize
from skopt.space import Integer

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



np.random.seed(0)  # Ensure data reproducibility


# Load test data (different dataset)
equation = pd.read_excel("./data/paper_dataset_0228.xlsx")
x_test= equation[['Power [W]' ,'Flow rate [mL/min]', 'Discharge gap [mm]', 'Length [cm]']].values
y_test = equation[["Conversion [%]", "Energy efficiency [%]"]].values


print(f"First test sample:{x_test[0]}")
print(f"Last test sample:{x_test[-1]}")
print(f"Total test samples:{len(x_test)}")


# Load pre-trained scaler
x_scaler =joblib.load('./normalizer/Exp.pkl')
x_test = x_scaler.transform(x_test)  # Apply normalization

clf = joblib.load('./model/Exp_[38, 27, 12].pkl')

# Prediction
y_predict = clf.predict(x_test)


print('MSE:', mean_squared_error(y_predict, y_test))
print('Layers num:', clf.n_layers_)



# Extract predictions and actual values
conversion_predict = y_predict[:, 0]
energy_efficiency_predict = y_predict[:, 1]

conversion_test = y_test[:, 0]
energy_efficiency_test = y_test[:, 1]

# Calculate R² scores
r2_conversion = r2_score(conversion_test, conversion_predict)
r2_energy_efficiency = r2_score(energy_efficiency_test, energy_efficiency_predict)

# Plot Conversion R²
plt.figure(figsize=(10, 8))
plt.scatter(conversion_test, conversion_predict, s=50)  # Large markers
plt.plot([0, 43], [0, 43], linestyle='--')
plt.text(8, 22, f"$R^2$ = {r2_conversion:.5f}", fontsize=18)
plt.title('Conversion R2 Plot')
plt.xlabel('Experiment (%)')
plt.ylabel('Prediction (%)')
plt.xlim(0, 43)
plt.ylim(0, 43)
ax = plt.gca()
ax.tick_params(axis='both', which='major', labelsize=22)
plt.savefig('./images/only_test/Conversion_Exp-test-Lit.tif', bbox_inches='tight', format='tif')
plt.show()

# Plot Energy Efficiency R²
plt.figure(figsize=(10, 8))
plt.scatter(energy_efficiency_test, energy_efficiency_predict, s=50)  # Larger markers
plt.plot([0, 25], [0, 25], linestyle='--')
plt.text(5, 12, f"$R^2$ = {r2_energy_efficiency:.5f}", fontsize=18)
plt.title('Energy Efficiency R2 Plot')
plt.xlabel('Experiment (%)')
plt.ylabel('Prediction (%)')
plt.xlim(0, 25)
plt.ylim(0, 25)
ax = plt.gca()
ax.tick_params(axis='both', which='major', labelsize=22)
plt.savefig('./images/only_test/Energy_efficiency_Exp-test-Lit.tif', bbox_inches='tight', format='tif')
plt.show()




