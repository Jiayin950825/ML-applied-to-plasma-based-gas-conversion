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


# # 4
# class MyMLPRegressor:
#     def __init__(self, hidden_size1, hidden_size2,hidden_size3,hidden_size4):
#         self.model = MLPRegressor(
#             hidden_layer_sizes=(hidden_size1, hidden_size2,hidden_size3,hidden_size4),
#             solver='lbfgs',
#             activation='relu',
#             alpha=1e-4,
#             random_state=1,
#             max_iter=10000,
#             learning_rate='invscaling'
#         )
#
#     def fit(self, X, y):
#         self.model.fit(X, y)
#
#     def predict(self, X):
#         return self.model.predict(X)
#
#     @property
#     def n_layers_(self):
#         return self.model.n_layers_




np.random.seed(0)  # Ensure data reproducibility

# Load data

equation = pd.read_excel("./data/paper_dataset_0228.xlsx")
x = equation[['Power [W]' ,'Flow rate [mL/min]', 'Discharge gap [mm]', 'Length [cm]']].values
y = equation[["Conversion [%]", "Energy efficiency [%]"]].values



print(f"First test sample:{x[0]}")
print(f"Last test sample:{x[-1]}")
print(f"Total samples:{len(x)}")

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
# print(x_train)

# Fit scaler only on training data
x_scaler = MinMaxScaler()
x_train = x_scaler.fit_transform(x_train)
# Save scaler to file
joblib.dump(x_scaler, './normalizer/Lit.pkl')
x_test = x_scaler.transform(x_test)  # Apply same transformation to test data



clf = MyMLPRegressor(18, 38, 30)
clf.fit(x_train, y_train)


# Prediction
y_predict = clf.predict(x_test)


#
# y_predict_guiyi= (y_predict-np.min(y, axis=0)) /(np.max(y, axis=0)-np.min(y, axis=0))
# y_test_guiyi= (y_test-np.min(y, axis=0)) /(np.max(y, axis=0)-np.min(y, axis=0))
# Print results
print('y_predict = ')
print(y_predict)
print('y_test = ')
print(y_test)
print('MSE:', mean_squared_error(y_predict, y_test))
print('Layers num:', clf.n_layers_)
print('r2:', r2_score(y_test, y_predict))

# y_train_pre=clf.predict(x_train)
# conversion_train = y_train[:, 0]
# energy_efficiency_train = y_train[:, 1]
#
# conversion_trainpre = y_train_pre[:, 0]
# energy_efficiency_trainpre = y_train_pre[:, 1]
#
# # Calculate R² scores
# r2_conversion_train = r2_score(conversion_train, conversion_trainpre)
# r2_energy_efficiency_train = r2_score(energy_efficiency_train, energy_efficiency_trainpre)
#
# print(f"conversion_train_r2:{r2_conversion_train} ,  energy_efficiency_train_r2:{r2_energy_efficiency_train}")

# plt.plot(clf.loss_curve_, label='Training loss')
# plt.xlabel('Epochs')
# plt.ylabel('Loss')
# plt.ylim(0, 0.08)
# plt.yticks([0, 10, 20, 30, 40,50,60,70,80])
# plt.legend()
# plt.savefig('../images/fig3.tif', bbox_inches='tight', format='tif')
# plt.show()


# Extract predictions and actual values for each target
conversion_predict = y_predict[:, 0]
energy_efficiency_predict = y_predict[:, 1]

conversion_test = y_test[:, 0]
energy_efficiency_test = y_test[:, 1]

# Calculate R² scores
r2_conversion = r2_score(conversion_test, conversion_predict)
r2_energy_efficiency = r2_score(energy_efficiency_test, energy_efficiency_predict)

# Plot Conversion R²
plt.figure(figsize=(10, 8))
plt.scatter(conversion_test, conversion_predict, s=50)  # Larger markers
plt.plot([0, 35], [0, 35], linestyle='--')
plt.text(8, 22, f"$R^2$ = {r2_conversion:.5f}", fontsize=18)
plt.title('Conversion R2 Plot')
plt.xlabel('Experiment (%)')
plt.ylabel('Prediction (%)')
plt.xlim(0, 35)
plt.ylim(0, 35)
ax = plt.gca()
ax.tick_params(axis='both', which='major', labelsize=22)
plt.savefig('./images/Lit/Conversion_1.tif', bbox_inches='tight', format='tif')
plt.show()

# Plot Energy Efficiency R²
plt.figure(figsize=(10, 8))
plt.scatter(energy_efficiency_test, energy_efficiency_predict, s=50)  # Larger markers
plt.plot([0, 20], [0, 20], linestyle='--')
plt.text(5, 12, f"$R^2$ = {r2_energy_efficiency:.5f}", fontsize=18)
plt.title('Energy Efficiency R2 Plot')
plt.xlabel('Experiment (%)')
plt.ylabel('Prediction (%)')
plt.xlim(0, 20)
plt.ylim(0, 20)
ax = plt.gca()
ax.tick_params(axis='both', which='major', labelsize=22)
plt.savefig('./images/Lit/Energy_efficiency_1.tif', bbox_inches='tight', format='tif')
plt.show()

#
#

