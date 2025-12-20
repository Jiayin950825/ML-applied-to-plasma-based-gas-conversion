# Plot training loss curve
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import pandas as pd
import matplotlib.pyplot as plt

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

class MyMLPRegressor:
    def __init__(self, hidden_size1, hidden_size2, hidden_size3):
        self.model = MLPRegressor(
            hidden_layer_sizes=(hidden_size1, hidden_size2, hidden_size3),
            solver='lbfgs',
            activation='relu',
            alpha=1e-4,
            random_state=1,
            max_iter=1,  # Train only one epoch per iteration
            learning_rate='invscaling',
            warm_start=True
        )

    def fit(self, X, y):
        self.model.fit(X, y)

    def predict(self, X):
        return self.model.predict(X)

    @property
    def loss_(self):
        return self.model.loss_

    @property
    def n_layers_(self):
        return self.model.n_layers_


np.random.seed(0)  # Ensure data reproducibility


# # Load data
equation = pd.read_excel("./data/paper_dataset_0228.xlsx")
x = equation[['Power [W]', 'Flow rate [mL/min]', 'Discharge gap [mm]', 'Length [cm]']].values
y = equation[["Conversion [%]", "Energy efficiency [%]"]].values

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
# Fit scaler only on training data
x_scaler = MinMaxScaler()
x_train = x_scaler.fit_transform(x_train)
x_test = x_scaler.transform(x_test)  # Apply same transformation to test data

# Initialize model
clf = MyMLPRegressor(18, 38, 30)
losses = []  # Store loss values for each iteration
best_loss = np.inf
n_iter_no_change = 0
tolerance = 1e-4

# Training loop with early stopping
for epoch in range(1, 10000):  # Maximum epochs
    clf.fit(x_train, y_train)
    current_loss = clf.loss_
    losses.append(current_loss)

    # Early stopping check
    if current_loss < best_loss - tolerance:
        best_loss = current_loss
        n_iter_no_change = 0
    else:
        n_iter_no_change += 1

    if n_iter_no_change >= 50:
        print(f"Early stopping triggered at epoch {epoch}")
        break

    if epoch % 100 == 0:
        print(f"Epoch {epoch}: Loss = {current_loss}")

# Plot training curve
plt.figure(figsize=(10, 8))
plt.plot(losses, label='Training Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.title('Training Curve')
plt.legend()
plt.savefig('./images/Lit/Training_curve.tif', bbox_inches='tight', format='tif')  # 保存图像
plt.show()