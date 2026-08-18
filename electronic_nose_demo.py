import random
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score

# Simulated sensor data (resistance values from 3 sensors)
# Classes: 0 = Coffee, 1 = Smoke, 2 = Perfume
labels = ["Coffee", "Smoke", "Perfume"]

# Generate synthetic dataset
X = []
y = []
for i in range(100):
    # Coffee: sensor1 high, sensor2 medium, sensor3 low
    X.append([random.uniform(0.8, 1.0), random.uniform(0.4, 0.6), random.uniform(0.1, 0.3)])
    y.append(0)
for i in range(100):
    # Smoke: sensor1 low, sensor2 high, sensor3 medium
    X.append([random.uniform(0.1, 0.3), random.uniform(0.8, 1.0), random.uniform(0.4, 0.6)])
    y.append(1)
for i in range(100):
    # Perfume: sensor1 medium, sensor2 low, sensor3 high
    X.append([random.uniform(0.4, 0.6), random.uniform(0.1, 0.3), random.uniform(0.8, 1.0)])
    y.append(2)

X = np.array(X)
y = np.array(y)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train classifier
model = GaussianNB()
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

# Demo prediction
sample = [[0.9, 0.5, 0.2]]  # Example sensor reading
predicted = model.predict(sample)[0]
print("Predicted Odor:", labels[predicted])
