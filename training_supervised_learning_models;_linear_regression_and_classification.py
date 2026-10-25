# -*- coding: utf-8 -*-
"""Training Supervised Learning Models; Linear Regression and Classification
"""
# This script is a two-part exercise demonstrating fundamental supervised learning
# techniques: linear regression and classification.
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_diabetes, load_iris
from sklearn.metrics import accuracy_score

# PART 1: LINEAR REGRESSION (MANUAL IMPLEMENTATION)
# Problem: Predict the progression of a disease based on a single feature (BMI).

print("--- Part 1: Linear Regression on Diabetes Dataset ---")

# --- 1. The Data ---
print("\n1. Loading and preparing the data...")
# Load the Diabetes dataset. I use BMI as the feature and the target variable
# (disease progression) as the label.
diabetes = load_diabetes()
X = diabetes.data[:, np.newaxis, 2] # Select BMI as the single feature
y = diabetes.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Data loaded. Training samples: {len(X_train)}, Testing samples: {len(X_test)}")

# A simple optimizer.
class MyOptimizer:
    def get_parameter_updates(self, model_inputs, cost, difference):
        intercept_update = np.mean(difference) * -0.01
        slope_update = np.mean(model_inputs.flatten() * difference) * -0.01
        return intercept_update, slope_update

        # --- 2. The Model ---
print("\n2. Defining the model...")
# A simple linear model with two parameters: slope and intercept.
class MyModel:
    def __init__(self):
        self.slope = 0
        self.intercept = 0

    def predict(self, feature):
        # The core linear equation: y = mx + c
        return feature * self.slope + self.intercept

model = MyModel()

# --- 3. The Cost Function ---
print("\n3. Defining the cost function...")
# Mean Squared Error (MSE) is a common cost function for regression problems.
def cost_function(actual_values, estimated_values):
    difference = estimated_values - actual_values
    cost = np.sum(difference ** 2) / len(actual_values)
    return difference, cost

# --- 4. The Optimizer & Training Loop ---
print("\n4. Training the model...")
optimizer = MyOptimizer()

def train_one_iteration(model_inputs, true_values, last_cost: float):
    # Use the model to make predictions
    estimated_values = model.predict(model_inputs)

    # Calculate the cost (how wrong the model is)
    difference, cost = cost_function(true_values, estimated_values)

    # Check for convergence or stop if cost is not improving
    if cost >= last_cost:
        return False, cost
    else:
        # Use the optimizer to get updates for the model's parameters
        intercept_update, slope_update = optimizer.get_parameter_updates(model_inputs, cost, difference)

        # Update the model's parameters
        model.slope += slope_update
        model.intercept += intercept_update
        return True, cost

# Start the training loop
print("Training beginning...")
last_cost = math.inf
i = 0
continue_loop = True
while continue_loop:
    continue_loop, last_cost = train_one_iteration(X_train, y_train, last_cost)
    if i % 400 == 0:
        print(f"Iteration: {i}, Cost: {last_cost:.4f}")
    i += 1
print("Training complete!")

print(f"Final model parameters: slope={model.slope:.4f}, intercept={model.intercept:.4f}")

# Plotting the final result on the test set
plt.figure(figsize=(10, 6))
plt.scatter(X_test, y_test, color='blue', label='Test Data')
plt.plot(X_test, model.predict(X_test), color='red', linewidth=3, label='Fitted Line')
plt.xlabel("BMI (Body Mass Index)")
plt.ylabel("Disease Progression")
plt.title("Diabetes Disease Progression vs. BMI")
plt.legend()
plt.grid(True)
plt.show()

# --- 2. The Model ---
print("\n2. Defining the model...")
# A simple linear model with two parameters: slope and intercept.
class MyModel:
    def __init__(self):
        self.slope = 0
        self.intercept = 0

    def predict(self, feature):
        # The core linear equation: y = mx + c
        return feature * self.slope + self.intercept

model = MyModel()

# --- 3. The Cost Function ---
print("\n3. Defining the cost function...")
# Mean Squared Error (MSE) is a common cost function for regression problems.
def cost_function(actual_values, estimated_values):
    difference = estimated_values - actual_values
    cost = np.sum(difference ** 2) / len(actual_values)
    return difference, cost

# --- 4. The Optimizer & Training Loop ---
print("\n4. Training the model...")
optimizer = MyOptimizer()

def train_one_iteration(model_inputs, true_values, last_cost: float):
    # Use the model to make predictions
    estimated_values = model.predict(model_inputs)

    # Calculate the cost (how wrong the model is)
    difference, cost = cost_function(true_values, estimated_values)

    # Check for convergence or stop if cost is not improving
    if cost >= last_cost:
        return False, cost
    else:
        # Use the optimizer to get updates for the model's parameters
        intercept_update, slope_update = optimizer.get_parameter_updates(model_inputs, cost, difference)

        # Update the model's parameters
        model.slope += slope_update
        model.intercept += intercept_update
        return True, cost

# Start the training loop
print("Training beginning...")
last_cost = math.inf
i = 0
continue_loop = True
while continue_loop:
    continue_loop, last_cost = train_one_iteration(X_train, y_train, last_cost)
    if i % 400 == 0:
        print(f"Iteration: {i}, Cost: {last_cost:.4f}")
    i += 1
print("Training complete!")

print(f"Final model parameters: slope={model.slope:.4f}, intercept={model.intercept:.4f}")

# Plotting the final result on the test set
plt.figure(figsize=(10, 6))
plt.scatter(X_test, y_test, color='blue', label='Test Data')
plt.plot(X_test, model.predict(X_test), color='red', linewidth=3, label='Fitted Line')
plt.xlabel("BMI (Body Mass Index)")
plt.ylabel("Disease Progression")
plt.title("Diabetes Disease Progression vs. BMI")
plt.legend()
plt.grid(True)
plt.show()



# PART 2: CLASSIFICATION
# Problem: Classify Iris species based on their features.

print("\n\n" + "="*70)
print("--- Part 2: Classification with Logistic Regression ---")

# --- 1. The Data ---
# I'll use the classic Iris dataset for this classification problem.
print("\n1. Loading and preparing the data...")
iris = load_iris()
X_iris = iris.data
y_iris = iris.target

# Split data into training and testing sets
X_train_iris, X_test_iris, y_train_iris, y_test_iris = train_test_split(X_iris, y_iris, test_size=0.2, random_state=42)
print(f"Dataset loaded. Training samples: {len(X_train_iris)}, Test samples: {len(X_test_iris)}")

# --- 2. The Model ---
# I select a Logistic Regression model, a linear model for classification.
print("\n2. Defining the model...")
model_classifier = LogisticRegression(solver='lbfgs', C=1.0, max_iter=1000)

# --- 3. The Cost Function & 4. The Optimizer ---
# These components are automatically handled by the .fit() method. For logistic
# regression,
print("\n3. & 4. Cost Function and Optimizer (Handled by .fit() method)...")

# --- The Training Loop ---
print("\nTraining the classifier...")
# The fit() method performs the entire training loop in one step.
model_classifier.fit(X_train_iris, y_train_iris)
print("Classifier training complete!")

# --- Evaluation ---
# We make predictions on the test set and calculate the accuracy.
print("\nEvaluating the model...")
y_pred_iris = model_classifier.predict(X_test_iris)
accuracy = accuracy_score(y_test_iris, y_pred_iris)
print(f"Model Accuracy on Test Data: {accuracy:.4f}")

# Display the model's learned parameters for analysis.
print(f"Model coefficients (weights): \n{model_classifier.coef_}")
print(f"Model intercept: {model_classifier.intercept_}")

