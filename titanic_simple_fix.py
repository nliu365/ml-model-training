#!/usr/bin/env python3
"""
Simple fix for your original Titanic code
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load data
df = pd.read_csv("/Users/nliu/project/kaggle/input/titanic/train.csv")
test_data = pd.read_csv("/Users/nliu/project/kaggle/input/titanic/test.csv")

# =============================================================================
# FIXED PREPROCESSING
# =============================================================================

# Handle missing values in training data
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Fare'].fillna(df['Fare'].median(), inplace=True)  # ADD THIS LINE
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)  # ADD THIS LINE

# Encode categorical variables
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df['Embarked_Q'] = df['Embarked'].map({'C': 0, 'S': 0, 'Q': 1})
df['Embarked_C'] = df['Embarked'].map({'C': 1, 'S': 0, 'Q': 0})
df['Embarked_S'] = df['Embarked'].map({'C': 0, 'S': 1, 'Q': 0})

# Define features and target
features = ['Pclass', 'Sex', 'Age', 'Fare', 'SibSp', 'Parch', 'Embarked_Q', 'Embarked_S']
X = df[features].copy()  # Use .copy() to avoid warnings
y = df['Survived'].copy()

# Check for NaN values
print(f"NaN values in X: {X.isnull().sum().sum()}")
print(f"NaN values in y: {y.isnull().sum()}")

# If there are still NaN values, fill them
if X.isnull().sum().sum() > 0:
    print("Filling remaining NaN values...")
    X = X.fillna(X.median())

# Train model
model = LogisticRegression(max_iter=200, random_state=42)
model.fit(X, y)

# =============================================================================
# FIXED TEST DATA PREPROCESSING
# =============================================================================

# Handle missing values in test data
test_data['Age'].fillna(test_data['Age'].median(), inplace=True)
test_data['Fare'].fillna(test_data['Fare'].median(), inplace=True)  # ADD THIS LINE
test_data['Embarked'].fillna(test_data['Embarked'].mode()[0], inplace=True)  # ADD THIS LINE

# Encode categorical variables for test data (same as training)
test_data['Sex'] = test_data['Sex'].map({'male': 0, 'female': 1})
test_data['Embarked_Q'] = test_data['Embarked'].map({'C': 0, 'S': 0, 'Q': 1})
test_data['Embarked_C'] = test_data['Embarked'].map({'C': 1, 'S': 0, 'Q': 0})
test_data['Embarked_S'] = test_data['Embarked'].map({'C': 0, 'S': 1, 'Q': 0})

# Select features for test data
X_test = test_data[features].copy()

# Check for NaN values in test data
print(f"NaN values in X_test: {X_test.isnull().sum().sum()}")

# If there are still NaN values, fill them
if X_test.isnull().sum().sum() > 0:
    print("Filling remaining NaN values in test data...")
    X_test = X_test.fillna(X_test.median())

# Make predictions
predictions = model.predict(X_test)

# Create submission file
output = pd.DataFrame({
    'PassengerId': test_data['PassengerId'], 
    'Survived': predictions
})

output.to_csv('submission_LogisticRegression.csv', index=False)
print("Your submission by LogisticRegression was successfully saved!")

print(f"\nPrediction Statistics:")
print(f"Total predictions: {len(predictions)}")
print(f"Survived predictions: {sum(predictions)}")
print(f"Not survived predictions: {len(predictions) - sum(predictions)}")
