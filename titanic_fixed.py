#!/usr/bin/env python3
"""
Fixed Titanic Logistic Regression Code
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer

# Load training data
print("Loading training data...")
df = pd.read_csv("/Users/nliu/project/kaggle/input/titanic/train.csv")

# Load test data
print("Loading test data...")
test_data = pd.read_csv("/Users/nliu/project/kaggle/input/titanic/test.csv")

print(f"Training data shape: {df.shape}")
print(f"Test data shape: {test_data.shape}")

# Check for missing values
print("\nMissing values in training data:")
print(df.isnull().sum())

print("\nMissing values in test data:")
print(test_data.isnull().sum())

# =============================================================================
# PREPROCESSING TRAINING DATA
# =============================================================================
print("\n" + "="*50)
print("PREPROCESSING TRAINING DATA")
print("="*50)

# Handle missing values in training data
df['Age'].fillna(df['Age'].median(), inplace=True)
df['Fare'].fillna(df['Fare'].median(), inplace=True)  # Add this line
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)  # Add this line

# Encode categorical variables for training data
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})

# Method 1: Manual encoding (your original approach)
df['Embarked_Q'] = df['Embarked'].map({'C': 0, 'S': 0, 'Q': 1})
df['Embarked_C'] = df['Embarked'].map({'C': 1, 'S': 0, 'Q': 0})
df['Embarked_S'] = df['Embarked'].map({'C': 0, 'S': 1, 'Q': 0})

# Define features for training
features = ['Pclass', 'Sex', 'Age', 'Fare', 'SibSp', 'Parch', 'Embarked_Q', 'Embarked_S']
X = df[features].copy()
y = df['Survived'].copy()

# Check for any remaining NaN values
print(f"\nNaN values in X: {X.isnull().sum().sum()}")
print(f"NaN values in y: {y.isnull().sum()}")

# If there are still NaN values, fill them
if X.isnull().sum().sum() > 0:
    print("Filling remaining NaN values...")
    X = X.fillna(X.median())

# =============================================================================
# TRAIN MODEL
# =============================================================================
print("\n" + "="*50)
print("TRAINING MODEL")
print("="*50)

# Split data for validation (optional)
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LogisticRegression(max_iter=200, random_state=42)
model.fit(X_train, y_train)

# Validate model
val_predictions = model.predict(X_val)
val_accuracy = accuracy_score(y_val, val_predictions)
print(f'Validation Accuracy: {val_accuracy:.4f}')

# Train on full dataset for final predictions
model.fit(X, y)
print("Model trained on full dataset")

# =============================================================================
# PREPROCESSING TEST DATA
# =============================================================================
print("\n" + "="*50)
print("PREPROCESSING TEST DATA")
print("="*50)

# Handle missing values in test data
test_data['Age'].fillna(test_data['Age'].median(), inplace=True)
test_data['Fare'].fillna(test_data['Fare'].median(), inplace=True)  # Add this line
test_data['Embarked'].fillna(test_data['Embarked'].mode()[0], inplace=True)  # Add this line

# Encode categorical variables for test data (same as training)
test_data['Sex'] = test_data['Sex'].map({'male': 0, 'female': 1})

# Use the same encoding as training data
test_data['Embarked_Q'] = test_data['Embarked'].map({'C': 0, 'S': 0, 'Q': 1})
test_data['Embarked_C'] = test_data['Embarked'].map({'C': 1, 'S': 0, 'Q': 0})
test_data['Embarked_S'] = test_data['Embarked'].map({'C': 0, 'S': 1, 'Q': 0})

# Select the same features for test data
X_test = test_data[features].copy()

# Check for any remaining NaN values in test data
print(f"NaN values in X_test: {X_test.isnull().sum().sum()}")

# If there are still NaN values, fill them
if X_test.isnull().sum().sum() > 0:
    print("Filling remaining NaN values in test data...")
    X_test = X_test.fillna(X_test.median())

# =============================================================================
# MAKE PREDICTIONS
# =============================================================================
print("\n" + "="*50)
print("MAKING PREDICTIONS")
print("="*50)

# Make predictions
predictions = model.predict(X_test)

# Create submission file
output = pd.DataFrame({
    'PassengerId': test_data['PassengerId'], 
    'Survived': predictions
})

output.to_csv('submission_LogisticRegression.csv', index=False)
print("Your submission by LogisticRegression was successfully saved!")

# Display some statistics
print(f"\nPrediction Statistics:")
print(f"Total predictions: {len(predictions)}")
print(f"Survived predictions: {sum(predictions)}")
print(f"Not survived predictions: {len(predictions) - sum(predictions)}")

# Display first few predictions
print(f"\nFirst 10 predictions:")
print(output.head(10))

# =============================================================================
# ALTERNATIVE APPROACH USING PIPELINE
# =============================================================================
print("\n" + "="*50)
print("ALTERNATIVE APPROACH USING PIPELINE")
print("="*50)

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

# Reload data for pipeline approach
df_pipeline = pd.read_csv("/Users/nliu/project/kaggle/input/titanic/train.csv")
test_data_pipeline = pd.read_csv("/Users/nliu/project/kaggle/input/titanic/test.csv")

# Define features
categorical_features = ['Sex', 'Embarked']
numerical_features = ['Pclass', 'Age', 'Fare', 'SibSp', 'Parch']

# Create preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', SimpleImputer(strategy='median'), numerical_features),
        ('cat', SimpleImputer(strategy='most_frequent'), categorical_features)
    ]
)

# Create full pipeline
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(max_iter=200, random_state=42))
])

# Prepare data
X_pipeline = df_pipeline[categorical_features + numerical_features]
y_pipeline = df_pipeline['Survived']

# Train pipeline
pipeline.fit(X_pipeline, y_pipeline)

# Make predictions on test data
X_test_pipeline = test_data_pipeline[categorical_features + numerical_features]
predictions_pipeline = pipeline.predict(X_test_pipeline)

# Create submission file
output_pipeline = pd.DataFrame({
    'PassengerId': test_data_pipeline['PassengerId'], 
    'Survived': predictions_pipeline
})

output_pipeline.to_csv('submission_LogisticRegression_Pipeline.csv', index=False)
print("Pipeline-based submission saved as 'submission_LogisticRegression_Pipeline.csv'")

print("\n" + "="*50)
print("SUMMARY")
print("="*50)
print("✅ Fixed the NaN value issue")
print("✅ Consistent preprocessing for train and test data")
print("✅ Added proper missing value handling")
print("✅ Created two submission files:")
print("   - submission_LogisticRegression.csv (manual approach)")
print("   - submission_LogisticRegression_Pipeline.csv (pipeline approach)")
