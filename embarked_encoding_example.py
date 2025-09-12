#!/usr/bin/env python3
"""
Example of converting Embarked column to dummy variables
"""

import pandas as pd
import numpy as np

# Create sample data
data = {
    'PassengerId': [1, 2, 3, 4, 5],
    'Embarked': ['C', 'S', 'Q', 'C', 'S'],
    'Age': [22, 38, 26, 35, 35]
}

df = pd.DataFrame(data)
print("Original DataFrame:")
print(df)
print("\nEmbarked column values:")
print(df['Embarked'].value_counts())

# Method 1: Using pd.get_dummies() - RECOMMENDED
print("\n" + "="*50)
print("METHOD 1: Using pd.get_dummies()")
print("="*50)

# Create dummy variables
embarked_dummies = pd.get_dummies(df['Embarked'], prefix='Embarked')
print("Dummy variables created:")
print(embarked_dummies)

# Concatenate with original dataframe
df_with_dummies = pd.concat([df, embarked_dummies], axis=1)
print("\nDataFrame with dummy variables:")
print(df_with_dummies)

# Method 2: Using pd.get_dummies() with drop_first=True
print("\n" + "="*50)
print("METHOD 2: Using pd.get_dummies() with drop_first=True")
print("="*50)

embarked_dummies_dropped = pd.get_dummies(df['Embarked'], prefix='Embarked', drop_first=True)
print("Dummy variables with first category dropped:")
print(embarked_dummies_dropped)

# Method 3: Manual mapping (your original approach)
print("\n" + "="*50)
print("METHOD 3: Manual mapping (your original approach)")
print("="*50)

df_manual = df.copy()
df_manual['Embarked_Q'] = df_manual['Embarked'].map({'C': 0, 'S': 0, 'Q': 1})
df_manual['Embarked_C'] = df_manual['Embarked'].map({'C': 1, 'S': 0, 'Q': 0})
df_manual['Embarked_S'] = df_manual['Embarked'].map({'C': 0, 'S': 1, 'Q': 0})

print("Manual mapping result:")
print(df_manual[['Embarked', 'Embarked_C', 'Embarked_S', 'Embarked_Q']])

# Method 4: Using sklearn's OneHotEncoder
print("\n" + "="*50)
print("METHOD 4: Using sklearn's OneHotEncoder")
print("="*50)

from sklearn.preprocessing import OneHotEncoder

# Create encoder
encoder = OneHotEncoder(sparse_output=False, drop=None)
embarked_encoded = encoder.fit_transform(df[['Embarked']])

# Get feature names
feature_names = encoder.get_feature_names_out(['Embarked'])

# Create DataFrame
df_sklearn = pd.DataFrame(embarked_encoded, columns=feature_names, index=df.index)
print("Sklearn OneHotEncoder result:")
print(df_sklearn)

# Method 5: Using pandas Categorical with get_dummies
print("\n" + "="*50)
print("METHOD 5: Using pandas Categorical")
print("="*50)

# Convert to categorical first
df['Embarked'] = pd.Categorical(df['Embarked'], categories=['C', 'S', 'Q'])
embarked_cat_dummies = pd.get_dummies(df['Embarked'], prefix='Embarked')
print("Categorical with get_dummies:")
print(embarked_cat_dummies)

print("\n" + "="*50)
print("RECOMMENDATIONS")
print("="*50)
print("1. Use pd.get_dummies() for simplicity and readability")
print("2. Use drop_first=True to avoid multicollinearity")
print("3. Manual mapping is good for specific control")
print("4. OneHotEncoder is better for production pipelines")
