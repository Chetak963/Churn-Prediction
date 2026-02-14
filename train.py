import pickle
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import VotingClassifier
from sklearn.ensemble import GradientBoostingClassifier, AdaBoostClassifier
from sklearn.linear_model import LogisticRegression

output_file = 'voting_classifier.bin'

# Load data
df = pd.read_csv('Telco-Customer-Churn.csv')

# Drop ID
df.drop('customerID', axis=1, inplace=True)

# Fix TotalCharges
df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
df = df[df['tenure'] > 0]
df['TotalCharges'].fillna(df['TotalCharges'].mean(), inplace=True)

# Convert SeniorCitizen
df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

# Encode categorical columns
encoders = {}

for col in df.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le   # save encoders

# Split data
X = df.drop('Churn', axis=1)
y = df['Churn'].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=40, stratify=y
)

# Scale numeric columns
num_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
scaler = StandardScaler()

X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])

# Models
clf1 = GradientBoostingClassifier()
clf2 = LogisticRegression(max_iter=1000)
clf3 = AdaBoostClassifier()

model = VotingClassifier(
    estimators=[('gbc', clf1), ('lr', clf2), ('abc', clf3)],
    voting='soft'
)

model.fit(X_train, y_train)

feature_names = X.columns.tolist()


# Save EVERYTHING needed for Streamlit
with open('voting_classifier.bin', 'wb') as f:
    pickle.dump((model, scaler, encoders, feature_names ), f)

print("✅ Model saved successfully")
