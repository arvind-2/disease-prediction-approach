# Install necessary packages (uncomment if needed)
# !pip install pandas numpy scikit-learn xgboost

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

# ----------------------------
# Step 1: Load Dataset
# ----------------------------
# Example: Heart Disease dataset from UCI (replace path if using local CSV)
url = "https://raw.githubusercontent.com/ansh941/Machine-Learning-Datasets/main/heart.csv"
data = pd.read_csv(url)

print("Dataset Sample:")
print(data.head())

# ----------------------------
# Step 2: Preprocess Data
# ----------------------------
# Split features and target
X = data.drop('target', axis=1)
y = data['target']

# Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# ----------------------------
# Step 3: Train Models
# ----------------------------
models = {
    "SVM": SVC(kernel='linear', probability=True),
    "Logistic Regression": LogisticRegression(),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "XGBoost": xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss')
}

# Train and evaluate
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"\n{name} Results:")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

# ----------------------------
# Step 4: Predict New Patient
# ----------------------------
# Example new patient data (replace with actual features)
new_patient = np.array([[63, 1, 3, 145, 233, 1, 0, 150, 0, 2.3, 0, 0, 1]])  # Example shape must match dataset
new_patient_scaled = scaler.transform(new_patient)

# Predict with all models
for name, model in models.items():
    pred = model.predict(new_patient_scaled)
    print(f"{name} predicts: {pred[0]}")
