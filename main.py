import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. LOAD THE DATASET
df = pd.read_csv('heart.csv')
print("--- 1. DATASET SUCCESSFULLY LOADED ---")
print(f"Dataset contains {df.shape[0]} rows and {df.shape[1]} columns.\n")

# 2. DATA PREPROCESSING (Converting text to numbers)
df_encoded = pd.get_dummies(df, drop_first=True)

X = df_encoded.drop('HeartDisease', axis=1)
y = df_encoded['HeartDisease']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("--- 2. DATA PREPROCESSING COMPLETE ---\n")

# 3. MODEL 1: LOGISTIC REGRESSION
lr_model = LogisticRegression()
lr_model.fit(X_train_scaled, y_train)
lr_preds = lr_model.predict(X_test_scaled)

print("=========================================")
print("     LOGISTIC REGRESSION RESULTS         ")
print("=========================================")
print("Accuracy Score:", accuracy_score(y_test, lr_preds))
print("\nClassification Report:\n", classification_report(y_test, lr_preds))
print("=========================================\n")

# 4. MODEL 2: RANDOM FOREST
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train_scaled, y_train)
rf_preds = rf_model.predict(X_test_scaled)

print("=========================================")
print("        RANDOM FOREST RESULTS            ")
print("=========================================")
print("Accuracy Score:", accuracy_score(y_test, rf_preds))
print("\nClassification Report:\n", classification_report(y_test, rf_preds))
print("=========================================")