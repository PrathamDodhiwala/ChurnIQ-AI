import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import joblib

np.random.seed(42)

size = 4000

churn_data = pd.DataFrame(
    {
        "Tenure": np.random.randint(1, 72, size),
        "MonthlyCharges": np.random.randint(500, 10000, size),
        "SupportTickets": np.random.randint(0, 10, size),
        "ContractType": np.random.randint(0, 3, size),
        "SatisfactionScore": np.random.randint(1, 10, size),
        "Churn": np.random.choice([0, 1], size, p=[0.75, 0.25]),
    }
)

X = churn_data.drop("Churn", axis=1)
y = churn_data["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestClassifier(n_estimators=250, max_depth=12, random_state=42)

model.fit(X_train_scaled, y_train)

predictions = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, predictions)

print(f"Model Accuracy: {accuracy*100:.2f}%")

joblib.dump(model, "churn_model.pkl")
joblib.dump(scaler, "scaler.pkl")

churn_data.to_csv("churn_dataset.csv", index=False)

print("Training Completed")
