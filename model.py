import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load Dataset
df = pd.read_csv("cravings_dataset_10000 (1).csv")

# Drop missing values (simple solution)
df = df.dropna()

# Features & Target
X = df.drop("CravingToday", axis=1)
y = df["CravingToday"]

# Encode target
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

# Categorical & Numerical Columns
categorical_cols = ["Mood", "StressLevel", "ActivityLevel", "PreviousCraving"]
numeric_cols = ["DayOfCycle", "SleepHours", "WaterIntake"]

# Preprocessing Transformer
preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ("num", "passthrough", numeric_cols)
    ]
)

# Model Pipeline
model = Pipeline([
    ("preprocess", preprocess),
    ("classifier", RandomForestClassifier())
])

# Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Train Model
model.fit(X_train, y_train)
print("Model trained successfully!")

# Save model & encoder
joblib.dump(model, "craving_model.pkl")
joblib.dump(label_encoder, "label_encoder.pkl")

print("Model saved as craving_model.pkl")
print("Label encoder saved as label_encoder.pkl")
