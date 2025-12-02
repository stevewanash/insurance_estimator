import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np
import joblib
from sklearn.pipeline import Pipeline

print("--- Step 1: Loading Local File ---")

file_name = 'insurance.csv'


df_insurance = pd.read_csv(file_name)

print(f"\nSUCCESS: File '{file_name}' loaded into df_insurance.")
print("\nFirst 5 Rows:")
print(df_insurance.head())
print("\nData Shape:", df_insurance.shape)

#PREPROCESSING
# 1. Separate Features (X) and Target (y)
X = df_insurance.drop('charges', axis=1)
y = df_insurance['charges']

# 2. Define Feature Groups
categorical_features = ['sex', 'smoker', 'region']

# 3. Build the Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ],
    remainder='passthrough'
)

# 4. Apply the Transformation
X_processed = preprocessor.fit_transform(X)

# 5. Split the Data (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(
    X_processed, 
    y, 
    test_size=0.2, 
    random_state=42
)

# 6. Verify the Shapes
print("--- Preprocessing Complete ---")
print(f"Original Data Shape: {df_insurance.shape}")
print(f"Processed Features Shape: {X_processed.shape}")
print(f"Training Data Shape: {X_train.shape}")
print(f"Testing Data Shape: {X_test.shape}")

new_columns = (preprocessor.named_transformers_['cat']
               .get_feature_names_out(categorical_features))
all_columns = list(new_columns) + [col for col in X.columns if col not in categorical_features]

print("\n--- Feature Names After Encoding ---")
print(all_columns)

#MODEL IMPLEMENTATION
# --- Train the Model (Random Forest) ---
rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
y_pred_rf = rf_model.predict(X_test)

rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
r2_rf = r2_score(y_test, y_pred_rf)

print(f"   RMSE: ${rmse_rf:,.2f}")
print(f"   R²:   {r2_rf:.4f} (Explains {r2_rf*100:.1f}% of variance)")

# Create a Full Pipeline (Preprocessor + Model)

final_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

# 3. Retrain on the Full Data

X = df_insurance.drop('charges', axis=1)
y = df_insurance['charges']

print("Training final pipeline...")
final_pipeline.fit(X, y)

# 4. Save the Pipeline to a file
joblib.dump(final_pipeline, 'model.pkl')
print("Success! Model saved as 'model.pkl'.")