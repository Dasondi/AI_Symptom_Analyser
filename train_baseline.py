# train_baseline.py - Chunk 1.2 (Corrected)

import pandas as pd
import joblib
import json
import ast # For safely parsing string-formatted lists
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

def train_baseline_model():
    """
    Loads the DDxPlus patient data, processes it into a feature matrix,
    and trains a baseline Logistic Regression model.
    """
    filepath = 'release_train_patients'
    print(f"--- Loading and Processing Full Training Data from '{filepath}' ---")

    try:
        df = pd.read_csv(filepath)
    except FileNotFoundError:
        print(f"❌ ERROR: The file '{filepath}' was not found.")
        return

    # --- 1. Data Cleaning and Preparation ---
    df.dropna(subset=['PATHOLOGY', 'EVIDENCES'], inplace=True)

    # Remove diseases with only one sample to allow for stratified splitting
    disease_counts = df['PATHOLOGY'].value_counts()
    
    # --- THIS IS THE CORRECTED LINE ---
    diseases_to_keep = disease_counts[disease_counts > 1].index
    # --- END OF FIX ---
    
    df = df[df['PATHOLOGY'].isin(diseases_to_keep)].reset_index(drop=True)

    print(f"✅ Data loaded and cleaned. Working with {len(df)} patient records.")

    # --- 2. Feature Engineering ---
    print("🚀 Starting Feature Engineering...")

    # Safely convert the 'EVIDENCES' string into a list of codes
    df['EVIDENCES_list'] = df['EVIDENCES'].apply(ast.literal_eval)

    # Use MultiLabelBinarizer to convert the list of evidence codes into a binary matrix
    mlb = MultiLabelBinarizer()
    X = mlb.fit_transform(df['EVIDENCES_list'])

    print(f"✅ Feature matrix created with shape: {X.shape}")

    # --- 3. Target Variable Encoding ---
    # Convert the disease names (e.g., 'Anemia') into numerical labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df['PATHOLOGY'])
    print(f"✅ Target variable encoded into {len(label_encoder.classes_)} unique classes.")

    # --- 4. Data Splitting ---
    print("Splitting data into training and testing sets (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print("✅ Data split successfully.")

    # --- 5. Model Training ---
    print("\nTraining the Baseline Logistic Regression model...")
    model = LogisticRegression(solver='liblinear', random_state=42, max_iter=1000)
    model.fit(X_train, y_train)
    print("✅ Baseline model training complete.")

    # --- 6. Model Evaluation ---
    print("Evaluating model performance...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("\n--- BASELINE MODEL EVALUATION REPORT ---")
    print(f"🎯 Overall Top-1 Accuracy: {accuracy:.2%}")
    print("----------------------------------------")

    # --- 7. Save Artifacts ---
    print("\n💾 Saving model and metadata artifacts...")
    joblib.dump(model, 'baseline_model.joblib')

    model_metadata = {
        "feature_names": mlb.classes_.tolist(),
        "label_encoder_classes": label_encoder.classes_.tolist()
    }
    with open('model_metadata.json', 'w') as f:
        json.dump(model_metadata, f, indent=2)

    print("✨ All artifacts saved successfully: baseline_model.joblib, model_metadata.json")
    print("\nPhase 1 is complete!")

if __name__ == '__main__':
    train_baseline_model()