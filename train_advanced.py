# train_advanced.py - Chunk 2.1

import pandas as pd
import joblib
import json
import ast
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder
from lightgbm import LGBMClassifier  # <-- Import the advanced model
from sklearn.metrics import accuracy_score

def train_advanced_model():
    """
    Trains an advanced LightGBM model without the INITIAL_EVIDENCE feature
    to create a more realistic and powerful diagnostic agent.
    """
    filepath = 'release_train_patients'
    print(f"--- Loading and Processing Data for Advanced Model ---")
    df = pd.read_csv(filepath)
    df.dropna(subset=['PATHOLOGY', 'EVIDENCES'], inplace=True)
    disease_counts = df['PATHOLOGY'].value_counts()
    diseases_to_keep = disease_counts[disease_counts > 1].index
    df = df[df['PATHOLOGY'].isin(diseases_to_keep)].reset_index(drop=True)
    print(f"✅ Data loaded and cleaned. Working with {len(df)} records.")

    print("🚀 Starting Feature Engineering (Evidence Only)...")
    df['EVIDENCES_list'] = df['EVIDENCES'].apply(ast.literal_eval)
    mlb = MultiLabelBinarizer()
    X = mlb.fit_transform(df['EVIDENCES_list'])
    print(f"✅ Feature matrix created with shape: {X.shape}")

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df['PATHOLOGY'])
    print(f"✅ Target variable encoded into {len(label_encoder.classes_)} classes.")

    print("Splitting data into training and testing sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print("✅ Data split successfully.")

    print("\nTraining the Advanced LightGBM model... (This may take a few minutes)")
    # We are now using the more powerful LightGBM model
    model = LGBMClassifier(random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    print("✅ Advanced model training complete.")

    print("Evaluating model performance...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print("\n--- ADVANCED MODEL EVALUATION REPORT ---")
    print(f"🎯 Overall Top-1 Accuracy: {accuracy:.2%}")
    print("----------------------------------------")

    print("\n💾 Saving final model and metadata artifacts...")
    joblib.dump(model, 'diagnostic_model.joblib')
    model_metadata = {
        "feature_names": mlb.classes_.tolist(),
        "label_encoder_classes": label_encoder.classes_.tolist()
    }
    with open('model_metadata.json', 'w') as f:
        json.dump(model_metadata, f, indent=2)

    print("✨ All final artifacts saved successfully: diagnostic_model.joblib, model_metadata.json")
    print("\nPhase 2 is complete!")

if __name__ == '__main__':
    train_advanced_model()