# evaluate.py

import pandas as pd
import joblib
import json
import ast
import numpy as np
from sklearn.preprocessing import MultiLabelBinarizer, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report

def preprocess_data_for_evaluation(filepath, feature_names, label_encoder_classes):
    """
    Loads and preprocesses an evaluation dataset (test or validate) to match the
    exact format the model was trained on.

    Args:
        filepath (str): The path to the patient data file (e.g., 'release_test_patients').
        feature_names (list): The list of feature names (evidence codes) from the trained model.
        label_encoder_classes (list): The list of disease classes from the trained model.

    Returns:
        tuple: A tuple containing the processed feature matrix (X) and the encoded labels (y).
    """
    print(f"--- Loading and Processing '{filepath}' ---")
    df = pd.read_csv(filepath)
    df.dropna(subset=['PATHOLOGY', 'EVIDENCES'], inplace=True)
    
    # Ensure all diseases in the evaluation set were seen during training
    df = df[df['PATHOLOGY'].isin(label_encoder_classes)].reset_index(drop=True)
    print(f"✅ Data loaded. Working with {len(df)} records.")

    # --- Feature Engineering ---
    print("🚀 Re-creating feature matrix...")
    df['EVIDENCES_list'] = df['EVIDENCES'].apply(ast.literal_eval)
    
    # Use the MultiLabelBinarizer with the classes from the training data
    mlb = MultiLabelBinarizer(classes=feature_names)
    X = mlb.fit_transform(df['EVIDENCES_list'])
    print(f"✅ Feature matrix created with shape: {X.shape}")

    # --- Label Encoding ---
    # Use the LabelEncoder with the classes from the training data
    label_encoder = LabelEncoder()
    label_encoder.classes_ = np.array(label_encoder_classes)
    y = label_encoder.transform(df['PATHOLOGY'])
    
    return X, y

def get_top_k_accuracy(model, X, y, k=3):
    """Calculates top-k accuracy."""
    probs = model.predict_proba(X)
    top_k_preds = np.argsort(probs, axis=1)[:, -k:]
    correct = [y[i] in top_k_preds[i] for i in range(len(y))]
    return sum(correct) / len(correct)

def evaluate_model():
    """
    Main function to load the model and run evaluations on test and validation sets.
    """
    print("🚀 Loading model and metadata artifacts...")
    try:
        model = joblib.load('diagnostic_model.joblib')
        with open('model_metadata.json', 'r') as f:
            model_metadata = json.load(f)
    except FileNotFoundError as e:
        print(f"❌ FATAL ERROR: Could not find model artifacts. Make sure 'diagnostic_model.joblib' and 'model_metadata.json' are present.")
        print(e)
        return

    feature_names = model_metadata['feature_names']
    label_encoder_classes = model_metadata['label_encoder_classes']
    
    # --- Evaluate on Test Set ---
    X_test, y_test = preprocess_data_for_evaluation('release_test_patients', feature_names, label_encoder_classes)
    
    print("\n--- 📊 EVALUATION REPORT: TEST DATASET ---")
    y_pred_test = model.predict(X_test)
    
    top1_acc_test = accuracy_score(y_test, y_pred_test)
    top3_acc_test = get_top_k_accuracy(model, X_test, y_test, k=3)
    top5_acc_test = get_top_k_accuracy(model, X_test, y_test, k=5)
    
    print(f"🎯 Top-1 Accuracy (Exact Match): {top1_acc_test:.2%}")
    print(f"🎯 Top-3 Accuracy: {top3_acc_test:.2%}")
    print(f"🎯 Top-5 Accuracy: {top5_acc_test:.2%}")
    print("\nDetailed Classification Report (Test Set):")
    print(classification_report(y_test, y_pred_test, target_names=label_encoder_classes, zero_division=0))

    # --- Evaluate on Validation Set ---
    X_val, y_val = preprocess_data_for_evaluation('release_validate_patients', feature_names, label_encoder_classes)

    print("\n--- 📊 EVALUATION REPORT: VALIDATION DATASET ---")
    y_pred_val = model.predict(X_val)

    top1_acc_val = accuracy_score(y_val, y_pred_val)
    top3_acc_val = get_top_k_accuracy(model, X_val, y_val, k=3)
    top5_acc_val = get_top_k_accuracy(model, X_val, y_val, k=5)

    print(f"🎯 Top-1 Accuracy (Exact Match): {top1_acc_val:.2%}")
    print(f"🎯 Top-3 Accuracy: {top3_acc_val:.2%}")
    print(f"🎯 Top-5 Accuracy: {top5_acc_val:.2%}")
    print("\nDetailed Classification Report (Validation Set):")
    print(classification_report(y_val, y_pred_val, target_names=label_encoder_classes, zero_division=0))
    print("------------------------------------------")


if __name__ == '__main__':
    evaluate_model()