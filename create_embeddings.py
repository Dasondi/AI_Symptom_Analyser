# create_embeddings.py

import json
import joblib
from sentence_transformers import SentenceTransformer

def create_symptom_embeddings():
    """
    Loads all evidence, cleans the text, and uses a pre-trained NLP model
    to create vector embeddings for each symptom. This creates a "meaning map"
    that our main app can use.
    """
    print("🚀 Starting embedding creation process...")

    # 1. Load a powerful, pre-trained sentence transformer model
    print("   - Loading NLP model (this might download the model on first run)...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("   - ✅ Model loaded.")

    # 2. Load our evidence data
    print("   - Loading evidence data from release_evidences.json...")
    with open('release_evidences.json', 'r') as f:
        evidence_data = json.load(f)
    print("   - ✅ Evidence loaded.")
    
    # 3. Prepare the symptom texts for embedding
    symptom_codes = []
    symptom_texts = []
    
    # We clean the question to get a concise symptom description
    # e.g., "Do you have a fever...?" -> "fever"
    for code, details in evidence_data.items():
        question = details.get('question_en', '').lower()
        # A simple cleaning process
        text = question.replace("do you have", "").replace("are you experiencing", "").replace("?", "").strip()
        if text and not details.get('is_antecedent', False):
            symptom_codes.append(code)
            symptom_texts.append(text)
            
    print(f"   - Processing {len(symptom_texts)} symptoms...")

    # 4. Generate embeddings for all symptom texts
    # This is the magic step where the NLP model converts text to vectors
    print("   - Generating embeddings for all symptoms. This may take a moment...")
    embeddings = model.encode(symptom_texts, show_progress_bar=True)
    print("   - ✅ Embeddings generated.")

    # 5. Save the final artifact
    embedding_data = {
        'codes': symptom_codes,
        'embeddings': embeddings
    }
    
    joblib.dump(embedding_data, 'symptom_embeddings.joblib')
    print("\n✅ Successfully created and saved 'symptom_embeddings.joblib'.")
    print("This file contains the 'meaning map' for all symptoms.")

if __name__ == '__main__':
    create_symptom_embeddings()