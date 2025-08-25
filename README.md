# AI Symptom Analyzer

A web application that utilizes Natural Language Processing (NLP) and a machine learning model to predict potential medical conditions based on user-described symptoms. This project evolved from a simple similarity engine into a sophisticated diagnostic tool capable of understanding free-text input.

***

## Table of Contents
1. [Features](#features)
2. [Technology Stack](#technology-stack)
3. [Setup and Installation](#setup-and-installation)
4. [Usage](#usage)
5. [Project Structure](#project-structure)
6. [Model Details](#model-details)

***

## Features
- **Natural Language Symptom Input:** Allows users to describe their symptoms in plain English rather than selecting from a predefined list.
- **Embedding-based Similarity Search:** Uses `sentence-transformers` to convert user input and known symptoms into vector embeddings, finding the most relevant symptoms based on semantic meaning.
- **Machine Learning Diagnosis:** Employs a trained LightGBM classifier to predict one of 49 possible medical conditions based on the identified symptoms.
- **Confidence Scoring:** Each prediction is presented with a confidence score, indicating the model's certainty.
- **Web-Based Interface:** A clean and intuitive user interface built with Flask and styled with Tailwind CSS.

***

## Technology Stack
- **Backend:** Python, Flask
- **Machine Learning:** Scikit-learn, LightGBM, Pandas
- **NLP:** Sentence-Transformers, PyTorch
- **Frontend:** HTML, Tailwind CSS

***

## Setup and Installation
Follow these steps to set up and run the project locally.

### 1. Prerequisites
- Python 3.8+
- Git

### 2. Clone the Repository
Clone the repository to your local machine.

git clone [https://github.com/Dasondi/AI_Symptom_Analyser.git](https://github.com/Dasondi/AI_Symptom_Analyser.git)
cd AI_Symptom_Analyser

### 3. Create and Activate a Virtual Environment

It is highly recommended to use a virtual environment.

# Create the environment
python3 -m venv venv

# Activate the environment (macOS/Linux)
source venv/bin/activate

Install Dependencies

Install all the required libraries from the requirements.txt file.

Bash
pip install -r requirements.txt

### 4. Usage
To run the application, you must first generate the necessary NLP embeddings and then start the web server.

1. Generate Symptom Embeddings

This script needs to be run only once. It creates a symptom_embeddings.joblib file that maps symptom descriptions to their vector representations.

Bash
python create_embeddings.py

2. Run the Web Application

Start the Flask development server.

Bash
python app.py
The application will be accessible at http://127.0.0.1:5000 in your web browser.

### 5. Project Structure
A brief overview of the key files in this project.

├── app.py                      # Main Flask application, contains all backend logic.
├── create_embeddings.py        # Script to generate symptom embeddings for NLP.
├── train_advanced.py           # Script used to train the final diagnostic model.
├── diagnostic_model.joblib     # The pre-trained LightGBM classifier.
├── model_metadata.json         # Contains feature names and class labels for the model.
├── release_conditions.json     # Data file linking diseases to symptoms.
├── release_evidences.json      # Data file with questions for each symptom code.
├── templates/
│   └── index.html              # The frontend HTML file.
├── requirements.txt            # A list of all Python dependencies.
├── .gitignore                  # Specifies which files for Git to ignore.
└── README.md                   # This file.

### 6. Model Details
Model Type: LightGBM (Light Gradient Boosting Machine) Classifier

Training Data: The model was trained on the release_train_patients file from the DDxPlus dataset. This file is not included in the repository due to its large size.

Performance: On a held-out test set, the model achieved a Top-1 Accuracy of approximately 20%, which is nearly 10 times better than random chance for the 49-class problem.
