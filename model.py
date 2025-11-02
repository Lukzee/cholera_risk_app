import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

import os
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
MODEL_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(MODEL_DIR, exist_ok=True)

def train_model(model_name, X_train, y_train):
    """Trains the specified machine learning model."""
    if model_name == 'DecisionTree':
        model = DecisionTreeClassifier(random_state=42)
    elif model_name == 'RandomForest':
        model = RandomForestClassifier(random_state=42)
    elif model_name == 'SVM':
        # Use a linear kernel for simplicity and speed with small datasets
        model = SVC(kernel='linear', random_state=42)
    else:
        raise ValueError(f"Unknown model name: {model_name}")
        
    model.fit(X_train, y_train)
    return model

def evaluate_model(model, X_test, y_test, classes):
    """Evaluates the trained model and returns metrics."""
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=classes, output_dict=True)
    
    return {
        'accuracy': accuracy,
        'confusion_matrix': cm,
        'classification_report': report
    }

def save_model(model, model_name):
    """Saves the trained model to the /models directory."""
    filepath = os.path.join(MODEL_DIR, f'{model_name}.joblib')
    joblib.dump(model, filepath)
    return filepath

def load_model(model_name):
    """Loads a trained model from the /models directory."""
    filepath = os.path.join(MODEL_DIR, f'{model_name}.joblib')
    try:
        model = joblib.load(filepath)
        return model
    except FileNotFoundError:
        return None
