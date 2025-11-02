import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import io
import base64
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

FEATURES = ['Population_Density', 'Rainfall_Level', 'Water_Source', 'Sanitation_Level', 'Past_Cases']
TARGET = 'Risk_Level'
CATEGORICAL_FEATURES = ['Water_Source']

FEATURE_NAMES = []
RISK_CLASSES = []

def load_data(filepath):
    try:
        df = pd.read_csv(filepath)
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def preprocess_data(df):
    if df is None or df.empty:
        return None, None, None, None, None

    df = df.dropna()

    le = LabelEncoder()
    df[TARGET] = le.fit_transform(df[TARGET])

    global RISK_CLASSES
    RISK_CLASSES = le.classes_

    df = pd.get_dummies(df, columns=CATEGORICAL_FEATURES, drop_first=True)

    feature_cols = [col for col in df.columns if col in FEATURES or any(cat_feat in col for cat_feat in CATEGORICAL_FEATURES)]
    X = df[feature_cols]
    y = df[TARGET]

    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)
    except ValueError:
        # fallback when dataset is too small for stratification
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    global FEATURE_NAMES
    FEATURE_NAMES = X_train.columns.tolist()

    return X_train, X_test, y_train, y_test, le

def get_feature_names():
    return FEATURE_NAMES

def get_risk_classes():
    return RISK_CLASSES

def plot_to_base64(plt):
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight')
    plt.close()
    data = base64.b64encode(buf.getbuffer()).decode("ascii")
    return f"data:image/png;base64,{data}"

def generate_confusion_matrix_plot(cm, model_name, classes):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title(f'Confusion Matrix for {model_name}')
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    return plot_to_base64(plt)

def generate_performance_comparison_plot(results):
    models = list(results.keys())
    accuracies = [results[model]['accuracy'] for model in models]
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, accuracies, color=['#174085', '#13356F', '#4CAF50'])
    plt.ylim(0, 1.0)
    plt.title('Model Accuracy Comparison')
    plt.ylabel('Accuracy')
    for bar in bars:
        yval = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, round(yval, 4), ha='center', va='bottom')
    return plot_to_base64(plt)

def generate_risk_distribution_plot(df):
    if df is None or df.empty or 'Location' not in df.columns or TARGET not in df.columns:
        return None
    risk_counts = df.groupby('Location')[TARGET].value_counts().unstack(fill_value=0)
    if len(RISK_CLASSES) > 0:
        risk_counts.columns = RISK_CLASSES
    risk_counts.plot(kind='bar', stacked=True, figsize=(12, 7), colormap='viridis')
    plt.title('Cholera Risk Distribution by Location')
    plt.ylabel('Number of Cases')
    plt.xlabel('Location')
    plt.xticks(rotation=45, ha='right')
    plt.legend(title='Risk Level')
    plt.tight_layout()
    return plot_to_base64(plt)

def generate_prediction_pie_chart(predicted_class, classes):
    labels = [classes[predicted_class]]
    sizes = [100]
    colors = ['#174085']
    plt.figure(figsize=(8, 8))
    plt.pie(sizes, explode=(0.1,), labels=labels, colors=colors,
            autopct='%1.1f%%', shadow=True, startangle=140)
    plt.title('Predicted Cholera Risk Level')
    plt.axis('equal')
    return plot_to_base64(plt)

def get_prediction_form_features():
    return ['Population_Density', 'Rainfall_Level', 'Water_Source', 'Sanitation_Level', 'Past_Cases']

def get_water_source_options():
    return ['Well', 'Pipe', 'River', 'Borehole']

def get_encoded_feature_names(df):
    if df is None or df.empty:
        return []
    df_temp = df.copy()
    if TARGET not in df_temp.columns:
        df_temp[TARGET] = 'Low'
    df_temp = df_temp.dropna()
    le = LabelEncoder()
    df_temp[TARGET] = le.fit_transform(df_temp[TARGET])
    df_temp = pd.get_dummies(df_temp, columns=CATEGORICAL_FEATURES, drop_first=True)
    feature_cols = [col for col in df_temp.columns if col in FEATURES or any(cat_feat in col for cat_feat in CATEGORICAL_FEATURES)]
    return df_temp[feature_cols].columns.tolist()

# Preload sample data (if exists)
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
sample_path = os.path.join(BASE_DIR, 'uploads', 'sample_data.csv')
if os.path.exists(sample_path):
    sample_df = load_data(sample_path)
    if sample_df is not None:
        try:
            preprocess_data(sample_df.copy())
        except ValueError:
            pass
        FEATURE_NAMES = get_encoded_feature_names(sample_df)

def generate_confusion_matrix_heatmap(cm, classes):
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes)
    plt.title('Confusion Matrix')
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    return plot_to_base64(plt)
