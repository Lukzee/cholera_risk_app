# A Machine Learning–Based Cholera Risk Prediction System

This is a Flask-based web application that implements a machine learning system to predict the risk level of a cholera outbreak (Low, Medium, or High) based on environmental and historical data.

## Features

*   **Dataset Upload:** Upload a CSV file containing cholera-related data.
*   **Model Training:** Train and evaluate three different machine learning models: Decision Tree, Random Forest, and Support Vector Machine (SVM).
*   **Model Evaluation:** View model accuracy, confusion matrix, and classification reports.
*   **Prediction:** Predict the cholera risk level for new input data through a web form.
*   **Analytics Dashboard:** Visualize model performance comparisons, risk distribution, and confusion matrices using Matplotlib charts.

## Project Structure

```
cholera_risk_app/
├── app.py              # Main Flask application file with all routes
├── model.py            # Functions for ML model training, evaluation, and saving
├── utils.py            # Utility functions for data preprocessing and chart generation
├── /templates          # HTML templates for the web interface
│   ├── base.html
│   ├── home.html
│   ├── upload.html
│   ├── train.html
│   ├── predict.html
│   └── dashboard.html
├── /static             # Static files (CSS, JS, images)
│   ├── css/
│   └── js/
├── /uploads            # Directory for uploaded datasets
├── /models             # Directory for saved trained models (.joblib files)
├── requirements.txt    # Python dependencies
└── README.md           # Project documentation
```

## Setup and Run

### 1. Prerequisites

You need Python 3.x installed on your system.

### 2. Installation

Navigate to the project directory and install the required Python packages:

```bash
cd cholera_risk_app
pip install -r requirements.txt
```

### 3. Running the Application

Start the Flask development server:

```bash
python app.py
```

The application will be accessible at `http://127.0.0.1:5000/`.

## Usage Workflow

1.  **Home (`/`):** System overview and introduction.
2.  **Upload Data (`/upload`):** Upload your CSV dataset. A sample dataset is included in the `uploads` folder for initial testing.
3.  **Train Model (`/train`):** Select a model (Decision Tree, Random Forest, or SVM) and click "Train Model". The results (accuracy, confusion matrix, report) will be displayed.
4.  **Predict Risk (`/predict`):** Enter new parameters into the form to get a real-time cholera risk prediction from the best-performing model.
5.  **Dashboard (`/dashboard`):** View the aggregated analytics, including model comparison, risk distribution, and the confusion matrix of the best model.

## Dataset Format

The uploaded CSV file must contain the following columns:

| Column Name | Description | Example Values |
| :--- | :--- | :--- |
| **Location** | Geographical area | Ibadan, Lagos, Kano |
| **Population_Density** | Population per unit area | 1200, 3500 |
| **Rainfall_Level** | Annual rainfall in mm | 240, 300 |
| **Water_Source** | Primary water source | Well, Pipe, River, Borehole |
| **Sanitation_Level** | Sanitation quality score (1-5) | 1, 5 |
| **Past_Cases** | Number of past cholera cases | 56, 20 |
| **Risk_Level** | Target variable | High, Medium, Low |
