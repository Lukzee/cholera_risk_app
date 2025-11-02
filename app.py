import os
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, flash, session
from werkzeug.utils import secure_filename

# Import custom modules
from model import train_model, evaluate_model, save_model, load_model
from utils import (
    load_data, preprocess_data, get_risk_classes, get_prediction_form_features, 
    get_water_source_options, generate_confusion_matrix_plot, 
    generate_performance_comparison_plot, generate_prediction_pie_chart,
    generate_risk_distribution_plot, get_encoded_feature_names
)

# Configuration
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'uploads')
MODEL_FOLDER = os.path.join(BASE_DIR, 'models')

ALLOWED_EXTENSIONS = {'csv'}
MODEL_NAMES = ['DecisionTree', 'RandomForest', 'SVM']

app = Flask(__name__)
app.secret_key = 'supersecretkey' # Should be a strong secret key in production
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Global variables to store data and results
# In a real application, this would be handled by a database or a more robust session management
DATA_FILE = None
MODEL_RESULTS = {}
RAW_DATA = None

def allowed_file(filename):
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def home():
    """Home page with system overview."""
    return render_template('home.html', title='System Overview')

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    """Dataset Upload Page (/upload)"""
    global DATA_FILE, RAW_DATA
    
    if request.method == 'POST':
        # Check if the post request has the file part
        if 'file' not in request.files:
            flash('No file part', 'danger')
            return redirect(request.url)
        file = request.files['file']
        # If user does not select file, browser also submits an empty part without filename
        if file.filename == '':
            flash('No selected file', 'danger')
            return redirect(request.url)
        if file and allowed_file(file.filename):
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Load and store data
            df = load_data(filepath)
            if df is not None:
                # Check for required columns
                required_cols = ['Location', 'Population_Density', 'Rainfall_Level', 'Water_Source', 'Sanitation_Level', 'Past_Cases', 'Risk_Level']
                if not all(col in df.columns for col in required_cols):
                    flash(f'Uploaded file is missing required columns: {", ".join(required_cols)}', 'danger')
                    os.remove(filepath) # Clean up
                    return redirect(request.url)
                    
                DATA_FILE = filepath
                RAW_DATA = df.to_dict() # Store raw data for dashboard
                session['data_file'] = DATA_FILE
                flash(f'File "{filename}" successfully uploaded and loaded.', 'success')
                return redirect(url_for('upload'))
            else:
                flash('Error loading data from file.', 'danger')
                os.remove(filepath) # Clean up
                return redirect(request.url)
        else:
            flash('Invalid file type. Only CSV is allowed.', 'danger')
            return redirect(request.url)

    # GET request logic
    data_summary = None
    data_loaded = False
    if 'data_file' in session:
        DATA_FILE = session['data_file']
        df = load_data(DATA_FILE)
        if df is not None:
            data_loaded = True
            data_summary = {
                'head': df.head().to_html(classes='table table-striped table-hover'),
                'columns': df.columns.tolist(),
                'shape': df.shape
            }
            # Re-load RAW_DATA if session is active but global is not set (e.g., after restart)
            if RAW_DATA is None:
                RAW_DATA = df.to_dict()
        else:
            flash('Data file not found or could not be loaded. Please re-upload.', 'warning')
            session.pop('data_file', None)
            DATA_FILE = None
            RAW_DATA = None

    return render_template('upload.html', 
                           title='Dataset Upload', 
                           data_loaded=data_loaded, 
                           data_summary=data_summary)

@app.route('/train', methods=['GET', 'POST'])
def train():
    """Model Training Page (/train)"""
    global MODEL_RESULTS
    
    if 'data_file' not in session:
        flash('Please upload a dataset first.', 'warning')
        return redirect(url_for('upload'))
        
    df = load_data(session['data_file'])
    if df is None:
        flash('Error loading data. Please re-upload.', 'danger')
        return redirect(url_for('upload'))
        
    # Use a copy of the dataframe for preprocessing to avoid modifying the original
    X_train, X_test, y_train, y_test, le = preprocess_data(df.copy())
    
    if X_train is None or X_train.empty:
        flash('Data preprocessing failed. Check your dataset size and content.', 'danger')
        return redirect(url_for('upload'))
        
    risk_classes = get_risk_classes()
    
    if request.method == 'POST':
        model_to_train = request.form.get('model_name')
        if model_to_train in MODEL_NAMES:
            try:
                # 1. Train
                model = train_model(model_to_train, X_train, y_train)
                
                # 2. Evaluate
                evaluation = evaluate_model(model, X_test, y_test, risk_classes)
                
                # 3. Save
                save_model(model, model_to_train)
                
                # 4. Store results
                MODEL_RESULTS[model_to_train] = {
                    'accuracy': evaluation['accuracy'],
                    'report': evaluation['classification_report'],
                    'cm_plot': generate_confusion_matrix_plot(evaluation['confusion_matrix'], model_to_train, risk_classes),
                    'cm_data': evaluation['confusion_matrix'].tolist() # Store raw CM data for dashboard
                }
                
                flash(f'{model_to_train} model successfully trained and saved. Accuracy: {evaluation["accuracy"]:.4f}', 'success')
            except Exception as e:
                flash(f'Error training {model_to_train}: {e}', 'danger')
        else:
            flash('Invalid model selected.', 'danger')
        
        return redirect(url_for('train'))

    # GET request logic
    # Generate performance comparison plot if results exist
    comparison_plot = None
    if MODEL_RESULTS:
        comparison_plot = generate_performance_comparison_plot(MODEL_RESULTS)
        
    # Prepare results for display
    display_results = {}
    for name, result in MODEL_RESULTS.items():
        # Convert classification report dict to a list of tuples for easier display in template
        report_data = []
        for label, metrics in result['report'].items():
            if isinstance(metrics, dict):
                report_data.append((label, metrics['precision'], metrics['recall'], metrics['f1-score'], metrics['support']))
            elif label in ['accuracy', 'macro avg', 'weighted avg']:
                # Skip summary rows for now or handle them separately
                pass
        
        display_results[name] = {
            'accuracy': result['accuracy'],
            'cm_plot': result['cm_plot'],
            'report_data': report_data,
            'report_summary': {k: v for k, v in result['report'].items() if k in ['accuracy', 'macro avg', 'weighted avg']}
        }

    return render_template('train.html', 
                           title='Model Training', 
                           model_names=MODEL_NAMES, 
                           results=display_results,
                           comparison_plot=comparison_plot)

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    """Prediction Page (/predict)"""
    
    if not MODEL_RESULTS:
        flash('Please train at least one model first.', 'warning')
        return redirect(url_for('train'))
        
    # Use the best performing model for prediction by default
    default_model_name = max(MODEL_RESULTS, key=lambda k: MODEL_RESULTS[k]['accuracy'])
    
    # Load data to get feature names for one-hot encoding alignment
    df = load_data(session.get('data_file'))
    if df is None:
        flash('Data file not found. Please re-upload.', 'danger')
        return redirect(url_for('upload'))
        
    # Get necessary utility data
    features = get_prediction_form_features()
    water_source_options = get_water_source_options()
    risk_classes = get_risk_classes()
    encoded_feature_names = get_encoded_feature_names(df)
    
    prediction_result = None
    prediction_plot = None
    
    if request.method == 'POST':
        try:
            # 1. Get form data
            form_data = {feat: request.form.get(feat) for feat in features}
            
            # 2. Prepare input for prediction
            # Create a DataFrame from the single input
            input_df = pd.DataFrame([form_data])
            
            # Convert numerical features to appropriate types
            for col in ['Population_Density', 'Rainfall_Level', 'Sanitation_Level', 'Past_Cases']:
                input_df[col] = pd.to_numeric(input_df[col], errors='coerce')
            
            # One-hot encode the categorical feature
            input_df = pd.get_dummies(input_df, columns=['Water_Source'], drop_first=True)
            
            # 3. Align columns with the trained model's features
            # Create a zero-filled DataFrame with all expected encoded feature names
            aligned_input = pd.DataFrame(0, index=[0], columns=encoded_feature_names)
            
            # Copy the values from the input_df to the aligned_input
            for col in input_df.columns:
                if col in aligned_input.columns:
                    aligned_input[col] = input_df[col].iloc[0] # Use iloc[0] to get the value
            
            # 4. Load and Predict
            model = load_model(default_model_name)
            if model is None:
                flash(f'Could not load model: {default_model_name}. Please re-train.', 'danger')
                return redirect(url_for('train'))
                
            prediction_encoded = model.predict(aligned_input)[0]
            prediction_label = risk_classes[prediction_encoded]
            
            # 5. Store and plot result
            prediction_result = {
                'model': default_model_name,
                'input': form_data,
                'predicted_risk': prediction_label
            }
            
            prediction_plot = generate_prediction_pie_chart(prediction_encoded, risk_classes)
            
            flash(f'Prediction successful! Predicted Risk Level: {prediction_label}', 'success')
            
        except Exception as e:
            flash(f'Prediction failed: {e}', 'danger')
            
    return render_template('predict.html', 
                           title='Cholera Risk Prediction', 
                           features=features,
                           water_source_options=water_source_options,
                           model_name=default_model_name,
                           prediction_result=prediction_result,
                           prediction_plot=prediction_plot)

@app.route('/dashboard')
def dashboard():
    """Analytics Dashboard (/dashboard)"""
    
    if not MODEL_RESULTS:
        flash('Please train models first to view the dashboard.', 'warning')
        return redirect(url_for('train'))
        
    if RAW_DATA is None:
        flash('Raw data not available. Please re-upload the dataset.', 'warning')
        return redirect(url_for('upload'))
        
    # 1. Model Accuracy Comparison (already generated in /train)
    comparison_plot = generate_performance_comparison_plot(MODEL_RESULTS)
    
    # 2. Risk Distribution by Area
    raw_df = pd.DataFrame(RAW_DATA)
    risk_distribution_plot = generate_risk_distribution_plot(raw_df)
    
    # 3. Confusion Matrix Heatmap (for the best performing model)
    best_model_name = max(MODEL_RESULTS, key=lambda k: MODEL_RESULTS[k]['accuracy'])
    best_model_result = MODEL_RESULTS[best_model_name]
    
    # We'll re-generate the plot using the raw data stored in the results
    cm_plot = generate_confusion_matrix_plot(
        pd.DataFrame(best_model_result['cm_data']), 
        best_model_name, 
        get_risk_classes()
    )
    
    return render_template('dashboard.html', 
                           title='Analytics Dashboard',
                           comparison_plot=comparison_plot,
                           risk_distribution_plot=risk_distribution_plot,
                           cm_plot=cm_plot,
                           best_model_name=best_model_name)

if __name__ == '__main__':
    # Ensure uploads and models directories exist
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    os.makedirs(MODEL_FOLDER, exist_ok=True)
    app.run(debug=True)
