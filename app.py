from flask import Flask, render_template, request, redirect, url_for, session, flash
import os
import pandas as pd
from sklearn.model_selection import train_test_split
from ml_classes import DataLoader, DataPreprocessor, FeatureEngineer, ModelTrainer, ModelEvaluator, Predictor, EDAVisualizer
from joblib import dump

app = Flask(__name__)
app.config['SECRET_KEY'] = 'clave_secreta_espectacular_2025' 
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MODEL_PATH'] = 'model.joblib'
app.config['PREPROCESSOR_PATH'] = 'preprocessor.joblib'
app.config['TARGET_COL'] = 'TARGET' 
app.config['DATA_FILE'] = 'datos_prestamo.csv'

os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'file' in request.files:
            file = request.files['file']
            if file.filename == '' or not file.filename.endswith('.csv'):
                flash('Por favor, sube un archivo CSV válido.', 'danger')
                return redirect(request.url)
            
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], app.config['DATA_FILE'])
            file.save(file_path)
            session['file_path'] = file_path
            
            return train_and_evaluate(file_path)

        elif 'predict_form' in request.form:
            return handle_prediction()
            
    return render_template('index.html', step='load', metrics=None, eda_plots=None)

def train_and_evaluate(file_path):
    """Orquesta el pipeline de ML usando las clases de POO."""
    try:
        data_loader = DataLoader()
        X_raw, y, df = data_loader.execute(file_path)

        monto_col_name = data_loader._target_def_col 
        target_col_name = data_loader._target_column 
        
        eda_visualizer = EDAVisualizer()
        eda_plots = eda_visualizer.generate_plots(df, target_col_name, monto_col_name)

        feature_engineer = FeatureEngineer()
        X_fe = feature_engineer.execute(X_raw)

        X_train_raw, X_test_raw, y_train, y_test = train_test_split(X_fe, y, test_size=0.3, random_state=42, stratify=y)
        
        data_preprocessor = DataPreprocessor()
        X_train_processed = data_preprocessor.execute(X_train_raw)
        X_test_processed = data_preprocessor.preprocessor.transform(X_test_raw) 
        
        dump(data_preprocessor.preprocessor, app.config['PREPROCESSOR_PATH'])

        model_trainer = ModelTrainer()
        model, cv_scores = model_trainer.execute(X_train_processed, y_train)

        model_evaluator = ModelEvaluator(model)
        metrics, interpretation = model_evaluator.execute(X_test_processed, y_test)
        
        flash('✅ Modelo Entrenado y Evaluado con éxito. ¡Revisa los resultados!', 'success')
        
        return render_template('index.html', 
                               step='results', 
                               metrics=metrics, 
                               interpretation=interpretation,
                               cv_auc_mean=cv_scores.mean(),
                               eda_plots=eda_plots)
        
    except Exception as e:
        flash(f'❌ Error en el Pipeline ML: {e}', 'danger')
        return render_template('index.html', step='load', metrics=None, eda_plots=None)

def handle_prediction():
    """Maneja la lógica de la predicción interactiva."""
    try:
        predictor = Predictor(app.config['PREPROCESSOR_PATH'], app.config['MODEL_PATH'])
        
        input_data = {
            'TIPO_IFI': [request.form['TIPO_IFI'].upper()],
            'MONTO_CREDITO_CU': [float(request.form['MONTO_CREDITO_CU'])], 
            'PLAZOS': [float(request.form['PLAZOS'])],
            'TASA': [float(request.form['TASA'])],
            
            # Columnas dummy faltantes 
            'MONTO_VALOR_VIVIENDA': [0.0],
            'MONTO_CUOTA_INICIAL': [0.0],
            'MONTO_VAI_FECHA_CORTE': [0.0],
            'MONTO_CREDITO': [0.0], 
            'MONTO_CREDITIVO': [float(request.form['MONTO_CREDITO_CU'])], 
            
            'IFI': ['BANCO'], 
            'PROVINCIA': ['LIMA'],
            'DEPARTAMENTO': ['LIMA'],
            'DISTRITO': ['LIMA'], 
            'PRODUCTO': ['HIPOTECARIO'], 
            
            'FECHA_DESEMBOLSO': ['20240101'],
            'FECHA_CORTE': ['20240101'], 
            'UBIGEO': [150101]
        }
        
        prediction, probability = predictor.execute(input_data)
        
        # 🌟🌟🌟 CORRECCIÓN CRÍTICA DE LÓGICA 🌟🌟🌟
        # La lógica es:
        # TARGET 1 = Monto ALTO (> 200k) = Riesgo/Oportunidad ALTO (RECHAZADO en términos de riesgo, ACEPTADO en términos de monto)
        # TARGET 0 = Monto BAJO (< 200k) = Riesgo BAJO (APROBADO en términos de riesgo)
        
        if prediction == 0:
            resultado = "APROBADO (Riesgo Bajo)" 
            
            probabilidad_clase_predicha = 1 - probability 
        else:
            resultado = "RECHAZADO (Riesgo Alto)"
            
            probabilidad_clase_predicha = probability

        probabilidad = f"{probabilidad_clase_predicha*100:.2f}%"

        flash(f'Resultado Predicción: {resultado} | Probabilidad de Resultado: {probabilidad}', 'info')
        
    except Exception as e:
        flash(f'❌ Error en la Predicción: {e}. Asegúrate de que el modelo esté entrenado y los campos llenos.', 'danger')
    
    file_path = session.get('file_path')
    if file_path and os.path.exists(file_path):
        return train_and_evaluate(file_path)
    else:
        return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True)