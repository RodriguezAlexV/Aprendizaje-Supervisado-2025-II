import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import io
import base64
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from joblib import dump, load

# CLASE BASE PARA ABSTRACCIÓN Y HERENCIA
class BaseMLComponent:
    """Clase base que implementa Abstracción y Encapsulamiento."""
    def __init__(self):
        # Atributos protegidos
        self._data = None
        self._target_column = None
        
    def execute(self, *args, **kwargs):
        """Método abstracto para la ejecución del pipeline (Polimorfismo)."""
        raise NotImplementedError("El método 'execute' debe ser implementado por la subclase.")

# CLASES DEL PIPELINE ML (POO - SRP)

class DataLoader(BaseMLComponent):
    """Carga y gestión de datos. (SRP: Solo carga y definición de TARGET)"""
    # 🌟 CAMBIO CRÍTICO: Umbral reducido a $50,000 para forzar más TARGET=1
    def __init__(self, target_def_col='MONTO_CREDITO_CU', target_name='TARGET', threshold=50000): 
        super().__init__()
        self._target_def_col = target_def_col # Nombre base de la columna de monto
        self._target_column = target_name 
        self._threshold = threshold
        
    def execute(self, file_path):
        """Carga el CSV, crea la variable objetivo, y limpia las columnas."""
        try:
            # Detección del separador
            with open(file_path, 'r', encoding='utf-8') as f:
                header = f.readline()
                sep = ';' if ';' in header else ','
                
            df = pd.read_csv(file_path, sep=sep, encoding='utf-8')
            
            # Limpiar nombres de columnas (eliminar espacios y convertirlos a mayúsculas)
            df.columns = df.columns.str.strip().str.replace(' ', '_').str.upper()
            
            # 1. Ajustar el nombre de la columna target si no coincide
            if self._target_def_col not in df.columns:
                for possible_col in ['MONTO_CREDITO_CU', 'MONTO_CREDITIVO', 'MONTO_CREDITO']:
                    if possible_col in df.columns:
                        self._target_def_col = possible_col
                        break
                else:
                    raise KeyError(f"No se encontró la columna de monto clave. Se buscó: MONTO_CREDITO_CU/MONTO_CREDITIVO.")

            # 2. Limpieza de valores numéricos clave (reemplazar comas por puntos)
            cols_to_clean = [self._target_def_col, 'PLAZOS', 'TASA', 'MONTO_VAI_FECHA_CORTE'] 
            for col in cols_to_clean:
                if col in df.columns:
                    df[col] = pd.to_numeric(
                        df[col].astype(str).str.replace(',', '.', regex=True).str.replace(' ', '', regex=True),
                        errors='coerce'
                    )
            
            # 3. Creación de la Variable Objetivo Binaria
            # Imputamos la media a los nulos antes de crear el target (sólo para esta columna)
            df[self._target_def_col] = df[self._target_def_col].fillna(df[self._target_def_col].mean())
            # 💡 Variable Objetivo (TARGET) definida: 1 si el monto de crédito es ALTO (> 200k), 0 si es bajo.
            df[self._target_column] = (df[self._target_def_col] > self._threshold).astype(int) 

            X = df.drop(columns=[self._target_column], errors='ignore')
            y = df[self._target_column]
            self._data = df 

            return X, y, self._data
        
        except Exception as e:
            raise Exception(f"Error en DataLoader. Falló la lectura, limpieza o validación de datos: {e}")

class DataPreprocessor(BaseMLComponent):
    """Preprocesamiento y transformación de datos. (SRP: Solo preparación de datos)"""
    def __init__(self):
        super().__init__()
        self.preprocessor = None
        self.numerical_features = []
        self.categorical_features = []

    def _identify_features(self, X):
        """Identifica tipos de características para el preprocesamiento."""
        # Excluir columnas de ID/Fecha
        exclude_cols = ['FECHA_DESEMBOLSO', 'UBIGEO', 'DEPARTAMENTO', 'FECHA_CORTE']
        
        self.numerical_features = X.select_dtypes(include=np.number).columns.tolist()
        self.numerical_features = [col for col in self.numerical_features if col not in exclude_cols]
        
        self.categorical_features = X.select_dtypes(include=['object']).columns.tolist()
        self.categorical_features = [col for col in self.categorical_features if col not in exclude_cols]

    def execute(self, X):
        """Define y aplica el pipeline de preprocesamiento (Imputación + Normalización/OHE)."""
        self._identify_features(X)

        numerical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='mean')),
            ('scaler', StandardScaler())
        ])

        categorical_pipeline = Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore'))
        ])

        # ColumnTransformer espera TODAS las columnas que vio en el entrenamiento para la transformación
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_pipeline, self.numerical_features),
                ('cat', categorical_pipeline, self.categorical_features)
            ],
            remainder='drop' 
        )
        
        X_processed = self.preprocessor.fit_transform(X) 
        return X_processed

class FeatureEngineer(BaseMLComponent):
    """Creación y selección de características. (SRP: Solo Feature Engineering)"""
    def execute(self, X_raw):
        """Crea una característica (ratio) para mejorar el modelo."""
        X = X_raw.copy()
        
        # Identificar las columnas correctas
        monto_col = next((col for col in ['MONTO_CREDITO_CU', 'MONTO_CREDITIVO'] if col in X.columns), None)
        plazos_col = 'PLAZOS'
        
        if monto_col and plazos_col in X.columns:
            # Asegurarse que están limpios y rellenar nulos
            X[plazos_col] = X[plazos_col].fillna(1)
            X[monto_col] = X[monto_col].fillna(0)

            # Creación de característica: Ratio de monto sobre plazos
            X['RATIO_MONTO_PLAZOS'] = np.where(X[plazos_col] != 0, 
                                               X[monto_col] / X[plazos_col], 
                                               0)
        else:
             # Necesario para que el preprocesador no falle en la columna
             X['RATIO_MONTO_PLAZOS'] = 0
        
        return X

class ModelTrainer(BaseMLComponent):
    """Entrenamiento y ajuste del modelo. (SRP: Solo entrenamiento y validación)"""
    def __init__(self):
        super().__init__()
        
        # 🌟 LÍNEA CRÍTICA: Cambiar a Random Forest (Bosque Aleatorio)
        from sklearn.ensemble import RandomForestClassifier 
        self._model = RandomForestClassifier(
            random_state=42, 
            n_estimators=100, # 100 árboles
            max_depth=5, 
            class_weight='balanced' # <-- FUERZA AL MODELO A PONER ÉNFASIS EN LA CLASE DE RIESGO
        ) 
        
    def execute(self, X_train, y_train):
        """Entrena el modelo y aplica Validación Cruzada."""
        self._model.fit(X_train, y_train)
        # Validación Cruzada
        cv_scores = cross_val_score(self._model, X_train, y_train, cv=5, scoring='roc_auc')
        dump(self._model, 'model.joblib')
        return self._model, cv_scores

class ModelEvaluator(BaseMLComponent):
    """Evaluación y métricas del modelo. (SRP: Solo cálculo de métricas e interpretación)"""
    def __init__(self, model):
        super().__init__()
        self.model = model
    def execute(self, X_test, y_test):
        """Calcula todas las métricas de clasificación."""
        y_pred = self.model.predict(X_test)
        y_prob = self.model.predict_proba(X_test)[:, 1] 

        metrics = {
            'Exactitud': accuracy_score(y_test, y_pred),
            'Precisión': precision_score(y_test, y_pred, zero_division=0),
            'Recall': recall_score(y_test, y_pred, zero_division=0),
            'F1-Score': f1_score(y_test, y_pred, zero_division=0),
            'ROC-AUC': roc_auc_score(y_test, y_prob),
            'Confusion Matrix': confusion_matrix(y_test, y_pred).tolist()
        }
        
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        interpretation = {
            'True Positives (TP)': int(tp), 
            'True Negatives (TN)': int(tn), 
            'False Positives (FP)': int(fp), 
            'False Negatives (FN)': int(fn),
        }
        
        return metrics, interpretation

class Predictor(BaseMLComponent):
    """Realizar predicciones en nuevos datos. (SRP: Solo predicción)"""
    def __init__(self, preprocessor_path='preprocessor.joblib', model_path='model.joblib'):
        super().__init__()
        try:
            self.preprocessor = load(preprocessor_path)
            self.model = load(model_path)
        except FileNotFoundError:
             self.preprocessor = None
             self.model = None

    def execute(self, new_data_dict):
        """Realiza la predicción y retorna la probabilidad."""
        if self.preprocessor is None or self.model is None:
            raise Exception("Modelo o Preprocesador no cargado. Entrena el modelo primero.")
        
        # 1. Crear DataFrame, asegurando mayúsculas y limpieza
        input_df = pd.DataFrame(new_data_dict)
        input_df.columns = input_df.columns.str.upper()

        # 2. Re-calcular Feature Engineering (Ratio)
        monto_col = next((col for col in ['MONTO_CREDITO_CU', 'MONTO_CREDITIVO'] if col in input_df.columns), None)
        plazos_col = 'PLAZOS'

        # Asegurar que se puede calcular el ratio, rellenando nulos
        plazos_val = input_df[plazos_col].iloc[0] if plazos_col in input_df.columns else 1
        monto_val = input_df[monto_col].iloc[0] if monto_col and monto_col in input_df.columns else 0
        
        if plazos_val != 0:
            input_df['RATIO_MONTO_PLAZOS'] = monto_val / plazos_val
        else:
            input_df['RATIO_MONTO_PLAZOS'] = 0.0
            
        # 3. Transformar los datos
        new_data_processed = self.preprocessor.transform(input_df)
        
        # 4. Predicción
        prediction = self.model.predict(new_data_processed)
        probability = self.model.predict_proba(new_data_processed)[:, 1]
        
        return prediction[0], probability[0]

class EDAVisualizer:
    """Clase separada para la generación de gráficos de Análisis Exploratorio de Datos."""
    
    #CORRECCIÓN: Aceptar el nombre de la columna de monto (monto_col)
    def generate_plots(self, df, target_col, monto_col):
        """Genera gráficos de EDA básicos (Distribución y Boxplot)."""
        plots = {}
        
        # 1. Distribución de la Variable Objetivo
        fig, ax = plt.subplots(figsize=(7, 5))
        df[target_col].value_counts().plot(kind='bar', ax=ax, color=['#007bff', '#28a745'])
        ax.set_title(f'Distribución de {target_col}', fontsize=14)
        ax.set_xlabel('Clase (0: Baja Prob. Préstamo, 1: Alta Prob. Préstamo)', fontsize=12)
        ax.set_ylabel('Frecuencia', fontsize=12)
        ax.tick_params(axis='x', rotation=0)
        buf = io.BytesIO()
        plt.tight_layout()
        fig.savefig(buf, format='png')
        plots['target_distribution'] = base64.b64encode(buf.getvalue()).decode('utf-8')
        plt.close(fig)

        if monto_col and monto_col in df.columns:
            fig, ax = plt.subplots(figsize=(8, 6))
            df.boxplot(column=[monto_col], by=target_col, ax=ax, grid=False, 
                       patch_artist=True, boxprops=dict(facecolor='#ffc107', color='black'))
            ax.set_title(f'{monto_col} vs Clase TARGET (Log Scale)', fontsize=14)
            ax.set_xlabel('TARGET (0/1)', fontsize=12)
            ax.set_ylabel(monto_col, fontsize=12)
            ax.set_yscale('log')
            plt.suptitle('') 
            buf = io.BytesIO()
            plt.tight_layout()
            fig.savefig(buf, format='png')
            plots['monto_boxplot'] = base64.b64encode(buf.getvalue()).decode('utf-8')
            plt.close(fig)
        else:
             plots['monto_boxplot'] = None 

        return plots