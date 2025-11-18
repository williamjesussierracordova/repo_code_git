"""
Script completo para clasificación de imágenes de pulmones en 3 clases:
benign, normal, malignant usando arquitectura híbrida CNN + LSTM

Requisitos (requirements.txt):
tensorflow==2.13.0
numpy==1.24.3
pandas==2.0.3
scikit-learn==1.3.0
matplotlib==3.7.2
seaborn==0.12.2
Pillow==10.0.0
"""

import os
import random
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_auc_score, 
    roc_curve, auc, precision_recall_fscore_support
)
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import shutil

# ============================================================================
# CONFIGURACIÓN Y SEMILLAS PARA REPRODUCIBILIDAD
# ============================================================================

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Parámetros del modelo
IMG_SIZE = 512
BATCH_SIZE = 8  # Ajustado para CPU y 512x512
EPOCHS = 50
LEARNING_RATE = 1e-4
CLASS_NAMES = ['benign', 'normal', 'malignant']

# Directorios
DATASET_ALL = 'dataset_all'  # Si necesitas crear particiones
DATASET_DIR = 'dataset'
RESULTS_DIR = 'results'
MODEL_SAVE_PATH = 'results/best_model.h5'

# ============================================================================
# FUNCIÓN PARA CREAR PARTICIONES TRAIN/VAL/TEST
# ============================================================================

def create_dataset_splits(source_dir, dest_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Crea particiones train/val/test desde una carpeta con estructura:
    source_dir/
        benign/
        normal/
        malignant/
    """
    print(f"Creando particiones desde {source_dir}...")
    
    if os.path.exists(dest_dir):
        print(f"El directorio {dest_dir} ya existe. Saltando creación de particiones.")
        return
    
    splits = ['train', 'val', 'test']
    ratios = [train_ratio, val_ratio, test_ratio]
    
    for split in splits:
        for class_name in CLASS_NAMES:
            os.makedirs(os.path.join(dest_dir, split, class_name), exist_ok=True)
    
    for class_name in CLASS_NAMES:
        class_path = os.path.join(source_dir, class_name)
        if not os.path.exists(class_path):
            print(f"Advertencia: {class_path} no existe")
            continue
        
        # Obtener todas las imágenes
        images = [f for f in os.listdir(class_path) 
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        random.shuffle(images)
        
        total = len(images)
        train_end = int(total * train_ratio)
        val_end = train_end + int(total * val_ratio)
        
        # Dividir imágenes
        train_imgs = images[:train_end]
        val_imgs = images[train_end:val_end]
        test_imgs = images[val_end:]
        
        # Copiar archivos
        for img in train_imgs:
            shutil.copy2(
                os.path.join(class_path, img),
                os.path.join(dest_dir, 'train', class_name, img)
            )
        for img in val_imgs:
            shutil.copy2(
                os.path.join(class_path, img),
                os.path.join(dest_dir, 'val', class_name, img)
            )
        for img in test_imgs:
            shutil.copy2(
                os.path.join(class_path, img),
                os.path.join(dest_dir, 'test', class_name, img)
            )
        
        print(f"{class_name}: {len(train_imgs)} train, {len(val_imgs)} val, {len(test_imgs)} test")

# ============================================================================
# GENERADORES DE DATOS CON AUMENTO
# ============================================================================

def create_data_generators():
    """
    Crea generadores de datos con aumento para train y sin aumento para val/test.
    El aumento ayuda especialmente a la clase minoritaria (benign con 168 imágenes).
    """
    
    # Generador de entrenamiento CON aumento de datos agresivo
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,           # Rotaciones hasta ±20 grados
        width_shift_range=0.15,      # Desplazamiento horizontal
        height_shift_range=0.15,     # Desplazamiento vertical
        shear_range=0.15,            # Transformación de corte
        zoom_range=0.15,             # Zoom in/out
        horizontal_flip=True,        # Flip horizontal
        vertical_flip=True,          # Flip vertical (útil en imágenes médicas)
        brightness_range=[0.8, 1.2], # Variación de brillo
        fill_mode='nearest'
    )
    
    # Generadores de validación y test SIN aumento (solo normalización)
    val_test_datagen = ImageDataGenerator(rescale=1./255)
    
    # Cargar datos
    train_generator = train_datagen.flow_from_directory(
        os.path.join(DATASET_DIR, 'train'),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=CLASS_NAMES,
        shuffle=True,
        seed=SEED
    )
    
    val_generator = val_test_datagen.flow_from_directory(
        os.path.join(DATASET_DIR, 'val'),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=CLASS_NAMES,
        shuffle=False,
        seed=SEED
    )
    
    test_generator = val_test_datagen.flow_from_directory(
        os.path.join(DATASET_DIR, 'test'),
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode='categorical',
        classes=CLASS_NAMES,
        shuffle=False,
        seed=SEED
    )
    
    return train_generator, val_generator, test_generator

# ============================================================================
# CÁLCULO DE CLASS WEIGHTS PARA MANEJAR DESBALANCEO
# ============================================================================

def calculate_class_weights(train_generator):
    """
    Calcula pesos de clase para contrarrestar el desbalanceo:
    benign: 168, normal: 416, malignant: 561
    
    Usamos class_weight en lugar de oversampling para mantener la 
    diversidad del dataset y evitar overfitting en las pocas imágenes benignas.
    """
    # Obtener etiquetas de todas las imágenes de entrenamiento
    labels = train_generator.classes
    
    # Calcular pesos
    class_weights = compute_class_weight(
        class_weight='balanced',
        classes=np.unique(labels),
        y=labels
    )
    
    class_weight_dict = dict(enumerate(class_weights))
    
    print("\n=== Class Weights (para compensar desbalanceo) ===")
    for idx, class_name in enumerate(CLASS_NAMES):
        count = np.sum(labels == idx)
        print(f"{class_name}: {count} imágenes, peso: {class_weight_dict[idx]:.3f}")
    
    return class_weight_dict

# ============================================================================
# CONSTRUCCIÓN DEL MODELO HÍBRIDO CNN + LSTM
# ============================================================================

def build_cnn_lstm_model(input_shape=(IMG_SIZE, IMG_SIZE, 3), num_classes=3):
    """
    Arquitectura híbrida CNN + LSTM:
    
    1. Encoder CNN: Extrae características espaciales de la imagen
    2. Conversión a secuencia: Transforma el feature map en secuencia temporal
    3. LSTM Bidireccional: Captura dependencias secuenciales en las características
    4. Clasificador: Dense layers con softmax
    
    Estrategia de secuencia:
    - Usamos el feature map de la CNN (reducido a ej. 16x16x256)
    - Lo reshape a (256, 256) interpretando cada canal como un timestep
    - LSTM procesa esta secuencia para capturar relaciones entre features
    """
    
    inputs = layers.Input(shape=input_shape)
    
    # ========================
    # ENCODER CNN
    # ========================
    # Bloque 1: 512x512 -> 256x256
    x = layers.Conv2D(32, (3, 3), padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(32, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    # Bloque 2: 256x256 -> 128x128
    x = layers.Conv2D(64, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(64, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    # Bloque 3: 128x128 -> 64x64
    x = layers.Conv2D(128, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(128, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.25)(x)
    
    # Bloque 4: 64x64 -> 32x32
    x = layers.Conv2D(256, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.Conv2D(256, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    x = layers.Dropout(0.3)(x)
    
    # Bloque 5: 32x32 -> 16x16
    x = layers.Conv2D(256, (3, 3), padding='same')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Activation('relu')(x)
    x = layers.MaxPooling2D((2, 2))(x)
    
    # En este punto tenemos: (batch, 16, 16, 256)
    
    # ========================
    # CONVERSIÓN A SECUENCIA
    # ========================
    # Estrategia: Aplanar espacialmente y tratar canales como features por timestep
    # Reshape: (batch, 16, 16, 256) -> (batch, 16*16, 256) = (batch, 256, 256)
    # Cada uno de los 256 "timesteps" representa una posición espacial con 256 features
    
    shape_before_lstm = x.shape
    print(f"Shape antes de LSTM: {shape_before_lstm}")
    
    # Permute para tener (batch, height*width, channels)
    x = layers.Reshape((16*16, 256))(x)  # (batch, 256 timesteps, 256 features)
    
    # ========================
    # LSTM BIDIRECCIONAL
    # ========================
    # Captura dependencias secuenciales bidireccionales en el espacio de features
    x = layers.Bidirectional(
        layers.LSTM(128, return_sequences=True, dropout=0.3, recurrent_dropout=0.2)
    )(x)
    
    # Segunda capa LSTM (opcional, pero útil para mayor capacidad)
    x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=False, dropout=0.3, recurrent_dropout=0.2)
    )(x)
    
    # ========================
    # CLASIFICADOR
    # ========================
    x = layers.Dense(128, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.5)(x)
    
    x = layers.Dense(64, activation='relu')(x)
    x = layers.Dropout(0.4)(x)
    
    outputs = layers.Dense(num_classes, activation='softmax')(x)
    
    model = models.Model(inputs=inputs, outputs=outputs, name='CNN_LSTM_LungClassifier')
    
    return model

# ============================================================================
# ENTRENAMIENTO
# ============================================================================

def train_model(model, train_gen, val_gen, class_weights):
    """
    Entrena el modelo con callbacks para guardar el mejor modelo y early stopping.
    """
    
    # Compilar modelo con Adam optimizer y métricas relevantes
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=[
            'accuracy',
            keras.metrics.AUC(name='auc', multi_label=False)  # AUC one-vs-rest
        ]
    )
    
    # Callbacks
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    callbacks = [
        # Guardar el mejor modelo según val_auc
        ModelCheckpoint(
            MODEL_SAVE_PATH,
            monitor='val_auc',
            mode='max',
            save_best_only=True,
            verbose=1
        ),
        
        # Early stopping si no mejora en 10 epochs
        EarlyStopping(
            monitor='val_auc',
            mode='max',
            patience=10,
            verbose=1,
            restore_best_weights=True
        ),
        
        # Reducir learning rate si val_loss no mejora
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        )
    ]
    
    print("\n=== Iniciando Entrenamiento ===")
    print(f"Usando class_weight para manejar desbalanceo de clases")
    
    # Entrenar
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1
    )
    
    return history

# ============================================================================
# EVALUACIÓN Y MÉTRICAS
# ============================================================================

def evaluate_model(model, test_gen):
    """
    Evalúa el modelo en el conjunto de test y genera métricas completas:
    - Matriz de confusión
    - AUC-ROC por clase y macro
    - Precision, Recall, F1-Score
    - Classification report
    - Curvas ROC
    - CSV con predicciones
    """
    
    print("\n=== Evaluación en Test Set ===")
    
    # Obtener predicciones
    test_gen.reset()
    y_pred_proba = model.predict(test_gen, verbose=1)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_true = test_gen.classes
    
    # Filenames para el CSV
    filenames = [test_gen.filenames[i] for i in range(len(test_gen.filenames))]
    
    # ========================
    # MÉTRICAS GENERALES
    # ========================
    accuracy = np.mean(y_pred == y_true)
    print(f"\nAccuracy: {accuracy:.4f}")
    
    # Classification Report
    print("\n=== Classification Report ===")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))
    
    # Precision, Recall, F1 por clase
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2]
    )
    
    print("\n=== Métricas por Clase ===")
    for i, class_name in enumerate(CLASS_NAMES):
        print(f"{class_name}:")
        print(f"  Precision: {precision[i]:.4f}")
        print(f"  Recall:    {recall[i]:.4f}")
        print(f"  F1-Score:  {f1[i]:.4f}")
        print(f"  Support:   {support[i]}")
    
    # ========================
    # MATRIZ DE CONFUSIÓN
    # ========================
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
    plt.title('Matriz de Confusión')
    plt.ylabel('Etiqueta Real')
    plt.xlabel('Etiqueta Predicha')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'confusion_matrix.png'), dpi=150)
    print(f"\nMatriz de confusión guardada en {RESULTS_DIR}/confusion_matrix.png")
    plt.close()
    
    # ========================
    # AUC-ROC
    # ========================
    # Convertir y_true a formato one-hot para AUC
    y_true_onehot = keras.utils.to_categorical(y_true, num_classes=3)
    
    # AUC por clase (One-vs-Rest)
    auc_scores = {}
    for i, class_name in enumerate(CLASS_NAMES):
        auc_scores[class_name] = roc_auc_score(
            y_true_onehot[:, i], y_pred_proba[:, i]
        )
    
    # AUC macro
    auc_macro = roc_auc_score(y_true_onehot, y_pred_proba, average='macro')
    
    print("\n=== AUC-ROC Scores ===")
    print(f"AUC Macro: {auc_macro:.4f}")
    for class_name, score in auc_scores.items():
        print(f"AUC {class_name}: {score:.4f}")
    
    # ========================
    # CURVAS ROC
    # ========================
    plt.figure(figsize=(12, 8))
    
    for i, class_name in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(y_true_onehot[:, i], y_pred_proba[:, i])
        roc_auc = auc(fpr, tpr)
        
        plt.plot(fpr, tpr, lw=2, 
                label=f'{class_name} (AUC = {roc_auc:.3f})')
    
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Random')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Curvas ROC por Clase')
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'roc_curves.png'), dpi=150)
    print(f"Curvas ROC guardadas en {RESULTS_DIR}/roc_curves.png")
    plt.close()
    
    # ========================
    # CSV CON PREDICCIONES
    # ========================
    results_df = pd.DataFrame({
        'filename': filenames,
        'true_label': [CLASS_NAMES[i] for i in y_true],
        'pred_label': [CLASS_NAMES[i] for i in y_pred],
        'prob_benign': y_pred_proba[:, 0],
        'prob_normal': y_pred_proba[:, 1],
        'prob_malignant': y_pred_proba[:, 2]
    })
    
    csv_path = os.path.join(RESULTS_DIR, 'predictions.csv')
    results_df.to_csv(csv_path, index=False)
    print(f"\nPredicciones guardadas en {csv_path}")
    
    return {
        'accuracy': accuracy,
        'auc_macro': auc_macro,
        'auc_per_class': auc_scores,
        'confusion_matrix': cm
    }

# ============================================================================
# FUNCIÓN PRINCIPAL
# ============================================================================

def main():
    """
    Pipeline completo de entrenamiento y evaluación.
    """
    
    print("=" * 70)
    print("CLASIFICADOR DE CÁNCER PULMONAR - CNN + LSTM")
    print("=" * 70)
    
    # Verificar si necesitamos crear particiones
    if not os.path.exists(DATASET_DIR) and os.path.exists(DATASET_ALL):
        print("\nNo se encontró el directorio 'dataset'. Creando particiones...")
        create_dataset_splits(DATASET_ALL, DATASET_DIR)
    elif not os.path.exists(DATASET_DIR):
        raise ValueError(
            f"No se encontró {DATASET_DIR} ni {DATASET_ALL}. "
            "Asegúrate de tener tus imágenes organizadas."
        )
    
    # Crear generadores de datos
    print("\n" + "=" * 70)
    print("CARGANDO DATOS")
    print("=" * 70)
    train_gen, val_gen, test_gen = create_data_generators()
    
    print(f"\nImágenes de entrenamiento: {train_gen.samples}")
    print(f"Imágenes de validación: {val_gen.samples}")
    print(f"Imágenes de test: {test_gen.samples}")
    
    # Calcular class weights para manejar desbalanceo
    class_weights = calculate_class_weights(train_gen)
    
    # Construir modelo
    print("\n" + "=" * 70)
    print("CONSTRUYENDO MODELO CNN + LSTM")
    print("=" * 70)
    model = build_cnn_lstm_model()
    model.summary()
    
    # Entrenar modelo
    print("\n" + "=" * 70)
    print("ENTRENAMIENTO")
    print("=" * 70)
    history = train_model(model, train_gen, val_gen, class_weights)
    
    # Cargar mejor modelo guardado
    print("\n" + "=" * 70)
    print("CARGANDO MEJOR MODELO")
    print("=" * 70)
    print(f"Cargando modelo desde: {MODEL_SAVE_PATH}")
    best_model = keras.models.load_model(MODEL_SAVE_PATH)
    
    # Evaluar en test set
    print("\n" + "=" * 70)
    print("EVALUACIÓN FINAL")
    print("=" * 70)
    metrics = evaluate_model(best_model, test_gen)
    
    # Resumen final
    print("\n" + "=" * 70)
    print("RESUMEN FINAL")
    print("=" * 70)
    print(f"Modelo guardado en: {MODEL_SAVE_PATH}")
    print(f"Resultados guardados en: {RESULTS_DIR}/")
    print(f"\nAccuracy en Test: {metrics['accuracy']:.4f}")
    print(f"AUC Macro: {metrics['auc_macro']:.4f}")
    print("\nAUC por clase:")
    for class_name, auc_score in metrics['auc_per_class'].items():
        print(f"  {class_name}: {auc_score:.4f}")
    
    print("\n" + "=" * 70)
    print("ENTRENAMIENTO Y EVALUACIÓN COMPLETADOS")
    print("=" * 70)

# ============================================================================
# PUNTO DE ENTRADA
# ============================================================================

if __name__ == "__main__":
    main()