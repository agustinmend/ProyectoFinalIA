"""
2_entrenar_mlp.py  —  FASE 2: Entrenamiento del Perceptrón Multicapa (MLP)
===========================================================================
Lee el CSV de vectores, entrena un clasificador de red neuronal densa y
genera gráficos + métricas para evaluar el rendimiento.

CONCEPTOS CLAVE aplicados:
  - StandardScaler: normaliza los datos para que todas las features
    tengan media=0 y desviación estándar=1. Vital porque la red neuronal
    es sensible a la escala de los datos.
  - Dropout: "apaga" neuronas aleatoriamente durante el entrenamiento,
    forzando a la red a aprender patrones robustos y evitando sobreajuste.
  - L2 Regularization: penaliza pesos muy grandes en la función de pérdida,
    controlando la complejidad del modelo.
  - EarlyStopping: detiene el entrenamiento cuando la pérdida de validación
    deja de mejorar, evitando el sobreajuste por exceso de épocas.
  - class_weight: ajusta la importancia de cada clase para compensar
    desbalances en el dataset.
===========================================================================
"""

import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.regularizers import l2
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ---------------------------------------------------------------------------
# CONFIGURACIÓN
# ---------------------------------------------------------------------------
ENTRADA_CSV      = "dataset_vectores.csv"
MODELO_SALIDA    = "modelo_posturas_mlp.keras"
SCALER_SALIDA    = "scaler_posturas.pkl"
ENCODER_SALIDA   = "encoder_clases.pkl"    # MEJORA: guardar encoder para producción
GRAFICO_SALIDA   = "rendimiento_modelo.png"
SEMILLA          = 42   # Para reproducibilidad de resultados

# Hiperparámetros
LEARNING_RATE    = 0.001
BATCH_SIZE       = 32
EPOCAS_MAX       = 200   # EarlyStopping detiene antes si no mejora
PACIENCIA        = 20    # Épocas sin mejora antes de detener

# ---------------------------------------------------------------------------
# 1. CARGA Y PREPARACIÓN DE DATOS
# ---------------------------------------------------------------------------
print("=" * 60)
print("  FASE 2: Entrenamiento del MLP")
print("=" * 60)
print(f"\n[1/6] Cargando dataset: '{ENTRADA_CSV}'...")
df = pd.read_csv(ENTRADA_CSV)
print(f"      {len(df)} muestras cargadas, {df.shape[1]-1} features de entrada")

# Separar features (X) de etiquetas (y)
X = df.drop("clase", axis=1).values
y_texto = df["clase"].values

# ---------------------------------------------------------------------------
# 2. CODIFICACIÓN DE ETIQUETAS
# ---------------------------------------------------------------------------
# LabelEncoder convierte strings → enteros. El orden es ALFABÉTICO:
#   Amenaza=0, Escalada=1, Normal=2
# ¡Este mapeo DEBE coincidir con el array CLASES en el archivo de producción!
encoder = LabelEncoder()
y_numerico = encoder.fit_transform(y_texto)

print(f"\n[2/6] Mapeo de clases (orden alfabético → entero):")
for clase, num in zip(encoder.classes_, encoder.transform(encoder.classes_)):
    print(f"      '{clase}' → {num}")

# Guardar encoder para recuperar los nombres de clase en producción
joblib.dump(encoder, ENCODER_SALIDA)
print(f"      Encoder guardado como '{ENCODER_SALIDA}'")

# ---------------------------------------------------------------------------
# 3. DIVISIÓN ESTRATIFICADA (80% entrenamiento / 20% validación)
# ---------------------------------------------------------------------------
# stratify=y_numerico garantiza que ambas particiones mantengan
# la misma proporción de cada clase, evitando que una clase quede
# sub-representada en validación.
X_train, X_test, y_train, y_test = train_test_split(
    X, y_numerico,
    test_size=0.2,
    random_state=SEMILLA,
    stratify=y_numerico
)
print(f"\n[3/6] División: {len(X_train)} entrenamiento | {len(X_test)} validación")

# ---------------------------------------------------------------------------
# 4. NORMALIZACIÓN (StandardScaler)
# ---------------------------------------------------------------------------
# REGLA DE ORO: el scaler se entrena SOLO con X_train.
# Si lo entrenamos con X_test también, el modelo "vería" estadísticas del
# conjunto de prueba durante el entrenamiento → fuga de información (data leakage).
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)   # fit + transform en train
X_test_sc  = scaler.transform(X_test)        # solo transform en test

joblib.dump(scaler, SCALER_SALIDA)
print(f"      Normalizador guardado como '{SCALER_SALIDA}'")

# ---------------------------------------------------------------------------
# 5. PESOS DE CLASE
# ---------------------------------------------------------------------------
# Si una clase tiene menos muestras, su peso será mayor, forzando a la red
# a prestarle más atención durante el entrenamiento.
pesos = compute_class_weight('balanced', classes=np.unique(y_train), y=y_train)
class_weights = dict(enumerate(pesos))
print(f"\n      Pesos de clase aplicados: { {encoder.classes_[k]: f'{v:.3f}' for k,v in class_weights.items()} }")

# ---------------------------------------------------------------------------
# 6. ARQUITECTURA DEL MODELO
# ---------------------------------------------------------------------------
# Capa de entrada: 132 neuronas (una por feature)
# Capas ocultas:   Densas con BatchNorm + Dropout (regularización)
# Capa de salida:  3 neuronas con Softmax → probabilidades de cada clase
#
# BatchNormalization: normaliza las activaciones de cada mini-batch,
# acelerando el entrenamiento y añadiendo robustez adicional al Dropout.

tf.random.set_seed(SEMILLA)

model = Sequential([
    # Bloque 1: capa principal
    Dense(256, activation='relu', input_shape=(132,), kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    Dropout(0.4),

    # Bloque 2: refinamiento de patrones
    Dense(128, activation='relu', kernel_regularizer=l2(0.001)),
    BatchNormalization(),
    Dropout(0.3),

    # Bloque 3: compresión de representación
    Dense(64, activation='relu', kernel_regularizer=l2(0.001)),
    Dropout(0.2),

    # Salida multiclase
    Dense(3, activation='softmax')
], name="MLP_Postura_Seguridad")

model.summary()

# ---------------------------------------------------------------------------
# 7. COMPILACIÓN Y ENTRENAMIENTO
# ---------------------------------------------------------------------------
optimizador = Adam(learning_rate=LEARNING_RATE)
model.compile(
    optimizer=optimizador,
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Callbacks: acciones automáticas durante el entrenamiento
callbacks = [
    # Detiene si val_loss no mejora en PACIENCIA épocas y recupera los mejores pesos
    tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=PACIENCIA,
        restore_best_weights=True,
        verbose=1
    ),
    # Reduce el learning rate si el modelo se estanca (ReduceLROnPlateau)
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,       # Multiplica lr × 0.5
        patience=8,
        min_lr=1e-6,
        verbose=1
    )
]

print(f"\n[4/6] Iniciando entrenamiento (máximo {EPOCAS_MAX} épocas)...")
historial = model.fit(
    X_train_sc, y_train,
    validation_data=(X_test_sc, y_test),
    epochs=EPOCAS_MAX,
    batch_size=BATCH_SIZE,
    class_weight=class_weights,
    callbacks=callbacks,
    verbose=1
)

# ---------------------------------------------------------------------------
# 8. EVALUACIÓN FINAL
# ---------------------------------------------------------------------------
print(f"\n[5/6] Evaluando modelo en conjunto de validación...")
loss, acc = model.evaluate(X_test_sc, y_test, verbose=0)
print(f"      Pérdida final:   {loss:.4f}")
print(f"      Precisión final: {acc*100:.2f}%")

# Reporte detallado por clase (precisión, recall, F1-score)
# Precision: de lo que predijo como clase X, ¿qué % era realmente X?
# Recall:    de todo lo que era clase X, ¿qué % detectó?
# F1-score:  media armónica de precision y recall
y_pred = np.argmax(model.predict(X_test_sc, verbose=0), axis=1)
print("\n  Reporte de clasificación por clase:")
print(classification_report(y_test, y_pred, target_names=encoder.classes_))

# Guardar modelo
model.save(MODELO_SALIDA)
print(f"  Modelo guardado como '{MODELO_SALIDA}'")

# ---------------------------------------------------------------------------
# 9. GRÁFICOS DE RENDIMIENTO
# ---------------------------------------------------------------------------
print(f"\n[6/6] Generando gráficos...")
epocas_reales = len(historial.history['loss'])

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Rendimiento del MLP — Sistema de Seguridad por Postura", fontsize=14, fontweight='bold')

# Gráfico 1: Accuracy
ax1 = axes[0]
ax1.plot(historial.history['accuracy'],     label='Entrenamiento', linewidth=2)
ax1.plot(historial.history['val_accuracy'], label='Validación',    linewidth=2, linestyle='--')
ax1.set_title('Precisión (Accuracy)')
ax1.set_ylabel('Precisión')
ax1.set_xlabel('Época')
ax1.legend()
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.set_ylim([0, 1])

# Gráfico 2: Loss
ax2 = axes[1]
ax2.plot(historial.history['loss'],     label='Entrenamiento', linewidth=2)
ax2.plot(historial.history['val_loss'], label='Validación',    linewidth=2, linestyle='--')
ax2.set_title('Función de Pérdida (Loss)')
ax2.set_ylabel('Entropía Cruzada')
ax2.set_xlabel('Época')
ax2.legend()
ax2.grid(True, linestyle='--', alpha=0.6)

# Gráfico 3: Matriz de Confusión
# Muestra visualmente cuántas veces cada clase fue predicha correctamente
# vs confundida con otra. La diagonal ideal es 100%.
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=encoder.classes_,
    yticklabels=encoder.classes_,
    ax=axes[2]
)
axes[2].set_title('Matriz de Confusión')
axes[2].set_ylabel('Clase Real')
axes[2].set_xlabel('Clase Predicha')

plt.tight_layout()
plt.savefig(GRAFICO_SALIDA, dpi=200, bbox_inches='tight')
print(f"  Gráficos guardados como '{GRAFICO_SALIDA}'")
plt.show()

print("\n" + "=" * 60)
print(f"  Entrenamiento finalizado en {epocas_reales} épocas.")
print(f"  Precisión de validación: {acc*100:.2f}%")
print("=" * 60)