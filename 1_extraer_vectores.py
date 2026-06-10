"""
1_extraer_vectores.py  —  FASE 1: Extracción de vectores de postura
===========================================================================
Lee cada imagen del dataset, detecta el esqueleto con MediaPipe y guarda
un vector de 132 valores por imagen en un CSV estructurado.

Estructura esperada del dataset:
    dataset_final/
        Normal/     ← imágenes de postura normal
        Escalada/   ← imágenes de postura de escalada de violencia
        Amenaza/    ← imágenes de postura de amenaza directa

Salida: dataset_vectores.csv  (N filas × 133 columnas: 132 features + "clase")
===========================================================================
"""

import cv2
import mediapipe as mp
import os
import pandas as pd
import numpy as np
from tqdm import tqdm   # pip install tqdm  (barra de progreso)

# ---------------------------------------------------------------------------
# CONFIGURACIÓN
# ---------------------------------------------------------------------------
DATASET_DIR  = "dataset_final"
CLASES       = ["Normal", "Escalada", "Amenaza"]
SALIDA_CSV   = "dataset_vectores.csv"

# Extensiones de imagen aceptadas (evita errores con archivos ocultos de SO)
EXTENSIONES_VALIDAS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ---------------------------------------------------------------------------
# INICIALIZACIÓN DE MEDIAPIPE
# ---------------------------------------------------------------------------
mp_pose = mp.solutions.pose
# static_image_mode=True → cada imagen se trata de forma independiente
# model_complexity=2     → modelo más preciso (0=ligero, 1=medio, 2=preciso)
pose = mp_pose.Pose(
    static_image_mode=True,
    model_complexity=2,           # MEJORA: mayor precisión para dataset estático
    min_detection_confidence=0.5
)

# ---------------------------------------------------------------------------
# EXTRACCIÓN DE VECTORES
# ---------------------------------------------------------------------------
print("=" * 60)
print("  FASE 1: Extracción de vectores espaciales (MediaPipe)")
print("=" * 60)

datos_extraidos = []
resumen = {}   # Para mostrar cuántas imágenes se procesaron por clase

for clase in CLASES:
    ruta_clase = os.path.join(DATASET_DIR, clase)

    if not os.path.exists(ruta_clase):
        print(f"[ADVERTENCIA] Directorio no encontrado: {ruta_clase}. Se omite.")
        continue

    imagenes = [
        f for f in os.listdir(ruta_clase)
        if os.path.splitext(f)[1].lower() in EXTENSIONES_VALIDAS
    ]

    exitosas, fallidas = 0, 0

    for imagen_nombre in tqdm(imagenes, desc=f"Procesando '{clase}'"):
        ruta_img = os.path.join(ruta_clase, imagen_nombre)
        image = cv2.imread(ruta_img)

        if image is None:
            fallidas += 1
            continue

        # MediaPipe requiere RGB; cv2 lee en BGR → conversión obligatoria
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resultados = pose.process(image_rgb)

        # FILTRO ESTRICTO: si no hay cuerpo detectable, la imagen se descarta.
        # Esto protege la calidad del dataset: no tiene sentido entrenar con
        # vectores de ceros que no representan ninguna postura real.
        if resultados.pose_landmarks:
            vector_postura = []
            for lm in resultados.pose_landmarks.landmark:
                # Cada landmark aporta 4 valores: x, y, z, visibility
                # Total: 33 landmarks × 4 = 132 dimensiones de entrada
                vector_postura.extend([lm.x, lm.y, lm.z, lm.visibility])

            vector_postura.append(clase)   # Etiqueta al final
            datos_extraidos.append(vector_postura)
            exitosas += 1
        else:
            fallidas += 1

    resumen[clase] = {"exitosas": exitosas, "fallidas": fallidas}

# Liberar recursos de MediaPipe
pose.close()

# ---------------------------------------------------------------------------
# GUARDAR CSV
# ---------------------------------------------------------------------------
if not datos_extraidos:
    print("\n[ERROR CRÍTICO] No se extrajo ningún vector. Revisa el dataset.")
    exit(1)

columnas = [f"val_{i}" for i in range(132)] + ["clase"]
df = pd.DataFrame(datos_extraidos, columns=columnas)
df.to_csv(SALIDA_CSV, index=False)

# ---------------------------------------------------------------------------
# REPORTE FINAL
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("  REPORTE DE EXTRACCIÓN")
print("=" * 60)
for clase, stats in resumen.items():
    total = stats["exitosas"] + stats["fallidas"]
    pct   = (stats["exitosas"] / total * 100) if total > 0 else 0
    print(f"  {clase:10s} → {stats['exitosas']:4d} vectores extraídos "
          f"({stats['fallidas']} descartadas, {pct:.1f}% tasa de éxito)")

print(f"\n  Dataset total: {len(df)} filas  |  Guardado en: '{SALIDA_CSV}'")

# VERIFICACIÓN DE BALANCE DE CLASES
# Un dataset desbalanceado puede sesgar el modelo hacia la clase mayoritaria.
print("\n  Distribución de clases:")
print(df["clase"].value_counts().to_string())
print("=" * 60)