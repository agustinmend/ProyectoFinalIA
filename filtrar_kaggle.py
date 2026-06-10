"""
filtrar_kaggle.py — Filtrar imágenes válidas del dataset de Kaggle
==================================================================
Procesa todas las imágenes de una carpeta, detecta cuáles tienen
un cuerpo detectable por MediaPipe, y copia N imágenes aleatorias
válidas a la carpeta de destino.

USO:
  1. Cambiá CARPETA_ORIGEN a la ruta donde están tus 10.000 imágenes
  2. Cambiá CARPETA_DESTINO a donde querés guardar las seleccionadas
  3. Ajustá CANTIDAD_DESEADA (default: 800)
  4. Correlo: python filtrar_kaggle.py
==================================================================
"""

import cv2
import mediapipe as mp
import os
import shutil
import random
from tqdm import tqdm

# ---------------------------------------------------------------------------
# CONFIGURACIÓN — EDITÁ ESTAS RUTAS
# ---------------------------------------------------------------------------
CARPETA_ORIGEN   = "D:/Agustin/Universidad/5to semestre/Inteligencia artificial/Proyecto Final/Nueva carpeta/dataset/UCF-Crime with Fence Climbing/Train/Fence_Climbing"   # Carpeta con las 10.000 imágenes
CARPETA_DESTINO  = "dataset_final/Escalada"    # Donde se copiarán las válidas
CANTIDAD_DESEADA = 800                          # Cuántas imágenes querés agregar
SEMILLA          = 42                           # Para reproducibilidad

EXTENSIONES_VALIDAS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ---------------------------------------------------------------------------
# INICIALIZACIÓN
# ---------------------------------------------------------------------------
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(
    static_image_mode=True,
    model_complexity=1,        # Modelo medio: buen balance velocidad/precisión
    min_detection_confidence=0.5
)

os.makedirs(CARPETA_DESTINO, exist_ok=True)

# ---------------------------------------------------------------------------
# PASO 1: ESCANEAR TODAS LAS IMÁGENES Y ENCONTRAR LAS VÁLIDAS
# ---------------------------------------------------------------------------
print("=" * 60)
print("  Escaneando imágenes del dataset de Kaggle...")
print("=" * 60)

imagenes = [
    f for f in os.listdir(CARPETA_ORIGEN)
    if os.path.splitext(f)[1].lower() in EXTENSIONES_VALIDAS
]
print(f"  Total de imágenes encontradas: {len(imagenes)}")

validas = []

for nombre in tqdm(imagenes, desc="Filtrando con MediaPipe"):
    ruta = os.path.join(CARPETA_ORIGEN, nombre)
    img  = cv2.imread(ruta)
    if img is None:
        continue

    img_rgb    = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    resultado  = pose.process(img_rgb)

    if resultado.pose_landmarks:
        validas.append(nombre)

pose.close()

print(f"\n  Imágenes con cuerpo detectable: {len(validas)} / {len(imagenes)}")
print(f"  Tasa de éxito: {len(validas)/len(imagenes)*100:.1f}%")

# ---------------------------------------------------------------------------
# PASO 2: SELECCIÓN ALEATORIA
# ---------------------------------------------------------------------------
if len(validas) < CANTIDAD_DESEADA:
    print(f"\n  [ADVERTENCIA] Solo hay {len(validas)} imágenes válidas.")
    print(f"  Se copiarán todas ({len(validas)}) en vez de {CANTIDAD_DESEADA}.")
    seleccionadas = validas
else:
    random.seed(SEMILLA)
    seleccionadas = random.sample(validas, CANTIDAD_DESEADA)
    print(f"\n  Seleccionadas aleatoriamente: {len(seleccionadas)}")

# ---------------------------------------------------------------------------
# PASO 3: COPIAR A DESTINO
# ---------------------------------------------------------------------------
print(f"\n  Copiando a '{CARPETA_DESTINO}'...")

# Prefijo para evitar conflictos de nombre con imágenes ya existentes
for i, nombre in enumerate(tqdm(seleccionadas, desc="Copiando")):
    origen  = os.path.join(CARPETA_ORIGEN, nombre)
    ext     = os.path.splitext(nombre)[1]
    destino = os.path.join(CARPETA_DESTINO, f"kaggle_{i:04d}{ext}")
    shutil.copy2(origen, destino)

print("\n" + "=" * 60)
print(f"  ✓ {len(seleccionadas)} imágenes copiadas a '{CARPETA_DESTINO}'")
print(f"  Ahora volvé a correr: python 1_extraer_vectores.py")
print("=" * 60)