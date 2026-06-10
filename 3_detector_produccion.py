"""
3_detector_produccion.py  —  FASE 3: Inferencia en tiempo real
===========================================================================
Captura video de la cámara, detecta la postura con MediaPipe, clasifica
con el MLP entrenado y envía alertas a Discord si detecta una anomalía
durante varios frames consecutivos.

FLUJO DE PROCESAMIENTO por frame:
  1. Captura → 2. MediaPipe (esqueleto) → 3. Normalización (scaler)
  → 4. Clasificación (MLP) → 5. Filtro de ruido → 6. Alerta Discord

PARÁMETROS CLAVE DE AJUSTE:
  - UMBRAL_CONFIANZA:  qué tan segura debe estar la red (0.0–1.0)
  - FRAMES_REQUERIDOS: cuántos frames consecutivos se exige para confirmar
  - COOLDOWN_SECONDS:  tiempo mínimo entre alertas (evita spam)
===========================================================================
"""

import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import joblib
import requests
import threading
import time
from collections import deque

# ---------------------------------------------------------------------------
# 1. CONFIGURACIÓN DEL SISTEMA
# ---------------------------------------------------------------------------
MODELO_PATH  = "modelo_posturas_mlp.keras"
SCALER_PATH  = "scaler_posturas.pkl"
ENCODER_PATH = "encoder_clases.pkl"   # Guardado en la fase de entrenamiento
WEBHOOK_URL  = "https://discord.com/api/webhooks/1496278132943097916/8j1uvwc2IpXPJlthovJc5paiU9Qfwp9ljM-7ZEnbUahQeTa9C4oBkG_Hv9ZZRUuVADvu"

# Hiperparámetros de control de ruido
# Subir UMBRAL_CONFIANZA → menos falsas alarmas pero más difícil de disparar
# Subir FRAMES_REQUERIDOS → más robusto pero más lento en reaccionar
UMBRAL_CONFIANZA  = 0.85   # La red debe estar ≥85% segura
FRAMES_REQUERIDOS = 5      # Anomalía confirmada en 5 frames seguidos (~0.5s a 10fps)
COOLDOWN_SECONDS  = 10     # Mínimo 10 segundos entre alertas

# ---------------------------------------------------------------------------
# 2. CARGA DE MODELOS
# ---------------------------------------------------------------------------
print("Cargando modelos de IA...")
modelo  = tf.keras.models.load_model(MODELO_PATH)
scaler  = joblib.load(SCALER_PATH)
encoder = joblib.load(ENCODER_PATH)

# Las clases en el orden exacto del LabelEncoder (alfabético)
# Usar el encoder cargado evita errores de orden manual
CLASES = encoder.classes_
print(f"Clases del modelo: {list(CLASES)}")

# ---------------------------------------------------------------------------
# 3. INICIALIZACIÓN DE MEDIAPIPE
# ---------------------------------------------------------------------------
print("Inicializando MediaPipe Pose...")
mp_pose    = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# min_detection_confidence: umbral para detectar una persona nueva en el frame
# min_tracking_confidence:  umbral para seguir landmarks ya detectados
pose = mp_pose.Pose(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5,
    model_complexity=1      # 0=rápido, 1=equilibrado, 2=preciso
)

# ---------------------------------------------------------------------------
# 4. ESTADO GLOBAL
# ---------------------------------------------------------------------------
historial_predicciones = deque(maxlen=FRAMES_REQUERIDOS)
ultimo_envio           = 0.0
lock_discord           = threading.Lock()   # Evita múltiples envíos simultáneos

# ---------------------------------------------------------------------------
# 5. SERVICIO DE ALERTAS (Discord Webhook)
# ---------------------------------------------------------------------------
def enviar_alerta_discord(clase_detectada: str, confianza: float, frame: np.ndarray):
    """
    Envía una alerta a Discord con imagen adjunta.
    Se ejecuta en un hilo separado para no bloquear el procesamiento de video.
    """
    _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    archivos = {'file': ('evidencia.jpg', buffer.tobytes(), 'image/jpeg')}
    datos = {
        "content": (
            f"🚨 **SISTEMA DE SEGURIDAD — ALERTA** 🚨\n"
            f"Postura anómala detectada: **{clase_detectada}**\n"
            f"Confianza del modelo: **{confianza:.1f}%**\n"
            f"Hora: {time.strftime('%H:%M:%S')}"
        )
    }
    try:
        resp = requests.post(WEBHOOK_URL, data=datos, files=archivos, timeout=10)
        if resp.status_code in (200, 204):
            print(f"[ALERTA ENVIADA] {clase_detectada} ({confianza:.1f}%)")
        else:
            print(f"[ADVERTENCIA] Discord respondió con código {resp.status_code}")
    except requests.exceptions.RequestException as e:
        print(f"[ERROR DE RED] No se pudo contactar Discord: {e}")


def disparar_alerta(clase_detectada: str, confianza: float, frame: np.ndarray):
    """Lanza la alerta en un hilo si el cooldown lo permite."""
    global ultimo_envio

    with lock_discord:
        tiempo_actual = time.time()
        if (tiempo_actual - ultimo_envio) < COOLDOWN_SECONDS:
            return   # Aún en período de cooldown
        ultimo_envio = tiempo_actual

    threading.Thread(
        target=enviar_alerta_discord,
        args=(clase_detectada, confianza * 100, frame.copy()),
        daemon=True
    ).start()

# ---------------------------------------------------------------------------
# 6. BUCLE PRINCIPAL DE INFERENCIA
# ---------------------------------------------------------------------------
# CAP_DSHOW: backend DirectShow de Windows, evita congelamientos.
# En Linux/Mac puedes omitirlo (cv2.VideoCapture(0)).
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("[ERROR CRÍTICO] No se puede acceder a la cámara.")
    exit(1)

# Ajustes de captura opcionales (mejoran la fluidez)
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("\nSistema en línea. Presiona 'q' para salir.\n")

# Contadores para FPS
fps_contador    = 0
fps_tiempo_base = time.time()
fps_actual      = 0.0

while True:
    ret, frame = cap.read()
    if not ret:
        print("[ERROR] No se pudo leer frame de la cámara.")
        break

    # -----------------------------------------------------------------------
    # A. DETECCIÓN DE POSTURA (MediaPipe)
    # -----------------------------------------------------------------------
    frame_rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    resultados = pose.process(frame_rgb)

    # Estado por defecto cuando no hay persona visible
    clase_ui   = "Sin objetivo"
    confianza  = 0.0
    color_ui   = (150, 150, 150)   # Gris

    if resultados.pose_landmarks:
        # -------------------------------------------------------------------
        # B. EXTRACCIÓN DEL VECTOR GEOMÉTRICO (132 dimensiones)
        # -------------------------------------------------------------------
        # 33 landmarks × 4 valores (x, y, z, visibility) = 132 features
        vector = []
        for lm in resultados.pose_landmarks.landmark:
            vector.extend([lm.x, lm.y, lm.z, lm.visibility])

        # -------------------------------------------------------------------
        # C. NORMALIZACIÓN (misma transformación que en entrenamiento)
        # -------------------------------------------------------------------
        vector_np = np.array(vector, dtype=np.float32).reshape(1, -1)
        vector_sc = scaler.transform(vector_np)

        # -------------------------------------------------------------------
        # D. CLASIFICACIÓN MULTICLASE (MLP)
        # -------------------------------------------------------------------
        # predict devuelve probabilidades de cada clase (suman 1.0 por Softmax)
        prediccion  = modelo.predict(vector_sc, verbose=0)[0]
        indice_max  = int(np.argmax(prediccion))
        clase_ui    = CLASES[indice_max]
        confianza   = float(prediccion[indice_max])

        # -------------------------------------------------------------------
        # E. FILTRO DE RUIDO (historial de frames consecutivos)
        # -------------------------------------------------------------------
        # El modelo puede tener "glitches" en frames individuales.
        # Solo actuamos cuando la MISMA clase aparece en todos los frames
        # del historial, lo que confirma que la detección es estable.
        historial_predicciones.append(clase_ui)

        if clase_ui == 'Normal':
            color_ui = (0, 220, 0)   # Verde
            # Si lleva varios frames normal, limpiar para no contaminar
            if historial_predicciones.count('Normal') >= FRAMES_REQUERIDOS - 1:
                historial_predicciones.clear()

        elif clase_ui in ('Amenaza', 'Escalada'):
            color_ui = (0, 0, 255)   # Rojo

            # Condición de disparo: alta confianza Y consistencia temporal
            if (confianza >= UMBRAL_CONFIANZA and
                    historial_predicciones.count(clase_ui) == FRAMES_REQUERIDOS):

                print(f"[ANOMALÍA CONFIRMADA] {clase_ui} ({confianza*100:.1f}%)")
                disparar_alerta(clase_ui, confianza, frame)
                historial_predicciones.clear()   # Resetear para evitar spam

        # -------------------------------------------------------------------
        # F. DIBUJAR ESQUELETO
        # -------------------------------------------------------------------
        mp_drawing.draw_landmarks(
            frame,
            resultados.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(245, 117, 66), thickness=2, circle_radius=2),
            mp_drawing.DrawingSpec(color=(245, 66, 230),  thickness=2, circle_radius=2)
        )

    # -----------------------------------------------------------------------
    # G. INTERFAZ DE USUARIO (overlay en el frame)
    # -----------------------------------------------------------------------
    # Calcular FPS
    fps_contador += 1
    if time.time() - fps_tiempo_base >= 1.0:
        fps_actual      = fps_contador
        fps_contador    = 0
        fps_tiempo_base = time.time()

    # Panel semitransparente de fondo para el texto
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (400, 80), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

    # Texto principal: clase + confianza
    texto_clase = f"{clase_ui}: {confianza*100:.1f}%" if confianza > 0 else clase_ui
    cv2.putText(frame, texto_clase,
                (10, 35), cv2.FONT_HERSHEY_DUPLEX, 0.9, color_ui, 2)

    # Texto secundario: FPS y estado del historial
    n_frames_detectados = historial_predicciones.count(clase_ui) if clase_ui != "Sin objetivo" else 0
    texto_estado = f"FPS: {fps_actual}  |  Confirmacion: {n_frames_detectados}/{FRAMES_REQUERIDOS}"
    cv2.putText(frame, texto_estado,
                (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    cv2.imshow("Sistema de Seguridad IA — Deteccion de Posturas", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("Sistema detenido por el usuario.")
        break

# ---------------------------------------------------------------------------
# 7. LIMPIEZA DE RECURSOS
# ---------------------------------------------------------------------------
cap.release()
pose.close()
cv2.destroyAllWindows()
print("Recursos liberados. Hasta luego.")