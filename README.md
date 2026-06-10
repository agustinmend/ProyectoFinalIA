# Sistema de Detección de Posturas Anómalas

## ⚙️ Requisitos Previos

- Python 3.10 o superior.
- Git instalado.

---

## 📥 Descarga e Instalación

### 1. Clonar el repositorio

```bash
git clone https://github.com/tu-usuario/tu-repositorio.git
cd tu-repositorio
```

### 2. Crear y activar el entorno virtual

```bash
python -m venv venv
```

**Windows (PowerShell/CMD):**

```bash
.\venv\Scripts\activate
```

**Linux/Mac:**

```bash
source venv/bin/activate
```

### 3. Instalar dependencias

```bash
pip install -r requirements.txt
```

---

# 🚀 Ejecución del Sistema

El flujo de trabajo requiere ejecutar los scripts en orden estricto.  
Asegúrate de tener el entorno virtual activado antes de iniciar.

---

## Paso 1: Extracción de Vectores

Procesa las imágenes locales y genera la base de datos estructural:

```
dataset_vectores.csv
```

Ejecutar:

```bash
python 1_extraer_vectores.py
```

---

## Paso 2: Entrenamiento del MLP

Entrena la red neuronal y genera los archivos del modelo y escaladores estadísticos:

- Modelo entrenado: `.keras`
- Escaladores: `.pkl`

Ejecutar:

```bash
python 2_entrenar_mlp.py
```

---

## Paso 3: Inferencia en Producción

Inicia la captura de video en vivo mediante la cámara web para:

- Clasificar posturas en tiempo real.
- Detectar posturas anómalas.
- Emitir alertas.

Ejecutar:

```bash
python 3_detector_produccion.py
```
