# Sistema de Detección de Posturas Anómalas

## ⚙️ Requisitos Previos

- Python 3.10 o superior.
- Git instalado.

---

## 📥 Descarga e Instalación

### 1. Clonar el repositorio

```bash
git clone https://github.com/agustinmend/ProyectoFinalIA
cd ProyectoFinalIA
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

El flujo de trabajo original consta de tres fases, pero para facilitar su despliegue, la base de datos vectorial (dataset_vectores.csv) ya viene incluida en el repositorio. Puedes omitir la fase de extracción visual e iniciar directamente desde el entrenamiento del modelo.

---

## Paso 1: Extracción de Vectores

Este script (1_extraer_vectores.py) documenta cómo se aislaron las 33 coordenadas espaciales de las imágenes crudas usando MediaPipe. No es necesario ejecutarlo, ya que su salida (dataset_vectores.csv) ya está disponible en la raíz del proyecto.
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
