# Tarea 2: Aprendizaje Distribuido para Computer Vision con JAX y Flax NNX

Este proyecto implementa un modelo de clasificación de imágenes usando **JAX**, **Flax NNX** y **Optax**. El objetivo principal es entrenar una red neuronal convolucional para clasificar imágenes del dataset **Wonders of the World Image Classification**.

## Requisitos

Para ejecutar el proyecto se recomienda usar **Google Colab** con **GPU activada**.

Librerías principales utilizadas:

- Python
- JAX
- Flax NNX
- Optax
- NumPy
- Matplotlib
- KaggleHub

## Cómo ejecutar el notebook en Google Colab

### 1. Descargar el notebook

Descargue el archivo del notebook:

```text
Tarea_2_JAX_Flax_NNX.ipynb
```

Este archivo contiene el código necesario para cargar el dataset, preprocesar las imágenes, entrenar el modelo CNN y ejecutar los experimentos.

### 2. Subir el notebook a Google Colab

Ingrese a Google Colab:

```text
https://colab.research.google.com/
```

Luego seleccione:

```text
Archivo > Subir notebook
```

Después cargue el archivo:

```text
Tarea_2_JAX_Flax_NNX.ipynb
```

### 3. Activar GPU en Colab

Antes de ejecutar el notebook, active el uso de GPU:

```text
Entorno de ejecución > Cambiar tipo de entorno de ejecución
```

En la opción **Acelerador de hardware**, seleccione:

```text
GPU
```

Luego presione **Guardar**.

Para verificar que la GPU fue activada correctamente, ejecute la celda del notebook que muestra los dispositivos detectados por JAX. Debería aparecer una salida similar a:

```text
CudaDevice(id=0)
Backend: gpu
```

## Dataset

El dataset se descarga automáticamente desde Kaggle usando `kagglehub`.

Dataset utilizado:

```text
Wonders of the World Image Classification
```

El dataset contiene imágenes de 12 maravillas del mundo, con 120 imágenes por clase, para un total de 1,440 imágenes balanceadas.

Algunas clases incluidas son:

- Eiffel Tower
- Machu Picchu
- Taj Mahal
- Great Wall of China
- Statue of Liberty
- Pyramids of Giza

## Modelo implementado

Se implementó una red neuronal convolucional usando **Flax NNX**. La arquitectura incluye:

- Capas convolucionales
- Batch Normalization
- ReLU
- MaxPooling
- Capas densas
- Clasificación final en 12 clases

Además, se utilizaron funciones compiladas con `@nnx.jit` para mejorar el rendimiento durante el entrenamiento y la evaluación.

## Preprocesamiento

Las imágenes se procesan de la siguiente forma:

- Redimensionamiento a `96x96` píxeles
- Normalización al rango `[0, 1]`
- División del dataset en:
  - 70% entrenamiento
  - 15% validación
  - 15% prueba

## Experimentos realizados

Se evaluaron diferentes configuraciones para observar su impacto en el rendimiento:

- Tamaño de lote: `32`, `64`, `128`
- Tasa de aprendizaje: `1e-2`, `1e-3`, `1e-4`
- Tamaño de red: variando filtros y neuronas densas
- Precisión numérica: `float32`, `float16`, `bfloat16`

## Mejor configuración encontrada

La mejor configuración obtenida fue:

```python
batch_size = 64
learning_rate = 1e-4
filters = 64
dense_units = 256
epochs = 4
dtype = "float32"
```

Con esta configuración se obtuvo una exactitud de prueba aproximada de:

```text
test_acc = 0.3307
```

## Conclusiones

El proyecto demuestra cómo utilizar **JAX** y **Flax NNX** para crear y entrenar un modelo CNN de clasificación de imágenes. Se observó que `jax.jit` mejora el tiempo de entrenamiento después de la primera ejecución, y que la tasa de aprendizaje fue el hiperparámetro con mayor impacto en la exactitud final.

## Posibles mejoras

- Aplicar data augmentation
- Entrenar por más épocas
- Usar transfer learning
- Implementar early stopping
- Probar búsqueda automática de hiperparámetros
