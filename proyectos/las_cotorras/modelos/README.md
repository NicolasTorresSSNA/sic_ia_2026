# BirdSonar — modelos

Aquí está lo **propio y liviano** de cada experimento: las cabezas entrenadas, las listas de clases, la configuración y las métricas. Los **modelos base** no son nuestros y pesan cientos de MB, así que no se suben; abajo están los enlaces para bajarlos.

## Contenido

| Carpeta | Qué guarda |
|---|---|
| `M0_perch2_v3/` | M0 no entrena nada: aquí van la configuración y las métricas de BirdNET+ V3.0 y Perch 2.0, el filtro de Chile de V3.0 (`lista_chile_v3.txt` y `clases_v3_filtro_chile.npy`, los índices de las 839 clases que deja pasar) y la verificación del Perch ONNX contra el oficial de TensorFlow |
| `M1_birdnet24_chile/` | Capa de salida de BirdNET 2.4 recortada (`W`, `b`, `etiquetas`): `cabeza_lista_app.npz` con las 233 clases de la app (**modelo base**; `lista_app.txt`) y `cabeza_filtro_chile.npz` con las 751 del filtro Chile (`lista_chile.txt`). Además `config.json`, `metricas.json` y `predicciones_prueba.csv` (233 clases) |
| `M2_chile/`, `M2_mundo/` | Cabeza propia del notebook 07: `cabeza.npz` (`W`, `b`, `clases`), `clases.txt`, `config.json` (hiperparámetros y semilla), `metricas.json` y `barrido.csv` (búsqueda de hiperparámetros en validación). M2-Chile tiene 133 clases y M2-Mundo 261 |
| `M3/` | M2-Chile entrenado con datos chilenos más sintéticos (notebook 09): `cabeza.npz` (133 clases), `clases.txt`, `config.json`, `metricas.json`, `barrido.csv` y `ablacion_proporcion.csv` (proporciones real:sintético de 1:0 a 1:3). En `M3_mas/` está la variante M3+ (144 clases, 11 de ellas con muy pocas grabaciones reales) y `control_sinteticos_B.csv`, que compara entrenar esas 11 especies con y sin sintéticos |
| `M3_mundo/` | **M3-Mundo+, el modelo final** (notebook 09b, 297 clases): `cabeza.npz`, `clases.txt`, `config.json`, `metricas.json`, `barrido.csv`, `predicciones_prueba.csv`, `control_sin_sinteticos.csv` (el mismo modelo sin sintéticos) y `umbral.json` (regla de "no estoy seguro", notebook 11). En `informe/`, las métricas del informe: resumen contra M1, F1 por especie, matrices de confusión, confusiones principales y curva del umbral |
| `web/` | Dónde está el modelo que usa la página web |
| `resultados.csv` | Una fila por experimento, variante y conjunto de prueba. La escribe el arnés de evaluación (notebook 04) |

De las predicciones por grabación solo se publican las de M1 y M3-Mundo+, que leen los notebooks 10 y 12; las demás las regeneran los notebooks 05 a 09.

## Cómo usar una cabeza

Todas las cabezas reciben el embedding de 1.024 dimensiones que BirdNET 2.4 calcula para cada ventana de 3 s de audio a 48 kHz (el notebook 03 muestra cómo obtenerlo). La predicción de una grabación es el promedio de las probabilidades de sus ventanas.

```python
import numpy as np

z = np.load("modelos/M3_mundo/cabeza.npz")
W, b, clases = z["W"], z["b"], z["clases"]

def predecir(emb):                       # emb: (ventanas, 1024)
    logits = emb.astype(np.float32) @ W.T + b
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    p /= p.sum(axis=1, keepdims=True)    # softmax por ventana
    return p.mean(axis=0)                # promedio entre ventanas

p = predecir(emb)
top3 = np.argsort(p)[::-1][:3]
seguro = p[top3[0]] - p[top3[1]] >= 0.11  # umbral.json: si no, "no estoy seguro" (solo M3-Mundo+)
print(seguro, [(clases[i], round(float(p[i]), 3)) for i in top3])
```

M2, M3 y M3+ se usan igual, cambiando la carpeta; el umbral vale solo para M3-Mundo+. Para M1 la activación es una sigmoide por clase (`1 / (1 + exp(-logits))`) en vez de softmax, y los nombres están en `etiquetas` con el formato de BirdNET (`Género especie_Nombre en inglés`).

## Modelos base

| Modelo | Uso | Dónde se baja | Licencia |
|---|---|---|---|
| BirdNET 2.4 (TFLite FP32, 77 MB) | Base de M1, M2 y M3; extractor de embeddings (notebook 03) | Lo baja solo el paquete [`birdnet`](https://pypi.org/project/birdnet/) 1.6 la primera vez, en la carpeta que indique `BIRDNET_APP_DATA`. También está en [BirdNET-Analyzer v1.5.1](https://github.com/birdnet-team/BirdNET-Analyzer/tree/v1.5.1/birdnet_analyzer/checkpoints/V2.4) y, en ONNX, en [Hugging Face (tphakala/BirdNET-v2.4)](https://huggingface.co/tphakala/BirdNET-v2.4) | CC BY-NC-SA 4.0 |
| BirdNET+ V3.0.1 (ONNX FP32, 345 MB) | M0 | [Zenodo, registro 24362980](https://zenodo.org/records/24362980) (`BirdNET+_V3.0_Global_12K_FP32.onnx`); el notebook 05 lo baja y verifica su SHA-256 | Apache 2.0, con política de uso aceptable |
| Geomodelo BirdNET+ V3.0.4 | Filtro Chile de M0 | [birdnet-team/geomodel, *releases* v3.0.4](https://github.com/birdnet-team/geomodel/releases/tag/v3.0.4) | Apache 2.0 |
| Perch 2.0 (ONNX, 409 MB) | M0 (referencia) | [Hugging Face (justinchuby/Perch-onnx)](https://huggingface.co/justinchuby/Perch-onnx), conversión comunitaria del modelo oficial; el notebook 05 lo baja fijado al *commit* `da88bf8` | Apache 2.0 |
| Perch 2.0 oficial (TensorFlow, 392 MB) | Verificación del ONNX (notebook 05b) | [Kaggle (google/bird-vocalization-classifier, `perch_v2_cpu`)](https://www.kaggle.com/models/google/bird-vocalization-classifier) | Apache 2.0 |

Los notebooks esperan los modelos base en `BIRDSONAR_DATA/modelos/base/` (por defecto `D:/Proyectos/BirdSonar/modelos/base/`).

**Atribución:** las cabezas de M1, M2 y M3 derivan de BirdNET 2.4 (Kahl et al., 2021), así que heredan su licencia CC BY-NC-SA 4.0: se pueden usar y modificar con atribución, sin uso comercial y compartiendo bajo la misma licencia.
