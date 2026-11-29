# data/referencias

Esta carpeta guarda archivos de terceros o derivados de ellos que necesitan los notebooks 01b, 05 y 06: las listas de etiquetas de los modelos base y el filtro geográfico de Chile ya calculado. Aquí se publica solo el **filtro geográfico** (`geo_chile_v24.csv`, `geo_chile_v3.csv`, `grilla_chile.csv`, `lista_chile_birdnet24.csv` y el script `calcular_geo_chile.py`, unos 2,5 MB), porque los notebooks 01b, 05 y 06 lo leen directamente y ninguno lo regenera. Las etiquetas de los modelos base no se suben: no son nuestras (cada una tiene su propia licencia), pesan unos 22 MB y el notebook 01b las vuelve a bajar.

## Etiquetas de los modelos (las baja el notebook 01b)

| Archivo | Qué es | Fuente |
|---|---|---|
| `v24_labels.txt`, `v24_labels_es.txt`, `v24_ebird_codes.json` | Las 6.522 clases de BirdNET 2.4 (nombre científico e inglés, nombre en español y código eBird) | [BirdNET-Analyzer](https://github.com/birdnet-team/BirdNET-Analyzer) v1.5.1, `birdnet_analyzer/checkpoints/V2.4/` |
| `v3_acustico_labels.csv` | Clases del modelo acústico de BirdNET+ V3.0 | [Zenodo, registro 24362980](https://zenodo.org/records/24362980) |
| `v3_geo_labels.txt`, `v3_taxonomia.csv` | Clases y taxonomía del geomodelo de BirdNET+ V3.0.4 | [birdnet-team/geomodel](https://github.com/birdnet-team/geomodel) v3.0.4 |
| `perch_labels.csv`, `perch_ebird_classes.csv` | Clases de Perch 2.0 y su equivalencia con códigos eBird | [Hugging Face, cgeorgiaw/Perch](https://huggingface.co/cgeorgiaw/Perch) |

Para recuperarlas basta con correr la celda de descargas del notebook `01b_lista_chile_equivalencias.ipynb`, que las deja en esta carpeta.

## Filtro geográfico de Chile (precalculado)

| Archivo | Qué es |
|---|---|
| `geo_chile_v24.csv`, `geo_chile_v3.csv` (**publicados**) | Para cada especie, el puntaje máximo de presencia y la fracción de celdas de Chile donde supera el umbral 0,03, según el geomodelo de BirdNET 2.4 y el de BirdNET+ V3.0.4 (las 48 semanas del año). Es el "filtro Chile" de M0 y M1 |
| `grilla_chile.csv` (**publicado**) | Grilla de puntos cada 0,25° sobre Chile continental e islas oceánicas |
| `lista_chile_birdnet24.csv` (**publicado**) | Las 752 clases que el filtro de 2.4 espera en Chile, con nombre en español, código eBird y macrozona, sin cruzar con Xeno-canto |
| `calcular_geo_chile.py` (**publicado**) | Script que arma la grilla y calcula los puntajes de los dos geomodelos en cada punto y semana |

El notebook 01b no recalcula el filtro: lee `geo_chile_v24.csv` y `geo_chile_v3.csv` y solo revisa que existan, y los notebooks 05 y 06 leen además `lista_chile_birdnet24.csv`; por eso van publicados. Para recalcular el filtro desde cero:

1. Correr la celda de descargas del notebook 01b, que deja aquí `v24_labels.txt` y `v3_geo_labels.txt`.
2. Bajar a esta carpeta el geomodelo de 2.4 ([`BirdNET_GLOBAL_6K_V2.4_MData_Model_V2_FP16.tflite`](https://github.com/birdnet-team/BirdNET-Analyzer/tree/v1.5.1/birdnet_analyzer/checkpoints/V2.4), renombrado `meta_v24.tflite`) y el de V3.0.4 ([`BirdNET+_Geomodel_V3.0.4_Global_14K_FP32.onnx`](https://github.com/birdnet-team/geomodel/releases/tag/v3.0.4), renombrado `geo3.onnx`).
3. Instalar `geopandas<1.0`, `onnxruntime` y `ai-edge-litert`, y correr `python calcular_geo_chile.py` desde esta carpeta.

El script escribe `grilla_chile.csv`, `geo_v24_todas.csv` y `geo_v3_todas.csv`, con los mismos puntajes que usa el proyecto. Los `geo_chile_*.csv` son esas tablas con columnas renombradas (prefijo `v24_` o `v3_`) y el nombre en español y el código eBird de cada especie agregados desde las etiquetas; ese último paso no está en el script, así que para reproducir el notebook 01b conviene usar los archivos publicados.
