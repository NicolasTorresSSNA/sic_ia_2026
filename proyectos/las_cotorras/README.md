<p align="center"><img src="LogoTeam_bird-ai-1024.png" alt="Logo Las Cotorras" width="180"></p>

# BirdSonar

**Identificación de aves de Chile por su canto.** Proyecto final (capstone) del módulo de Inteligencia Artificial del Samsung Innovation Campus 2026, equipo **Las Cotorras**: Nicolás Torres (líder), <Integrante> y Noemi Calabuig.

BirdSonar recibe una grabación y responde qué ave está cantando. La idea es que cualquier persona pueda usarla en terreno (por ejemplo, para saber qué buscar con la cámara) y que sirva de apoyo al monitoreo de biodiversidad, incluida la detección de especies introducidas como la cotorra argentina (*Myiopsitta monachus*). El trabajo sigue la metodología CRISP-DM y se apoya en *transfer learning*: en vez de entrenar una red desde cero, usamos los *embeddings* de BirdNET 2.4 y entrenamos encima una cabeza propia.

## Datos

Las grabaciones vienen de [Xeno-canto](https://xeno-canto.org) (API v3). El inventario cubre 308 especies presentes en Chile; se bajaron 12.999 audios de calidad A/B (31 GB, 14,7 h), con un tope de 200 por especie. La división 70/15/15 en entrenamiento, validación y prueba se hace **por grabador** (nombre normalizado) y se mide en minutos, para que una misma persona o un mismo lugar no aparezcan en dos conjuntos. Las grabaciones chilenas subidas desde el 1 de abril de 2025 van siempre a prueba. El detalle está en [`docs/division_conjuntos_comparacion.md`](docs/division_conjuntos_comparacion.md).

Los audios y los embeddings no están en este repositorio (pesan decenas de GB); cada carpeta omitida tiene un README que explica qué contiene y cómo regenerarla.

## Modelos

| Modelo | Qué es |
|---|---|
| **M0** | Modelos generalistas sin entrenar: BirdNET+ V3.0 con su filtro geográfico de Chile (y Perch 2.0 como referencia) |
| **M1** | BirdNET 2.4 sin entrenar, con su capa de salida recortada a las especies de Chile (751 clases) o a las 233 de la app |
| **M2** | Cabeza softmax propia sobre los embeddings de 2.4, inicializada con la capa de salida de 2.4. Dos variantes: entrenada solo con datos chilenos (133 clases) o con datos chilenos y del resto del mundo (261 clases) |
| **M3** | M2-Chile entrenado además con audios sintéticos (notebooks 08 y 09), a razón de 1 real por 3 sintéticos (133 clases). La variante **M3+** suma 11 especies con pocas grabaciones, con 9 sintéticos por cada real (144 clases) |

Resultados al 29 nov 2026, por grabación (top-1 · F1 macro). "No vista" son las 145 grabaciones chilenas de prueba de 27 especies; "completa", las 555 grabaciones de prueba de 70 especies.

| Modelo | Prueba no vista | Prueba completa |
|---|---|---|
| M1, 233 clases de la app (**modelo a batir**) | 83,4 % · 0,850 | 80,5 % · 0,801 |
| M2-Mundo | 81,4 % · 0,861 | 81,3 % · 0,814 |
| M3+ | 81,4 % · 0,832 | 81,3 % · 0,811 |
| M1, 751 clases | 80,7 % · 0,839 | 78,2 % · 0,800 |
| M0 (V3.0 + filtro Chile) | 74,5 % · 0,734 | 76,6 % · 0,790 |
| M2-Chile | 72,4 % · 0,720 | 76,4 % · 0,688 |
| M3 | 69,0 % · 0,700 | 75,3 % · 0,688 |

La tabla completa está en [`modelos/resultados.csv`](modelos/resultados.csv).

## Estructura

```
las_cotorras/
├── SIC_IA_Capstone_Plan_de_Accion.docx   Plan de Acción (plantilla del curso)
├── LogoTeam_bird-ai-1024.png             Logo del equipo
├── notebooks/                            Todo el código, en orden de ejecución
├── data/
│   ├── metadata/                         Inventario, manifiesto (división), lista Chile, equivalencias, exclusiones
│   ├── referencias/                      Filtro geográfico de Chile (las etiquetas de los modelos base no se publican)
│   ├── embeddings/                       (no publicada) Embeddings de BirdNET 2.4 por especie
│   └── idea-inicial-descartada/          (no publicada) Exploración de octubre
├── docs/                                 Plan de modelos, equivalencias, división, sintéticos
└── modelos/                              Cabezas entrenadas, listas de clases, métricas
```

## Notebooks

| Notebook | Qué hace |
|---|---|
| `01_inventario_xc` | Consulta Xeno-canto, arma el inventario de especies y el manifiesto con la división por grabador |
| `01b_lista_chile_equivalencias` | Lista de aves de Chile y equivalencias de nombres entre Xeno-canto, BirdNET 2.4, BirdNET+ V3.0 y Perch |
| `02_descarga_audios` | Baja los audios del manifiesto (1 solicitud por segundo, reanudable) |
| `03_embeddings_birdnet24` | Calcula un embedding de 1.024 dimensiones por ventana de 3 s con BirdNET 2.4; `cargar_conjunto()` arma los conjuntos |
| `04_arnes_evaluacion` | Arnés común de evaluación por grabación (se carga con `%run`) |
| `05_M0_perch2_v3` | M0: BirdNET+ V3.0 y Perch 2.0 en ONNX |
| `05b_verificacion_perch_tf` | Compara el Perch ONNX con el oficial de TensorFlow |
| `06_M1_birdnet24_chile` | M1: BirdNET 2.4 con filtro Chile |
| `07_M2_cabeza_propia` | M2: entrena la cabeza propia (Chile y Mundo) |
| `08_datos_sinteticos` | Genera los audios sintéticos para M3 y calcula sus embeddings |
| `09_M3_sinteticos` | M3 y M3+: entrena la cabeza con datos chilenos y sintéticos, y prueba distintas proporciones |

## Cómo reproducir

El repositorio trae todo lo que los notebooks leen y no pueden regenerar (manifiesto, lista Chile, equivalencias, exclusiones y filtro geográfico), así que al clonarlo se pueden correr en cadena. Lo pesado (audios, embeddings y modelos base) lo bajan o lo calculan los mismos notebooks.

**1. Ajustar las rutas a tu equipo.** Los notebooks no tienen rutas fijas en el código: usan dos variables de entorno.

| Variable | Para qué | Si no se define |
|---|---|---|
| `BIRDSONAR_DATA` | Carpeta para lo pesado: `audio/` (~31 GB), `embeddings/` (caché por grabación), `modelos/base/` y `predicciones/` | `D:/Proyectos/BirdSonar`, la ruta del equipo, que **casi seguro hay que cambiar** |
| `BIRDSONAR_PROYECTO` | Raíz de esta carpeta (la que contiene `notebooks/` y `data/`) | Se encuentra sola subiendo desde la carpeta donde se abre el notebook |

Se pueden definir en el sistema o al comienzo de cada notebook, antes de la celda de rutas, por ejemplo `os.environ["BIRDSONAR_DATA"] = "C:/datos/birdsonar"`. La columna `archivo` del manifiesto es relativa a `BIRDSONAR_DATA`, así que los audios quedan bien ubicados en cualquier carpeta.

**2. Instalar el entorno.** Python 3.14 con `numpy`, `pandas`, `scipy`, `soundfile`, `scikit-learn`, `onnxruntime`, `birdnet` 1.6 y `ai-edge-litert`. El notebook 05b, que solo verifica Perch, usa un kernel aparte con Python 3.12 y TensorFlow 2.21; se puede saltar.

**3. Conseguir una API key de Xeno-canto** en <https://xeno-canto.org/account> y dejarla en la variable de entorno `XENO_CANTO_API_KEY` (o en un `.env`, que está ignorado por git). **Nunca escribirla en un notebook.** La necesita el notebook 02 para bajar los audios.

**4. Correr los notebooks en orden:**

- `01` es opcional: el inventario y el manifiesto ya vienen en `data/metadata/`. Si se corre, vuelve a consultar Xeno-canto, pero mantiene las grabaciones elegidas (`CONGELAR_SELECCION = True`).
- `01b` baja las etiquetas de los modelos base a `data/referencias/`, que necesitan los notebooks 04 a 09. Hay que correrlo al menos una vez.
- `02` baja los audios (14,7 h a 1 solicitud por segundo; es reanudable) y `03` calcula los embeddings (también reanudable). Son los pasos largos.
- `05`, `06`, `07` y `09` entrenan y evalúan; cada uno carga el arnés `04` con `%run`, así que `04` no se corre aparte. `08` genera los sintéticos que usa `09` y necesita las clases de M2-Chile (`modelos/M2_chile/clases.txt`, ya incluidas).

Si solo se quieren usar las cabezas ya entrenadas, basta con BirdNET 2.4 para calcular los embeddings (ver [`modelos/README.md`](modelos/README.md)).

## Créditos y licencias

- Grabaciones: [Xeno-canto](https://xeno-canto.org); cada audio conserva la licencia y el crédito de su autor (columnas del manifiesto).
- BirdNET 2.4: Kahl, S., Wood, C. M., Eibl, M., & Klinck, H. (2021). BirdNET: A deep learning solution for avian diversity monitoring. *Ecological Informatics*, 61, 101236. Licencia CC BY-NC-SA 4.0: las cabezas de M1, M2 y M3 derivan de él, así que este proyecto **no tiene uso comercial**.
- BirdNET+ V3.0 (Apache 2.0) y Perch 2.0 de Google (Apache 2.0).
