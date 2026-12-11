<p align="center"><img src="LogoTeam_bird-ai-1024.png" alt="Logo Las Cotorras" width="180"></p>

# BirdSonar

**Identificación de aves de Chile por su canto.** Proyecto final (capstone) del módulo de Inteligencia Artificial del Samsung Innovation Campus 2026, equipo **Las Cotorras**: Nicolás Torres (líder), Pablo Rojas y Noemi Calabuig.

BirdSonar recibe una grabación y responde qué ave está cantando. La idea es que cualquier persona pueda usarla en terreno (por ejemplo, para saber qué buscar con la cámara) y que sirva de apoyo al monitoreo de biodiversidad, incluida la detección de especies introducidas como la cotorra argentina (*Myiopsitta monachus*). El trabajo sigue la metodología CRISP-DM y se apoya en *transfer learning*: en vez de entrenar una red desde cero, usamos los *embeddings* de BirdNET 2.4 y entrenamos encima una cabeza propia.

**Prototipo:** <https://nicolastorresssna.github.io/BirdSonar-page/> (código en [BirdSonar-page](https://github.com/NicolasTorresSSNA/BirdSonar-page)). Reconoce 297 especies, corre completo en el navegador y el audio no se envía a ningún servidor.

<p align="center"><img src="entrega_final/figuras/interfaz_web.png" alt="La app: respuesta segura y respuesta no estoy seguro" width="520"></p>

## El problema

Chile tiene más de 300 especies de aves con grabaciones en Xeno-canto, pero pocas personas pueden reconocerlas por el canto: las guías de campo sirven si se ve el ave, y un canto no se puede buscar con palabras. Además, las aves más comunes del país son de las menos grabadas (6 grabaciones chilenas del gorrión contra 3.534 en el mundo), así que no se sabe bien cuánto aciertan aquí los modelos existentes. BirdSonar ataca las dos cosas: una aplicación para el público general y una evaluación con grabaciones chilenas que el modelo nunca escuchó.

## Entregables

| Entregable | Dónde está |
|---|---|
| Informe final | [PDF](entrega_final/SIC_IA_Capstone_Informe_Final.pdf) · [Word](entrega_final/SIC_IA_Capstone_Informe_Final.docx) |
| Presentación final (3 dic) | [PDF](entrega_final/BirdSonar_Presentacion_Final.pdf) |
| Prototipo | [Página web](https://nicolastorresssna.github.io/BirdSonar-page/) |
| Repositorio | Esta carpeta; el código está en [`notebooks/`](notebooks/) |
| Plan de acción | [Word](entrega_final/SIC_IA_Capstone_Plan_de_Accion.docx) |
| WBS | [Excel](entrega_final/SIC_IA_Capstone_WBS.xlsx) |

## Datos

Las grabaciones vienen de [Xeno-canto](https://xeno-canto.org) (API v3). El inventario cubre 308 especies presentes en Chile; se bajaron 12.999 audios de calidad A/B (31 GB, 14,7 h), con un tope de 200 por especie; dos se excluyeron por estar defectuosos. La división 70/15/15 en entrenamiento, validación y prueba se hace **por grabador** (nombre normalizado) y se mide en minutos, para que, dentro de cada especie, ningún grabador quede en dos conjuntos a la vez. Las grabaciones chilenas subidas desde el 1 de abril de 2025 van siempre a prueba. El detalle está en [`docs/division_conjuntos_comparacion.md`](docs/division_conjuntos_comparacion.md).

Los audios (31 GB) no están en este repositorio; cada carpeta omitida tiene un README que explica qué contiene y cómo regenerarla. Los embeddings (680 MB) se publican aparte, en la [*release* `birdsonar-embeddings-v1`](https://github.com/NicolasTorresSSNA/sic_ia_2026/releases/tag/birdsonar-embeddings-v1), para que clonar el repositorio siga siendo rápido.

## Modelos

| Modelo | Qué es |
|---|---|
| **M0** | Modelos generalistas sin entrenar: BirdNET+ V3.0 con su filtro geográfico de Chile (y Perch 2.0 como referencia) |
| **M1** | BirdNET 2.4 sin entrenar, con su capa de salida recortada a las especies de Chile (751 clases) o a las 233 de la app |
| **M2** | Cabeza softmax propia sobre los embeddings de 2.4, inicializada con la capa de salida de 2.4. Dos variantes: entrenada solo con datos chilenos (133 clases) o con datos chilenos y del resto del mundo (261 clases) |
| **M3** | M2-Chile entrenado además con audios sintéticos (notebooks 08 y 09), a razón de 1 real por 3 sintéticos (133 clases). La variante **M3+** suma 11 especies con pocas grabaciones, con 9 sintéticos por cada real (144 clases) |
| **M3-Mundo+** | **Modelo final, el de la app.** M2-Mundo entrenado además con sintéticos (notebooks 08b y 09b); da clase a 36 especies con solo 1 o 2 grabaciones (297 clases) |

Resultados por grabación (top-1 · F1 macro). "No vista" son las 145 grabaciones chilenas de prueba de 27 especies; "completa", las 555 grabaciones de prueba de 70 especies.

| Modelo | Prueba no vista | Prueba completa |
|---|---|---|
| **M3-Mundo+ (modelo final)** | 79,3 % · 0,846 | 81,1 % · 0,833 |
| M1, 233 clases de la app (**modelo base**) | 83,4 % · 0,850 | 80,5 % · 0,801 |
| M2-Mundo | 82,1 % · 0,868 | 80,0 % · 0,814 |
| M3+ | 81,4 % · 0,832 | 81,3 % · 0,811 |
| M1, 751 clases | 80,7 % · 0,839 | 78,2 % · 0,800 |
| M0 (V3.0 + filtro Chile) | 74,5 % · 0,734 | 76,6 % · 0,790 |
| M2-Chile | 72,4 % · 0,720 | 76,4 % · 0,688 |
| M3 | 69,0 % · 0,700 | 75,3 % · 0,688 |
| M0 (Perch 2.0) | 61,4 % · 0,657 | 60,2 % · 0,666 |

**Cómo leerlos.** En top-1, los cuatro primeros empatan: las diferencias son de pocas grabaciones y ninguna es significativa (McNemar, p ≥ 0,15). Elegimos M3-Mundo+ porque cubre unas 64 especies más que el modelo base, tiene el mejor F1 macro de la prueba completa y mejora en las especies con pocas grabaciones. La especie correcta está entre sus tres primeras en el 91,7 % de la prueba completa.

**"No estoy seguro".** La app solo da una respuesta segura si la primera especie supera a la segunda por un margen de al menos 0,11, elegido en la validación chilena (notebook 11). En la prueba completa responde segura en el 81,6 % de las grabaciones y en esas acierta el 90,3 %. Ese corte no detecta especies que el modelo no conoce: suele responder con una parecida.

<p align="center"><img src="entrega_final/figuras/comparacion_modelos_top1.png" alt="Acierto top-1 de los modelos en las pruebas chilenas" width="760"></p>

La tabla completa está en [`modelos/resultados.csv`](modelos/resultados.csv).

## Estructura

```
las_cotorras/
├── entrega_final/                        Informe, presentación, plan de acción, WBS y figuras
├── LogoTeam_bird-ai-1024.png             Logo del equipo
├── notebooks/                            Todo el código, en orden de ejecución
├── data/
│   ├── metadata/                         Inventario, manifiesto (división), lista Chile, equivalencias, exclusiones
│   ├── referencias/                      Filtro geográfico de Chile (las etiquetas de los modelos base no se publican)
│   ├── embeddings/                       (en una release) Embeddings de BirdNET 2.4 por especie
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
| `08b_datos_sinteticos_mundo` | Lo mismo para M3-Mundo+, con los grupos contados en Chile + mundo |
| `09_M3_sinteticos` | M3 y M3+: entrena la cabeza con datos chilenos y sintéticos, y prueba distintas proporciones |
| `09b_M3_mundo_sinteticos` | **M3-Mundo+, el modelo final** |
| `10_metricas_informe` | Métricas del modelo final contra M1: F1 por especie, matrices de confusión y confusiones principales |
| `11_umbral_no_seguro` | Elige el umbral de "no estoy seguro" en la validación chilena |
| `12_figuras_informe` | Figuras del informe y la presentación: análisis exploratorio, comparación de modelos y diagrama del sistema |

## Cómo reproducir

El repositorio trae todo lo que los notebooks leen y no pueden regenerar (manifiesto, lista Chile, equivalencias, exclusiones y filtro geográfico), así que al clonarlo se pueden correr en cadena. Lo pesado (audios, embeddings y modelos base) lo bajan o lo calculan los mismos notebooks.

**1. Ajustar las rutas a tu equipo.** Los notebooks no tienen rutas fijas en el código: usan dos variables de entorno.

| Variable | Para qué | Si no se define |
|---|---|---|
| `BIRDSONAR_DATA` | Carpeta para lo pesado: `audio/` (~31 GB), `embeddings/` (caché por grabación), `modelos/base/` y `predicciones/` | `D:/Proyectos/BirdSonar`, la ruta del equipo, que **casi seguro hay que cambiar** |
| `BIRDSONAR_PROYECTO` | Raíz de esta carpeta (la que contiene `notebooks/` y `data/`) | Se encuentra sola subiendo desde la carpeta donde se abre el notebook |

Se pueden definir en el sistema o al comienzo de cada notebook, antes de la celda de rutas, por ejemplo `os.environ["BIRDSONAR_DATA"] = "C:/datos/birdsonar"`. La columna `archivo` del manifiesto es relativa a `BIRDSONAR_DATA`, así que los audios quedan bien ubicados en cualquier carpeta.

**2. Instalar el entorno.** Python 3.14 con `numpy`, `pandas`, `scipy`, `soundfile`, `scikit-learn`, `matplotlib`, `librosa`, `onnxruntime`, `birdnet` 1.6 y `ai-edge-litert`. El notebook 05b, que solo verifica Perch, usa un kernel aparte con Python 3.12 y TensorFlow 2.21; se puede saltar.

**3. Conseguir una API key de Xeno-canto** en <https://xeno-canto.org/account> y dejarla en la variable de entorno `XENO_CANTO_API_KEY` (o en un `.env`, que está ignorado por git). **Nunca escribirla en un notebook.** La necesita el notebook 02 para bajar los audios.

**Atajo sin audios.** Con los dos `.zip` de la [*release*](https://github.com/NicolasTorresSSNA/sic_ia_2026/releases/tag/birdsonar-embeddings-v1) descomprimidos en esta carpeta (`las_cotorras/`) se pueden volver a entrenar y evaluar las cabezas sin bajar ni una grabación: se saltan `02`, `03`, `05`, `08` y `08b`. Solo falta bajar BirdNET 2.4 una vez: con la variable de entorno `BIRDNET_APP_DATA` apuntando a `BIRDSONAR_DATA/modelos/base`, basta con `import birdnet; birdnet.load("acoustic", "2.4", "tf", library="litert")`.

**4. Correr los notebooks en orden:**

- `01` es opcional: el inventario y el manifiesto ya vienen en `data/metadata/`. Si se corre, vuelve a consultar Xeno-canto, pero mantiene las grabaciones elegidas (`CONGELAR_SELECCION = True`).
- `01b` baja las etiquetas de los modelos base a `data/referencias/`, que necesitan los notebooks 04 a 11. Hay que correrlo al menos una vez.
- `02` baja los audios (14,7 h a 1 solicitud por segundo; es reanudable) y `03` calcula los embeddings (también reanudable). Son los pasos largos.
- `05`, `06` y `07` evalúan y entrenan M0, M1 y M2. Cargan el arnés `04` con `%run` (igual que `09`, `09b`, `10` y `11`), así que `04` no se corre aparte.
- `08` y después `09` generan los sintéticos chilenos y entrenan M3. `08b` y después `09b` hacen lo mismo para M3-Mundo+, y reutilizan los sintéticos de `08`.
- `10`, `11` y `12` arman las métricas, el umbral y las figuras. **`10` y `12` se pueden correr sin bajar los audios**, porque leen las predicciones ya incluidas en `modelos/` (`10` necesita antes las etiquetas del `01b`).

Si solo se quieren usar las cabezas ya entrenadas, basta con BirdNET 2.4 para calcular los embeddings (ver [`modelos/README.md`](modelos/README.md)).

## Créditos y licencias

- Grabaciones: [Xeno-canto](https://xeno-canto.org); cada audio conserva la licencia y el crédito de su autor (columnas del manifiesto).
- BirdNET 2.4: Kahl, S., Wood, C. M., Eibl, M., & Klinck, H. (2021). BirdNET: A deep learning solution for avian diversity monitoring. *Ecological Informatics*, 61, 101236. Licencia CC BY-NC-SA 4.0: las cabezas de M1, M2 y M3 derivan de él, así que este proyecto **no tiene uso comercial**.
- BirdNET+ V3.0 (Apache 2.0) y Perch 2.0 de Google (Apache 2.0).
