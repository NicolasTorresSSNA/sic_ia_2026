# data/metadata

Metadatos de las grabaciones y de las especies. Aquí se publican solo los seis archivos que necesitan los notebooks para reproducir la división y la evaluación.

| Archivo | Lo escribe | Qué contiene |
|---|---|---|
| `inventario_especies.csv` | notebook 01 | Una fila por especie (308): grabaciones, minutos y grabadores en Chile y en el mundo, cuántas van a cada conjunto y si cumple cada criterio de viabilidad (`viable_*_20g_30m` es el de trabajo: ≥ 20 grabaciones y ≥ 30 min), si es evaluable y si entra en la clase "pocos ejemplos" |
| `manifest_descarga.csv` | notebook 01 | Una fila por grabación descargada: id de Xeno-canto, especie, grabador (`rec` y `rec_norm`), país, coordenadas, calidad, licencia, origen (Chile/mundo), conjunto (`split`), si es prueba no vista y ruta del audio (`archivo`, relativa a `BIRDSONAR_DATA`). **Es la división definitiva**: todos los notebooks leen el conjunto desde aquí |
| `lista_chile.csv` | notebook 01b | Lista de aves de Chile (306 de las 308 especies), con el filtro geográfico de BirdNET 2.4 y V3.0, la macrozona principal y los conteos del inventario |
| `equivalencias_nombres.csv` | notebook 01b | Equivalencias de nombres entre Xeno-canto, BirdNET 2.4, BirdNET+ V3.0 y Perch 2.0 (ver `docs/lista_chile_equivalencias.md`) |
| `grabaciones_excluidas.csv` | a mano | Grabaciones con errores de datos confirmados (por ejemplo, una en que no se oye la especie), con el motivo y quién lo detectó. Los notebooks 03, 04, 08, 08b y 12 las sacan de todos los conjuntos sin cambiar la división |
| `especies_sinteticos_mundo.csv` | notebook 08b | Especies de M3-Mundo+ con su grupo (A: ≥ 3 grabaciones de entrenamiento; B: 1 o 2) y cuántos sintéticos le tocan a cada una. La lee el notebook 10 |

## Lo que no se publica

En la carpeta de trabajo del equipo también están estos archivos, que se regeneran con los notebooks o son copias de respaldo:

- `mundo/*.json` y `xc_chile_aves.json`: respuestas crudas de la API de Xeno-canto por especie (~40 MB). Las vuelve a bajar el notebook 01 con una API key propia.
- `inventario_chile.csv`: resumen del inventario solo para Chile (notebook 01).
- `inventario_especies_v1.csv` y `manifest_descarga_v1.csv`: la división del 24 nov, antes de normalizar los nombres de grabador. Quedó reemplazada; la comparación está en `docs/division_conjuntos_comparacion.md`.
- `descargas_log.csv`: bitácora de la descarga de audios (notebook 02).
- `revision_splits.csv` y `revision_splits_resumen.txt`: revisión de fuga entre conjuntos (notebook 01b).
- `especies_sinteticos.csv`, `manifest_sinteticos.csv` y `manifest_sinteticos_mundo.csv`: especies y parámetros de los audios sintéticos de M3 y M3-Mundo+. Los escriben los notebooks 08 y 08b al generar los sintéticos (con semilla fija); los descartes de la escucha están anotados en cada notebook.
