# data/embeddings (en una *release*)

Aquí van los embeddings de BirdNET 2.4 que calcula el notebook `03_embeddings_birdnet24.ipynb`: un vector de 1.024 dimensiones (float16) por cada ventana de 3 s de cada grabación del manifiesto. Son la entrada de las cabezas propias de M1, M2 y M3. Los reales pesan unos 350 MB (301 especies, 12.998 grabaciones, 179.552 ventanas) y, con los sintéticos, suman unos 680 MB en 742 archivos. Cada archivo es liviano, pero todos juntos harían el repositorio unas 20 veces más pesado para quien lo clone, así que se publican aparte:

**[Release `birdsonar-embeddings-v1`](https://github.com/NicolasTorresSSNA/sic_ia_2026/releases/tag/birdsonar-embeddings-v1)**

| Archivo | Contenido |
|---|---|
| `birdsonar_embeddings_reales.zip` | `birdnet24/`: lo que usan M1 y M2 |
| `birdsonar_embeddings_sinteticos.zip` | `birdnet24_sint/` (M3 y M3+), `birdnet24_sint_mundo/` (M3-Mundo+) y sus manifiestos (`data/metadata/manifest_sinteticos*.csv`) |

Se descomprimen dentro de `las_cotorras/` y cada archivo queda en su lugar. Los audios no se incluyen.

## Formato

- `birdnet24/<Especie>.npz`: un paquete por especie con los arrays `emb` (ventanas × 1024), `id` (id de Xeno-canto de cada grabación), `ini` (fila donde empieza cada grabación) y `n` (cuántas ventanas tiene). `birdnet24/indice_paquetes.csv` lista los paquetes.
- `birdnet24_sint/<Especie>.npz` y `birdnet24_sint_mundo/<Especie>.npz`: lo mismo para los audios sintéticos de M3 (notebook 08) y de M3-Mundo+ (notebook 08b).

El paquete **no guarda el conjunto** (entrenamiento, validación o prueba): se lee siempre de `data/metadata/manifest_descarga.csv` al cargar los datos con `cargar_conjunto()` (notebook 03). Así, si la división cambiara, no habría que recalcular nada.

## Cómo regenerarla desde los audios

1. Bajar los audios con el notebook 02 (necesita la API key de Xeno-canto y ~31 GB en `BIRDSONAR_DATA`).
2. Correr el notebook 03. Deja un `.npy` por grabación en `BIRDSONAR_DATA/embeddings/birdnet24/` (caché reanudable) y al final los empaqueta aquí por especie.
