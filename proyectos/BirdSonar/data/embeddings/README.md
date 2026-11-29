# data/embeddings (no publicada)

Aquí van los embeddings de BirdNET 2.4 que calcula el notebook `03_embeddings_birdnet24.ipynb`: un vector de 1.024 dimensiones (float16) por cada ventana de 3 s de cada grabación del manifiesto. Son la entrada de las cabezas propias de M1, M2 y M3. No se suben porque pesan unos 350 MB (301 especies, 12.998 grabaciones, 179.552 ventanas) y se derivan de los audios, que tampoco están en el repositorio.

## Formato

- `birdnet24/<Especie>.npz`: un paquete por especie con los arrays `emb` (ventanas × 1024), `id` (id de Xeno-canto de cada grabación), `ini` (fila donde empieza cada grabación) y `n` (cuántas ventanas tiene). `birdnet24/indice_paquetes.csv` lista los paquetes.
- `birdnet24_sint/<Especie>.npz`: lo mismo para los audios sintéticos de M3 (notebook 08).

El paquete **no guarda el conjunto** (entrenamiento, validación o prueba): se lee siempre de `data/metadata/manifest_descarga.csv` al cargar los datos con `cargar_conjunto()` (notebook 03). Así, si la división cambiara, no habría que recalcular nada.

## Cómo regenerarla

1. Bajar los audios con el notebook 02 (necesita la API key de Xeno-canto y ~31 GB en `BIRDSONAR_DATA`).
2. Correr el notebook 03. Deja un `.npy` por grabación en `BIRDSONAR_DATA/embeddings/birdnet24/` (caché reanudable) y al final los empaqueta aquí por especie.
