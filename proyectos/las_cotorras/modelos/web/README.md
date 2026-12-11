# modelos/web

El modelo de la página web no se copia aquí: vive en el repositorio del prototipo, [BirdSonar-page](https://github.com/NicolasTorresSSNA/BirdSonar-page), y se usa en <https://nicolastorresssna.github.io/BirdSonar-page/>.

| Archivo en BirdSonar-page | Qué es |
|---|---|
| `model/birdnet24_embeddings.onnx` (36 MB) | Extractor de embeddings de BirdNET 2.4 en ONNX; corre en el navegador con onnxruntime-web |
| `model/head/` | Nuestra cabeza M3-Mundo+ (297 especies), exportada desde `modelos/M3_mundo/cabeza.npz` |
| `tools/` | Scripts que exportan el extractor y la cabeza |

La página usa el mismo umbral de "no estoy seguro" que `modelos/M3_mundo/umbral.json` (margen ≥ 0,11).
