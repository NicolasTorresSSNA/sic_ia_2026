# modelos/M3

M3 responde la pregunta central del equipo: ¿los datos chilenos más audios sintéticos alcanzan a los datos de todo el mundo (M2-Mundo)? Es la misma cabeza de M2-Chile, entrenada con las grabaciones chilenas de entrenamiento más los sintéticos que genera `notebooks/08_datos_sinteticos.ipynb` (ver `docs/datos_sinteticos.md`). La entrena `notebooks/09_M3_sinteticos.ipynb`.

| Archivo | Contenido |
|---|---|
| `cabeza.npz`, `clases.txt` | M3: 133 clases (las de M2-Chile), 3 sintéticos por cada grabación real |
| `config.json`, `metricas.json` | Hiperparámetros, semilla, sintéticos usados y descartados en la escucha, y métricas en prueba |
| `barrido.csv` | Búsqueda de hiperparámetros en la validación chilena |
| `ablacion_proporcion.csv` | El mismo modelo con proporciones real:sintético de 1:0, 1:1, 1:2 y 1:3 |
| `M3_mas/` | M3+: suma 11 especies con muy pocas grabaciones reales (grupo B), con 9 sintéticos por cada real (144 clases). `control_sinteticos_B.csv` compara entrenarlas con y sin sintéticos |

Resultados (top-1 · F1 macro): M3 llega a 69,0 % · 0,700 en la prueba no vista y 75,3 % · 0,688 en la completa; M3+, a 81,4 % · 0,832 y 81,3 % · 0,811. La tabla completa está en `modelos/resultados.csv`.
