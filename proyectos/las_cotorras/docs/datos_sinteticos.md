# BirdSonar — Datos sintéticos para M3

Equipo Las Cotorras · SIC 2026 IA · Pablo Rojas · 27 y 28 nov 2026

Código: `notebooks/08_datos_sinteticos.ipynb`, para correr donde estén los audios. Instrucciones paso a paso y resumen de las decisiones: `docs/LEEME_datos_sinteticos.txt`. Lista de especies: `data/metadata/especies_sinteticos.csv`. Manifiesto de los archivos generados: `data/metadata/manifest_sinteticos.csv`.

## Para qué

M3 suma audio artificial al entrenamiento de M2-Chile para responder la pregunta central del equipo: ¿los datos chilenos más datos sintéticos alcanzan o superan a los datos mundiales? La indicación fue generar **MP3 a 48 kHz, de 27 s en promedio, sintetizados exclusivamente desde audios de entrenamiento**.

## Qué mostró M2 y por qué hay dos grupos

M2-Chile tiene 133 clases, las especies con al menos 3 grabaciones chilenas de entrenamiento. Dentro de ellas ya le gana a M2-Mundo en la prueba completa, incluso en las especies con 3 a 9 grabaciones (top-1 86,3 % contra 82,9 %). Su derrota general (76,3 % contra 79,6 %) viene de 58 grabaciones de prueba de 13 especies que no tienen clase: todas tienen 0, 1 o 2 grabaciones chilenas de entrenamiento. Por eso el equipo decidió (28 nov) generar dos grupos. *Nota de Nicolás (28 nov): estas cifras son de antes de sacar *Laterallus spiloptera* de la evaluación; con la prueba completa recalculada (555 grabaciones, 70 especies), M2-Chile queda en 76,4 % contra 80,0 % de M2-Mundo, con 55 grabaciones de 12 especies sin clase. La conclusión no cambia.*

| Grupo | Especies | Fuentes | Proporción | Sintéticos | Uso |
|---|---:|---:|---|---:|---|
| **A**: reforzar | 133 (las clases de M2-Chile) | 1.233 | 1:3 (y 1:1 y 1:2 como subconjuntos) | 3.559 | M3 |
| **B**: clases nuevas | 11 (evaluables de la Lista Chile con 1–2 chilenas) | 16 | 1:9 | 144 | M3+, reportado aparte |

En total son 3.703 archivos, ~28 h de audio y ~2,4 GB. Las especies de B son *Cistothorus platensis*, *Cyanoliseus patagonus*, *Gallinago magellanica*, *Geranoaetus melanoleucus*, *G. polyosoma*, *Larosterna inca*, *Mareca sibilatrix*, *Myiopsitta monachus*, *Nothoprocta perdicaria*, *Phegornis mitchellii* y *Podilymbus podiceps*. *Ixobrychus involucris* no puede entrar porque tiene 0 grabaciones chilenas. *Laterallus spiloptera* estaba en la primera versión, pero el equipo la sacó de la app y de la evaluación el 28 nov (fuera de la Lista Chile).

B contradice la regla de "menos de 3 grabaciones, fuera": con 1 o 2 grabaciones el modelo puede memorizar al individuo. Se acepta porque sin clase esas grabaciones son error seguro, y se reporta aparte.

**Tope de 200** grabaciones de entrenamiento por especie, entre reales y sintéticas: `n_sinteticos = min(proporción × reales, 200 − reales)`. Solo afecta a *Turdus falcklandii* (85 reales y 115 sintéticos).

**Qué anclas reciben cada `k`.** Cada grabación real es el "ancla" de sus sintéticos. Primero todas reciben `k = 1`, después `k = 2`, y así hasta completar `n_sinteticos`, con el orden sorteado por especie. Por eso `k ≤ 1` es siempre 1:1 exacto.

## Cómo se fabrica cada archivo

1. **Dónde canta la especie.** Los puntajes de BirdNET 2.4 por ventana de 3 s se calculan sobre los embeddings del notebook 03 con la capa de salida del filtro Chile de M1 (`emb @ W.T + b`), sin volver a procesar audio. Una ventana tiene canto si el puntaje de la especie es ≥ 0,30. Las 15 especies sin clase en 2.4, y las grabaciones sin ninguna ventana sobre el umbral, usan la energía en la banda de 1 a 10 kHz.
2. **Línea de tiempo.** La duración se sortea entre 18 y 36 s (promedio 27). Se ordenan trozos con canto de hasta 9 s del ancla y de hasta 2 grabaciones más de la especie, de preferencia de otro grabador, con pausas de 0,3 a 2,5 s y fundidos de 50 ms.
3. **Variaciones** (cada una con probabilidad 0,5): tono de ±1 semitono y velocidad de ±10 % (librosa), y un filtro de ecualización de ±6 dB entre 500 Hz y 8 kHz.
4. **Fondo** (con probabilidad 0,8): ventanas sin aves claras (puntaje máximo < 0,05 entre las 751 clases de Chile) de grabaciones chilenas de entrenamiento de **otras** especies, mezcladas con una relación señal/ruido de 3 a 20 dB.
5. **Salida:** pico entre −6 y −1 dBFS; MP3 mono de 48 kHz a ~192 kbps en `BIRDSONAR_DATA/audio_sintetico/<Especie>/S<id>.mp3`.

Cada archivo tiene su propia semilla, así que repetir la corrida da los mismos archivos. Los ID son `90.000.000 + índice de la especie × 1000 + j × 10 + (k − 1)` y no chocan con los de Xeno-canto. El manifiesto anota el grupo, `k`, el ancla, las fuentes, su grabador, el método de detección, el fondo y todos los parámetros.

## Garantías

- **Solo entrenamiento.** Antes de escribir cada archivo, una aserción exige que todo ID usado, del canto o del fondo, sea una grabación chilena de entrenamiento del manifiesto. El paso 4 vuelve a revisarlo desde `manifest_sinteticos.csv` y lo cruza contra todos los ID de validación y prueba.
- **Formato y cantidades.** Se relee cada archivo y se comprueba que sea de 48 kHz y mono, que la duración promedio sea de unos 27 s y que cada especie tenga exactamente `n_sinteticos`, con 1 por grabación real en `k = 1`.
- **Escucha.** Se escuchan 2 sintéticos por especie de B y 1 por especie evaluable de A (~80 archivos, con una lista de reproducción HTML que pone cada sintético al lado de su original). Los malos se marcan `descartado = True` y M3 no los usa.
- **Reconocimiento.** El paso 7 compara el % de top-3 de BirdNET 2.4 en los sintéticos con el de sus grabaciones reales. Una caída grande indica que la receta tapa el canto.

Los sintéticos **solo van a entrenamiento**. M3 gana solo si mejora en la prueba real.

## Prueba del código (28 nov)

Se corrió el notebook completo con audio falso (tonos con la misma duración y frecuencia de muestreo que las grabaciones reales) para *Larosterna inca* y *Phegornis mitchellii* (B) y *Turdus falcklandii* (A, la única con tope). Resultados: 142 archivos (9 + 18 + 115; *T. falcklandii* con 85 en `k = 1` y 30 en `k = 2`); todos de 48 kHz y mono; duración promedio de 26,8 s; 0 fuentes fuera de Chile-entrenamiento; grupo A idéntico a las clases de M2-Chile; síntesis a ~1 s por archivo y embeddings a ~0,5 s por archivo. Con audio falso, el top-3 de los sintéticos es 0 %, lo esperado porque no hay aves: el control del paso 7 detecta cuando el canto no está.

## Cómo usarlo en M3

- **M3** (133 clases): `cargar_sinteticos(grupos=("A",), k_max_a=1, 2 o 3)` para 1:1, 1:2 o 1:3. La proporción se elige con la validación chilena.
- **M3+** (133 + 11 clases): `cargar_sinteticos(grupos=("A", "B"), k_max_a=<la elegida>, k_max_b=9)`, más las grabaciones reales de B (1 o 2 por especie), bajando el mínimo por clase a 1 solo para esas especies.

## Corrida del 28 nov (PC de Nicolás)

Se corrió el notebook completo, en 50 minutos, con librosa 1.0 en Python 3.14. *Laterallus spiloptera* quedó fuera por la decisión del equipo.

- **Archivos:** 3.703 sintéticos, 3.559 de A y 144 de B, con 27,8 h en total y 27,0 s en promedio. Todos son de 48 kHz y mono, ninguno tiene NaN ni silencio, y cada especie tiene exactamente sus `n_sinteticos`.
- **Fuentes:** se usaron 1.249 grabaciones reales, ninguna de fuera de Chile-entrenamiento ni de validación o prueba.
- **Dónde quedó cada cosa:**
  - audios en `BIRDSONAR_DATA/audio_sintetico/` (2,3 GB);
  - caché `.npy` en `BIRDSONAR_DATA/embeddings/birdnet24_sint/`;
  - paquetes por especie en `data/embeddings/birdnet24_sint/` (144 `.npz`, 67 MB, en Drive);
  - manifiesto en `data/metadata/manifest_sinteticos.csv`.
- **Control del paso 7:** BirdNET 2.4 deja la especie en su top-3 en el 87,8 % de las grabaciones reales y en el 85,0 % de los sintéticos. En 12 especies cae 30 puntos o más. Las mayores caídas son *Podiceps occipitalis*, *Fulica rufifrons*, *F. armillata*, *Sicalis lebruni* y *Rallus antarcticus*.
- **Escucha (paso 8, agregado por Nicolás):** la lista `BIRDSONAR_DATA/escucha_sinteticos/lista_escucha.html` se abre en el navegador. Pone primero 24 sintéticos de esas 12 especies, elegidos entre los que BirdNET no reconoce, y después la muestra al azar de 79. Cada sintético va al lado de su original y hay una casilla para marcar los que se descartan. La escucha se hizo el 28 nov: 20 descartes (16 de A y 4 de B) quedaron en `DESCARTAR`. El 29 nov se sumaron los 5 sintéticos de bandurria cuyo canto salía de XC783602, grabación excluida del entrenamiento porque no se oye el ave. M3 usa 3.678 sintéticos.

## Versión Mundo para M3-Mundo+ (notebook 08b, 29–30 nov)

M3-Mundo+ parte de M2-Mundo, que entrena con las grabaciones de Chile y del resto del mundo. Por eso los grupos y los sintéticos se recalcularon con ese criterio en un notebook aparte, `notebooks/08b_datos_sinteticos_mundo.ipynb`. El 08 quedó intacto.

- **Grupos:** se cuentan las grabaciones de entrenamiento de Chile y del mundo, en todas las especies de la Lista Chile que tienen al menos una. El grupo A son las que tienen 3 o más: 261 especies con 7.853 reales, y coincide exactamente con las clases de M2-Mundo. El grupo B son las que tienen 1 o 2: 36 especies con 58 reales. No se limitó a las evaluables, que en B es solo *Nothoprocta perdicaria*.
- **Cantidades:** son las mismas reglas del 08, es decir A 1:3, B 1:9 y un tope de 200 grabaciones por especie entre reales y sintéticas. El objetivo es 14.051 sintéticos para A y 522 para B.
- **Reutilización:** los sintéticos del 08 que no fueron descartados se reutilizan cuando su `k` cabe en la proporción de su grupo Mundo, sin pasar del objetivo de la especie. Son 3.583, que conservan su ID 90M y su archivo, con `reutilizado = True` y su grupo anterior en `grupo_08`. Se generaron 10.991 nuevos, con IDs `91.000.000 + índice·10.000 + j·10 + (k − 1)`.
- **Regla nueva, solo en el 08b:**
  - El canto sale de cualquier grabación de entrenamiento, chilena o del resto del mundo. Los nuevos usan 6.355 grabaciones de canto, 5.458 de ellas del resto del mundo.
  - El fondo sigue saliendo solo de grabaciones de entrenamiento chilenas: 1.005 grabaciones con 8.619 ventanas.
  - Nada sale de validación ni de prueba; el notebook lo verifica con asserts.
- **Anclas de los nuevos:** primero se usan las grabaciones sin sintéticos reutilizados, por rondas `k = 1, 2, …`. Después se llenan los `k` libres de las que ya tenían reutilizados, que son los cupos que dejaron los descartes de la escucha del 08. La primera corrida no tenía este relleno y dejó 11 especies con 1 o 2 sintéticos menos. Se corrigió el 30 nov y ahora el paso 4 falla si alguna especie queda incompleta.
- **Resultado:** 14.574 sintéticos, todos de 48 kHz y mono, con 109,1 h en total y 27,0 s en promedio. Las 297 especies tienen exactamente su cantidad. La corrida tomó unas 3 h en el equipo de Nicolás.
- **Dónde quedó cada cosa:**
  - audios nuevos en `BIRDSONAR_DATA/audio_sintetico_mundo/` (6,7 GB); los reutilizados siguen en `audio_sintetico/`;
  - caché `.npy` en `BIRDSONAR_DATA/embeddings/birdnet24_sint_mundo/`;
  - paquetes por especie en `data/embeddings/birdnet24_sint_mundo/` (297 `.npz` con reutilizados y nuevos, 262 MB, en Drive);
  - lista de especies en `data/metadata/especies_sinteticos_mundo.csv`;
  - manifiesto en `data/metadata/manifest_sinteticos_mundo.csv`.
- **Control (paso 7, solo los nuevos):** BirdNET 2.4 deja la especie en su top-3 en el 86,5 % de las grabaciones reales y en el 83,2 % de los sintéticos. En 19 especies cae 30 puntos o más.
- **Escucha:** se hace con `BIRDSONAR_DATA/escucha_sinteticos/lista_escucha_mundo.html`, que trae 164 sintéticos nuevos: 37 de las 19 especies prioritarias y 127 al azar. Los descartes se anotan en `DESCARTAR` del 08b. Los reutilizados no se descartan aquí, porque ya pasaron la escucha del 08. Nicolás la revisó completa el 30 nov y descartó 18. Uno de ellos, S93660620, salía de XC881240, una grabación de ñañarca (*Systellura longirostris*, Colombia) que es silencio digital: pico de −118 dBFS en 207 s y BirdNET ≤ 0,0002 en todas sus ventanas. Se excluyó en `grabaciones_excluidas.csv`, y como al sacarla cambian los índices de anclaje de la especie, sus 102 sintéticos nuevos se regeneraron. El respaldo quedó en `BIRDSONAR_DATA/respaldo_sint_nanarca_881240/`. Los otros 17 descartes quedaron en `DESCARTAR`, así que M3-Mundo+ usa 14.557 sintéticos.
