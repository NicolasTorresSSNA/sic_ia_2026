# BirdSonar — Modelos, experimentos y cronograma (24 nov – 3 dic 2026)

Equipo Las Cotorras, ahora con 3 integrantes. Documento de trabajo creado el 19 nov 2026 y reorganizado el 24 nov tras la decisión del equipo.

> **Decisión del equipo (24 nov 2026): el proyecto se construye sobre BirdNET v2.4**, porque tiene más margen de mejora contra sí mismo y se puede optimizar para Chile. Perch 2.0 y BirdNET+ V3.0 quedan como "vara alta" de comparación (M0), usados tal como vienen. Ajustes del mismo día: prueba = grabaciones chilenas subidas desde el 1 abr 2025; criterio de trabajo ≥ 20 grabaciones y ≥ 30 min (se comparan varios con validación); división 70/15/15 por grabador, por separado para Chile y el mundo; 308 especies con tope de 200 grabaciones; código en notebooks. Las secciones 1 y 2 se conservan como antecedente de esa decisión. Desde la sección 3 está el plan vigente.

---

## 1. Antecedentes: en qué se diferencian los modelos evaluados

Los dos son redes convolucionales ya entrenadas con miles de especies de aves, y los dos están en Hugging Face, pero fueron hechos para cosas distintas.

**EfficientNet-B1-BirdSet-XCL** (`DBD-research-group/EfficientNet-B1-BirdSet-XCL`) es un modelo de investigación. Parte de la EfficientNet-B1 de Google y fue reentrenado con BirdSet, el benchmark de cantos de aves publicado en ICLR 2025, en su conjunto más grande (XCL, sacado completo de Xeno-canto). Reconoce 9.736 especies, recibe recortes de 5 segundos a 32 kHz convertidos a espectrograma mel de 256 bandas y tiene unos 19 millones de parámetros. Se carga con `transformers` (`EfficientNetForImageClassification`) en PyTorch, así que se puede reentrenar entero o por capas, como vimos en el Cap. 12. Su punto débil es lo práctico: no trae procesador de audio (el preprocesamiento hay que copiarlo del repositorio de BirdSet, y la ficha tiene una inconsistencia en el `hop_length`, que dice 2048 en el texto y 256 en el código), no tiene filtro geográfico y la ficha no informa licencia ni métricas.

**BirdNET v2.4** (Cornell + TU Chemnitz; en Hugging Face hay copias como `tphakala/BirdNET-v2.4` en ONNX y `sammlapp/BirdNET_v2.4` en Keras) es un producto maduro. Reconoce 6.522 clases (aves y algunos sonidos no-ave), recibe audio crudo de 3 segundos a 48 kHz (el espectrograma lo calcula adentro) y entrega probabilidades independientes por especie (sigmoide). Lo más útil para nosotros es que trae un **filtro por ubicación y semana** (latitud, longitud y semana del año) que deja solo las especies esperables en un lugar, y que permite entrenar un **"custom classifier"**: una cabeza pequeña sobre los embeddings del modelo, que se puede *agregar* a las clases existentes (Append) o *reemplazarlas* (Replace). La limitación es que el backbone queda congelado: es transfer learning por extracción de características, no un fine-tuning de la red. La licencia es CC BY-NC-SA 4.0, sin problema para uso académico si se cita.

**BirdNET+ V3.0** (`birdnet-team/birdnet-V3.0-dev` en GitHub; los pesos están en Zenodo y no hay repositorio oficial en Hugging Face) es la generación nueva de BirdNET. Salió el 13 nov 2026 y la versión 3.0.1, que corrige problemas de conversión de los archivos sin cambiar los pesos, el 19 nov. Reconoce 11.709 especies de animales, de las cuales 9.788 son aves, más 16 clases de sonidos no animales. Usa un backbone EfficientNetV2-S, recibe audio crudo a 32 kHz (de 2 a 12 s; el espectrograma se calcula adentro) y entrega un embedding de 1.280 dimensiones. Viene en TorchScript, ONNX, TFLite y Core ML, con licencia Apache 2.0 para los pesos y MIT para el código. Tiene un geomodelo nuevo por latitud, longitud y semana del año. Según sus autores, en el benchmark WABAD duplica la precisión de v2.4 (AP 0,552 frente a 0,272), aunque usa unas diez veces más cómputo. Los riesgos son su novedad (el repositorio sigue marcado como "-dev", hay pocos ejemplos de terceros y no incluye código de entrenamiento, solo la receta), que sus puntajes no están calibrados y su peso para el navegador: 72 MB en la versión ONNX FP16 podada y 173 MB en la FP16 completa.

**Perch 2.0** (Google DeepMind y Google Research; paper "The Bittern Lesson for Bioacoustics", agosto 2025, revisado en enero 2026) es un modelo pensado desde el inicio para entregar *embeddings*. Usa un backbone EfficientNet-B3 de 12 millones de parámetros, recibe 5 segundos a 32 kHz (espectrograma mel de 128 bandas) y entrega un embedding de 1.536 dimensiones más 14.795 clases (14.597 especies de aves, mamíferos, anfibios e insectos, y 198 clases de sonidos de FSD50K). Se entrenó con 1,54 millones de grabaciones: Xeno-canto (896 mil, descargadas en marzo de 2025), iNaturalist, Tierstimmenarchiv y FSD50K. Usa autodestilación (una cabeza de prototipos le enseña a la cabeza lineal) y una tarea auxiliar de *predecir de qué grabación viene cada ventana*. En los benchmarks independientes que reporta, obtiene el mejor AUROC en BirdSet (0,908 frente a 0,896 de AudioProtoPNet y 0,839 de Perch 1.0) y el mejor resultado en BEANS, aunque en cmAP de BirdSet lo supera levemente BirdMAE-L ajustado (0,440 frente a 0,431). El paper evalúa siempre con el modelo **congelado** y una cabeza lineal encima, al estilo "agile modeling". La versión oficial está en Kaggle (TensorFlow), con licencia Apache 2.0. En Hugging Face hay versiones comunitarias en ONNX y TFLite que reciben audio crudo y calculan el espectrograma adentro (por ejemplo `justinchuby/Perch-onnx`, con una variante sin el operador DFT, y `sammlapp/Perch_v2_headless`, que solo entrega embeddings). **No trae filtro geográfico.** El paper no compara con BirdNET ni informa cobertura específica de Sudamérica.

Hay un riesgo que afecta a todos y que hay que controlar: **todos se entrenaron con Xeno-canto**. Si probamos con grabaciones de Xeno-canto que el modelo ya vio, los resultados van a salir inflados. Por eso el conjunto de prueba debe tener grabaciones subidas después del corte de entrenamiento de los modelos (el filtro `since:` de la API ayuda) y grabaciones propias con celular. Con BirdNET+ V3.0 el riesgo es mayor, porque su corte de datos es muy reciente (no lo encontramos publicado). Para compararlo de forma justa, **las grabaciones propias pasan a ser la prueba más confiable**.

## 2. Antecedentes: tabla de prioridad (antes de la decisión)

Puntaje de 1 a 5 por criterio, ponderado según lo que más pesa en nuestro proyecto. Los puntajes de "rendimiento sin ajuste" son una expectativa y se confirman en la prueba rápida del 20 nov.

| Criterio | Peso | EfficientNet-BirdSet | BirdNET+ V3.0 | Perch 2.0 | BirdNET v2.4 | Por qué |
|---|---:|:---:|:---:|:---:|:---:|---|
| Coherencia con el Plan de Acción (EfficientNet + transfer learning, Cap. 12) | 20 % | 5 | 4 | 4 | 3 | El plan dice "ajustar una EfficientNet sobre espectrogramas". V3.0 (EfficientNetV2-S) y Perch (EfficientNet-B3) son EfficientNet, pero se usan sobre todo como extractores de características. |
| Fine-tuning real (reentrenar capas, agregar especies) | 20 % | 5 | 3 | 3 | 2 | BirdSet se reentrena completo en PyTorch. V3.0 trae un `.pt` sin código de entrenamiento. Perch oficial está en TensorFlow (hay pesos PyTorch comunitarios) y su diseño apunta a cabezas sobre embeddings congelados. V2.4 solo permite cabeza. |
| Rendimiento esperado sin ajuste en aves chilenas | 15 % | 3 | 5 | 5 | 4 | Perch es el mejor en los benchmarks independientes (BirdSet, BEANS). V3.0 duplica a v2.4 en WABAD según sus autores. No hay comparación directa entre ambos: hay que medirlo. |
| Recorte regional a Chile (Experimento 1) | 15 % | 3 | 5 | 3 | 5 | Los BirdNET traen geomodelo. En BirdSet y Perch hay que enmascarar con una lista de Chile, que se puede sacar del geomodelo de BirdNET. |
| Despliegue en GitHub Pages (navegador) | 15 % | 3 | 3 | 4 | 4 | Perch, V3.0 y v2.4 tienen ONNX que recibe audio crudo. Perch sin cabeza tiene ~12 M de parámetros, y nuestra cabeza agrega casi nada. V3.0 pesa 72–173 MB. BirdSet requiere replicar el espectrograma. |
| Documentación, madurez y licencia | 10 % | 3 | 3 | 4 | 4 | Perch tiene paper revisado, Apache 2.0 y uso extendido en BirdCLEF, pero sus versiones ONNX son comunitarias. V3.0 salió hace 11 días. La ficha de BirdSet no muestra licencia. |
| Cobertura de especies | 5 % | 5 | 5 | 5 | 4 | 9.736 aves (BirdSet), 11.709 especies (V3.0), 14.597 especies (Perch) y 6.522 clases (v2.4). |
| **Total ponderado (máx. 5)** | **100 %** | **3,90** | **3,90** | **3,85** | **3,55** | |

**Cómo leer este empate.** Los tres primeros quedan a 0,05 de distancia, así que la tabla no decide por sí sola: el resultado depende de los pesos. Si el criterio "fine-tuning real" bajara de 20 % a 10 % (es decir, si aceptamos que entrenar una cabeza sobre embeddings congelados es transfer learning suficiente, como permite el Cap. 12), Perch y V3.0 quedarían por encima de BirdSet. Por eso **la decisión final la toma una medición, no la tabla**: el jueves 26 comparamos los modelos con las mismas grabaciones de prueba.

**Prioridad propuesta (revisada el 24 nov, con Perch).**

| Prioridad | Modelo | Rol en el proyecto |
|:---:|---|---|
| 1a | EfficientNet-B1-BirdSet-XCL | Variante **A** de M1–M3: fine-tuning completo por etapas. Se mantiene porque ya está en marcha. |
| 1b | Perch 2.0 | Variante **B** de M1–M3: modelo congelado más una cabeza propia (regresión logística o MLP) sobre embeddings de 1.536 dimensiones. Es barata: los embeddings se extraen una sola vez. Es la mejor candidata para la página web. |
| 2 | BirdNET+ V3.0 | Línea base de referencia (M0). Su geomodelo entrega la lista de especies de Chile que usan **todos** los modelos en M1. |
| 3 | BirdNET v2.4 | Solo como respaldo. |

Esto deja dos preguntas atractivas para la presentación: *¿conviene ajustar toda la red o basta con una cabeza sobre un buen modelo congelado?* y *¿un modelo ajustado con aves chilenas le gana a los modelos generales más nuevos?* Las dos tienen respuesta interesante, gane quien gane.

### Revisión del análisis hecho con la IA de Google

Revisamos punto por punto el documento `GoogleIA-analisis_bioacustica_aves_chile_perch2.md` (nota interna, no publicada) contra las fuentes primarias.

| Afirmación | Veredicto | Detalle |
|---|---|---|
| Perch 2.0 tiene ~14.500–15.000 clases, se entrenó con Xeno-canto, iNaturalist, Tierstimmenarchiv y FSD50K, y usa ventanas de 5 s a 32 kHz | Correcto | 14.795 clases y 1,54 M de grabaciones según el paper. |
| Perch 2.0 usa EfficientNet-B3 y Perch 1.0 usaba B1 | Correcto | 12 M de parámetros en el encoder. |
| Perch usa "separación de fuentes sonoras" | **Incorrecto** | La técnica es *predicción de la fuente*: adivinar de qué grabación viene cada ventana. No separa sonidos. |
| Perch tiene "la precisión más alta con ruido y pocos datos" | Exagerado | Es el mejor en AUROC de BirdSet y en BEANS, pero BirdMAE-L lo supera levemente en cmAP. No hay comparación con BirdNET ni pruebas con micrófono de celular. |
| Perch es "pesado para el navegador" y BirdSet es "fácilmente exportable" | **Contradictorio** | El encoder de Perch (12 M) es más chico que BirdSet-B1 (19 M), y ya hay versiones ONNX que reciben audio crudo. |
| BirdNET es una "red personalizada" de ~6.500 especies con licencia NC | **Desactualizado** | Vale para v2.4. BirdNET+ V3.0 (13 nov 2026) usa EfficientNetV2-S, reconoce 11.709 especies y tiene licencia Apache 2.0. |
| BirdNET está "muy probado en Merlin Bird ID" | Dudoso | Hasta donde sabemos, Merlin Sound ID usa un modelo propio de Cornell, distinto de BirdNET. |
| La licencia de BirdSet es MIT / Apache 2.0 | No verificado | La ficha del modelo no muestra licencia. |
| Conviene un modelo congelado con una cabeza propia antes que un fine-tuning completo cuando hay pocos datos | **Válido** | Es el enfoque que evalúa el paper y un riesgo real con nuestras especies escasas. Por eso agregamos la variante B. |
| Arquitectura con servidor FastAPI y Docker | No aplica | Nuestra entrega es GitHub Pages (estático). Perch en ONNX puede correr en el navegador. |
| Filtrar los audios de Xeno-canto por licencia y llevar registro de atribución | Válido | Para uso académico basta citar, pero hay que llevar el registro desde ya. |

**¿Hay sesgo?** En parte. Las cifras técnicas de Perch son correctas y la recomendación de fondo (modelo congelado con cabeza propia) se sostiene con evidencia independiente. Pero el documento le da a Perch "la más alta" en todo sin citar benchmarks, describe al competidor directo (BirdNET) con información desactualizada y le asigna a la red de Google un error técnico favorable ("separación de fuentes"). No lo descartamos, pero tampoco tomamos su conclusión tal cual: por eso Perch entra como variante B y la decisión se toma midiendo, no por la recomendación de una IA, ni de la de Google ni de esta.

## 3. Diseño de experimentos (base BirdNET v2.4)

### 3.1 Qué dicen los datos reales de Chile

El 24 nov corrimos `notebooks/01_inventario_xc.ipynb`, que trae solo metadatos y deja el resultado en `BIRDSONAR_DATA/metadata\` (`inventario_especies.csv` y `manifest_descarga.csv`). Xeno-canto tiene **4.631 grabaciones de aves de Chile, de 308 especies** (309 si se cuenta "Sonus naturalis", que son paisajes sonoros). Al exigir calidad A/B y excluir las licencias ND quedan **2.523 grabaciones chilenas**. El filtro ND pesa mucho: el 38 % de las grabaciones chilenas tiene esa licencia. Para las mismas 308 especies hay **36.872 grabaciones en el mundo**.

**Criterio de viabilidad.** Una especie es entrenable si tiene un mínimo de grabaciones y de minutos **en total** (A/B y sin ND), medido **antes de dividir** en conjuntos (decisión del equipo, 26 nov: es más intuitivo y no depende del sorteo). En la perspectiva Chile se cuentan solo las grabaciones chilenas; en la Mundo, las chilenas más las del resto del mundo elegidas (hasta 200). El equipo partió de **≥ 20 grabaciones y ≥ 50 min** (20 × 2,5 min, Clase 21), pero ese supuesto no calza con Xeno-canto: la duración mediana real es de **22 s** y solo el 4 % dura 2,5 min o más. **El criterio de trabajo pasa a ser ≥ 20 grabaciones y ≥ 30 min**, y el notebook marca los cuatro criterios para **elegir el mejor probando el modelo**. Esa elección se hace con el conjunto de **validación**, no con la prueba, para no contaminarla.

| Criterio | Especies perspectiva Chile | Especies perspectiva Mundo | Mundo con ≥ 3 de prueba Chile | Viables en Mundo y no en Chile (M3) |
|---|---:|---:|---:|---:|
| ≥ 20 grabaciones y ≥ 50 min | 3 | 54 | 21 | 51 |
| **≥ 20 grabaciones y ≥ 30 min (de trabajo)** | **13** | **79** | **33** | **66** |
| ≥ 20 grabaciones y ≥ 10 min | 31 | 142 | 58 | 111 |
| ≥ 20 grabaciones, sin mínimo de minutos | 37 | 150 | 60 | 113 |

Dificultad aceptada desde el inicio: en Chile, las grabaciones no vistas van a prueba, así que una especie viable puede quedar con poco entrenamiento. En la práctica no ocurre con el criterio de trabajo: las 79 especies viables tienen al menos 10 grabaciones de entrenamiento. Las 13 viables en la perspectiva Chile son chincol, zorzal, chercán, fío-fío, rayadito, loica, chucao, tordo, turca, chuncho, jilguero, tenca y churrín del norte.

Sobre la regla de "10 grabaciones de 3 grabadores" que propuse antes: no era un criterio de cantidad de datos sino de factibilidad. Para separar entrenamiento, validación y prueba sin repetir grabador hacen falta al menos 3 grabadores distintos. Queda reemplazada por el criterio del equipo; la condición de 3 grabadores sigue aplicándose solo para poder dividir una especie (sección 3.3).

### 3.2 ¿Los audios deben ser posteriores al entrenamiento de BirdNET 2.4?

**Solo los de prueba.** La fuga de datos importa al *evaluar*. Si el conjunto de prueba tiene audios que el modelo ya escuchó, el puntaje sale inflado. Para *entrenar* la cabeza propia, en cambio, se pueden usar audios que BirdNET ya vio: no hay fuga y desperdiciarlos sería caro. Si limitáramos el entrenamiento a audios posteriores a 2023, Chile bajaría de ~70 a ~50 especies entrenables.

La fecha de corte de la prueba la fija **el modelo más nuevo que comparamos**, no BirdNET 2.4:

| Modelo | Xeno-canto usado hasta |
|---|---|
| BirdNET v2.4 | antes de junio 2023 (fecha exacta no publicada) |
| Perch 2.0 | marzo 2025 |
| BirdNET+ V3.0 | 6 ene 2026 (Macaulay hasta 17 mar 2026) |

Opciones de corte para la prueba, con grabaciones chilenas A/B sin ND:

| Prueba = subidas desde… | Grabaciones de prueba | Especies (con ≥ 3) | Entrenables Chile que quedan |
|---|---:|---:|---:|
| 1 jul 2023 (posterior a v2.4) | 843 | 157 (76) | 50 |
| **1 abr 2025 (posterior a v2.4 y Perch)** | **226** | **84 (29)** | **69** |
| 7 ene 2026 (posterior a todos) | 117 | 59 (10) | 70 |

*Cifras del primer inventario. Con el notebook 01, que consulta especie por especie, la prueba quedó en **222 grabaciones de 83 especies, 28 con ≥ 3**, y 113 de ellas son posteriores al corte de V3.0.*

**Decisión (24 nov):** las grabaciones chilenas subidas **desde el 1 abr 2025** son **no vistas** y van siempre a la prueba. Es justa para BirdNET 2.4 y Perch. BirdNET+ V3.0 pudo haber escuchado parte de ellas (abr 2025 a ene 2026), lo que solo sube la vara; además se informa sobre el subconjunto estricto (desde el 7 ene 2026). Como esas grabaciones no alcanzan para una prueba del 15 %, la prueba se completa con grabaciones más antiguas (sección 3.3).

### 3.3 División en entrenamiento, validación y prueba

Se usa la división estándar **70 / 15 / 15**, **medida en minutos de audio** (no en número de grabaciones, porque los modelos trabajan con ventanas de 3 s y una grabación larga aporta más ventanas), aplicada **por separado a Chile y al resto del mundo** y **por grabador**: todas las grabaciones de un grabador de una especie quedan en un mismo conjunto, para que el modelo no aprenda el micrófono, el lugar o el mismo individuo. La **validación no es parte del entrenamiento**: sale del 85 % que no es prueba y sirve para ajustar opciones, elegir el criterio de especies y fijar el umbral de "no estoy seguro". La prueba se usa una sola vez, al final. Las especies con menos de 3 grabadores no se pueden dividir y quedan solo en entrenamiento.

| Origen | Entrenamiento | Validación | Prueba | Total |
|---|---:|---:|---:|---:|
| Chile, minutos | 1.269 | 243 | 472 | 1.984 |
| Resto del mundo, minutos | 4.675 | 1.069 | 1.046 | 6.790 |
| Chile, grabaciones | 1.407 | 449 | 658 | 2.514 |
| Resto del mundo, grabaciones | 6.688 | 1.810 | 1.987 | 10.485 |

| Origen | Entrenamiento | Validación | Prueba |
|---|---:|---:|---:|
| Chile, minutos | 64,0 % | 12,2 % | 23,8 % |
| Resto del mundo, minutos | 68,9 % | 15,7 % | 15,4 % |
| Chile, grabaciones | 56,0 % | 17,9 % | 26,2 % |
| Resto del mundo, grabaciones | 63,8 % | 17,3 % | 19,0 % |

Los porcentajes en grabaciones difieren de los en minutos porque los grabadores que aportan muchas grabaciones largas pesan mucho en minutos. Cada especie tiene su **propio sorteo** (semilla + nombre de la especie), así que cambiar una especie ya no reordena las demás. El orden de los grabadores es aleatorio y el único criterio para asignar un grabador es que acerque el conjunto a su meta de minutos: así cada grabador tiene la misma probabilidad de caer en cualquier conjunto, sea grande o chico. Un primer intento ordenaba de menor a mayor para calzar los minutos con más precisión, pero eso no es imparcial: la prueba del resto del mundo quedó con un 33 % de las grabaciones, casi todas cortas y de grabadores ocasionales, y el entrenamiento quedó concentrado en pocos grabadores con muchas grabaciones largas (menos diversidad de micrófonos y lugares para aprender).

**Corrección del 25 nov (revisión del equipo).** La primera división agrupaba por el nombre del grabador tal como viene en XC, y 18 personas aparecían escritas de dos formas ("Ignacio Escobar" e "ignacio escobar", espacios al final, entidades HTML como `&amp;`). En 13 especies, entre ellas el chincol, un mismo grabador quedó en dos conjuntos (61 grabaciones): fuga de datos. Ahora se agrupa por el nombre normalizado (`rec_norm`) y el notebook 01 verifica que ningún grabador quede en dos conjuntos de la misma especie. La selección de grabaciones quedó congelada (no hubo que bajar audios), y se descartaron las 3 que XC no entrega. Con las decisiones del 26 nov (criterio sobre el total, división por minutos, sorteo por especie) la división se rehízo completa; los audios descargados no cambian. La comparación entre la v1, la propuesta de Pablo y la versión adoptada está en [division_conjuntos_comparacion.md](division_conjuntos_comparacion.md).

**Sin excepciones (26 nov, tarde):** se probó una excepción para *Tachyeres pteneres* (quetru no volador) y se descartó: todas las especies siguen las mismas reglas. Sus 4 grabaciones útiles van a prueba: 3 chilenas no vistas, y 1 mundial de 2010 de un grabador que también tiene no vistas. Queda con 0 grabaciones de entrenamiento, así que no se entrena ni se evalúa en M1–M3; solo M0 puede responderla. `EXCEPCION_ENTRENAMIENTO` queda vacío en el notebook 01.

En Chile la prueba queda sobre el 15 % por una razón de diseño: las 222 grabaciones no vistas van siempre a prueba y arrastran a las grabaciones más antiguas de sus mismos grabadores.

La prueba chilena tiene **dos niveles**:
- **Prueba no vista** (222 grabaciones, 27 especies evaluables): la única justa para comparar con M0. Ahí se decide si le ganamos al mejor modelo global.
- **Prueba completa** (70 especies evaluables desde el 28 nov; antes 71, ver 3.4): incluye grabaciones antiguas que BirdNET 2.4, Perch y V3.0 pudieron haber escuchado. Sirve para comparar entre nuestros modelos (M1 a M3) con más especies. A M0 y M1 los favorece, así que es una comparación conservadora.

La **prueba del resto del mundo** (1.987 grabaciones) es secundaria: mide si el modelo reconoce la especie fuera de Chile. Si M2-Chile rinde mejor en la prueba chilena y peor en la mundial que M2-Mundo, es evidencia del "acento" regional.

### 3.4 Las dos perspectivas de datos y las listas de especies

Tienen razón en cómo funciona BirdNET 2.4: **el filtro por país limita qué especies puede responder el modelo, pero no cambia lo que aprendió**. Lo que sí controlamos son los datos con que entrenamos **nuestra cabeza** (lo que BirdNET llama *custom classifier*, entrenado por nosotros sobre los embeddings):

- **Perspectiva Mundo:** entrenamiento y validación de Chile más los del resto del mundo, hasta 200 grabaciones por especie. Hay más datos, pero se mezclan dialectos de otros países.
- **Perspectiva Chile:** solo entrenamiento y validación de Chile, más datos sintéticos en M3. Hay menos datos, pero el "acento" es el correcto.

Las dos se validan y se prueban con **los mismos conjuntos chilenos** y **las mismas especies**, para que la comparación sea justa.

Listas:
1. **Especies analizadas y descargadas:** las 308, con tope de 200 grabaciones por especie.
2. **Lista Chile (salida de la app):** las especies que el filtro de BirdNET 2.4 considera presentes en Chile, cruzadas con las 308. Resultado del notebook 01b: **306 de 308** (las 68 sin clase en 2.4 se incluyen igual, porque M2 y M3 pueden aprenderlas). Las equivalencias de nombres entre XC y los tres modelos están en `data/metadata/equivalencias_nombres.csv`.
3. **Entrenables:** las que cumplen el criterio de trabajo en cada perspectiva (hoy 79 en Mundo y 13 en Chile).
4. **Evaluables:** ≥ 3 grabaciones en la prueba chilena y al menos una de entrenamiento (70 en la completa desde el 28 nov, 27 en la no vista).

#### Decisiones del equipo (28 nov)

Las propuestas del 26 nov se cerraron así:
- **Modelo a batir: M1 con solo las especies de la app** (las 233 clases de 2.4 que corresponden a nuestra Lista Chile). Responde las mismas especies que M2 y M3, así que es la comparación directa. M1 con el filtro Chile completo (751 clases) queda como referencia.
- **Métrica principal: top-1.** Top-3 se informa como la métrica del panel de alternativas de la app (ver más abajo).
- **Clase "pocos ejemplos": confirmada**, con el mínimo de 3 grabaciones de entrenamiento. Los resultados se siguen informando también por grupo.
- ***Laterallus spiloptera* y *Megarynchus pitangua* salen de la app** y, por lo tanto, también de todos los conjuntos de evaluación (`FUERA_DE_APP` en el arnés). *L. spiloptera* era evaluable en la prueba completa (3 grabaciones), que ahora queda con 70 especies. *M. pitangua* no tenía grabaciones chilenas de prueba.
- **Clases compartidas en M2 y M3.** Si la cabeza tiene las dos especies del par, las separa (se toma la subclase). Si una no llega al mínimo, sus grabaciones se suman a la otra, que hace de clase madre (`clase_propia` en el arnés). M0 y M1 siguen juntándolas, porque no pueden separarlas.
- **Sin YouTube.** No alcanza el tiempo, así que *Tachyeres pteneres* y las demás especies escasas no tendrán clips de YouTube. Pablo prepara el notebook de datos sintéticos, que corremos nosotros sobre los audios ya descargados para que él no tenga que bajarlos de nuevo. Las proporciones y versiones de M3 las acordó Pablo con el equipo en vivo y vienen en ese notebook.
- **Experimento de fuga:** queda para el final, si sobra tiempo.

Contexto de las propuestas originales (26 nov):
- **Especies fuera del filtro (del notebook 01b).** *Laterallus spiloptera* (6 grabaciones chilenas) y *Megarynchus pitangua* (1) no las espera en Chile ni el filtro de 2.4 ni el de V3.0; probablemente son divagantes o identificaciones dudosas.
- **Clases compartidas en BirdNET (del notebook 01b).** Hay 5 pares que XC separa y BirdNET trata como una sola clase: *Elaenia chilensis*/*albiceps*, *Himantopus melanurus*/*mexicanus*, *Pyrocephalus obscurus*/*rubinus*, *Tyto furcata*/*alba* y, solo en 2.4, *Numenius hudsonicus*/*phaeopus*. La única especie con datos suficientes para que importe es *E. chilensis* (38 grabaciones útiles).

- **Clase "especies con pocos ejemplos".** Incluir como clase las especies que no cumplen el criterio pero tienen **al menos 3 grabaciones de entrenamiento** (mínimo aceptado el 26 nov, `MIN_POCOS_EJEMPLOS`), para que existan en el modelo, y reportar sus resultados aparte para no mezclar su ruido con las métricas principales. Costos: con 1–5 grabaciones el modelo memoriza el individuo y el fondo, no hay validación para fijar su umbral y su resultado en prueba es casi azar. Con el criterio de trabajo y ese mínimo son **184 especies** (columna `pocos_ejemplos` del inventario): 44 con 3–4 grabaciones de entrenamiento, 51 con 5–9, 57 con 10–19 y 32 con 20 o más que no llegan a los 30 min. Quedan fuera 37 especies con 1–2 grabaciones y 8 sin ninguna. Una especie sin ejemplos no se puede dejar "en blanco" como clase: el modelo nunca la elegiría, así que no aporta. *Tachyeres pteneres* (2 grabaciones) entra recién en M3, cuando se sumen YouTube y los sintéticos.
- **Especies escasas con YouTube + sintéticos (M3).** Para casos como *Tachyeres pteneres*: entrenar con las reales disponibles (sin la excepción, sus 4 grabaciones de XC quedan en prueba, así que solo quedan ~3 de YouTube) y completar con sintéticos. Se exploraron proporciones 1:3 (≈ 9 sintéticos) y 1:9 (≈ 30 en total); el plan original de ablación era 1:1 y 1:2. Ojo con proporciones altas: el modelo puede aprender los artefactos del sintético. Los sintéticos se fabrican **solo** desde grabaciones de entrenamiento, nunca desde prueba, y un video de YouTube no puede estar en entrenamiento y prueba a la vez.
- **Experimento de fuga (si hay tiempo).** Entrenar la misma cabeza con división aleatoria por grabación y con división por grabador; la diferencia de acierto mide la fuga con nuestros propios datos. Por ahora se sigue con la división por grabador.

**Descarga:** 12.999 grabaciones (2.514 chilenas y 10.485 del resto del mundo), 146 horas, **~31 GB**. Se guardan los originales en MP3 o WAV, sin convertir ni borrar.

### 3.5 Los experimentos

*Las cifras de la prueba completa, la prueba "todas" y la validación se recalcularon el 28 nov sin* Laterallus spiloptera *(decisión del equipo, sección 3.4). Las cifras de la prueba no vista no cambiaron, y tampoco cambió ninguna decisión de M0 ni de M1.*

**M0 — La vara más alta: el mejor modelo global, tal como viene.** Perch 2.0 y BirdNET+ V3.0 **sin ajuste, sin filtro de Chile y sin geomodelo**. La idea es comparar nuestro modelo especializado con los mejores modelos globales actuales en su propio terreno: si no los superamos, no tendría sentido compararnos con modelos especializados. **El que salga mejor en la prueba es M0.** Como responden entre más de 11.000 y 14.000 clases, una respuesta que no sea la especie correcta cuenta como error, igual que para los demás modelos. **Hecho el 27 nov** (`notebooks/05_M0_perch2_v3.ipynb`). Sin filtro, V3.0 quedó bajo M1, así que el mismo día se decidió que **M0 = BirdNET+ V3.0.1 con su propio filtro de Chile**: su geomodelo (v3.0.4) con el mismo umbral de 0,03 que dio la lista de 2.4, lo que deja 839 clases. Es el mismo tratamiento que recibe 2.4 en M1. Los generalistas quedan como referencia.

| M0 | Prueba no vista (145 grab., 27 esp.) | Prueba completa (555 grab., 70 esp.) |
|---|---|---|
| **V3.0.1 + filtro Chile propio (M0)** | **top-1 74,5 % · top-3 96,6 % · F1 0,734** | **top-1 76,6 % · top-3 92,4 % · F1 0,790** |
| V3.0.1 + lista Chile de M1 (750 clases) | top-1 74,5 % · F1 0,734 | top-1 76,8 % · F1 0,792 |
| V3.0.1 sin filtro | top-1 73,1 % · top-3 96,6 % · F1 0,729 | top-1 73,7 % · F1 0,770 |
| Perch 2.0 sin filtro (softmax) | top-1 61,4 % · top-3 73,1 % · F1 0,657 | top-1 60,2 % · F1 0,666 |
| *M1: 2.4 + filtro Chile, como referencia* | *top-1 80,7 % · top-3 93,1 % · F1 0,839* | *top-1 78,2 % · top-3 89,2 % · F1 0,800* |

**Lectura.** El filtro le suma a V3.0 solo 1,4 puntos de top-1 en la prueba no vista, mientras que a 2.4 le sumó 6,9. Los errores de V3.0 casi no son especies de otros continentes, sino especies chilenas muy comunes que "atraen" respuestas (chincol, fío-fío, picaflor chico). Hay dos indicios de que muchos de esos errores son aves de fondo:
- En 22 de sus 133 errores de la prueba completa, la respuesta es una especie de fondo que el propio grabador declaró en XC (campo `also`). En M1 son 10 de 124, y muchos grabadores no declaran el fondo.
- V3.0 tiene la especie correcta entre sus tres primeras respuestas más seguido que M1 (top-3 96,6 % frente a 93,1 % en la prueba no vista).

Es decir, V3.0 sí reconoce la especie principal, pero a veces pone primero un ave que canta de fondo. Con la misma lista de especies que M1, el resultado es igual, así que la diferencia está en el modelo y no en el filtro.

**¿Mejora V3.0 con el máximo entre ventanas?** (27 nov) No lo suficiente. La agregación de V3.0 se eligió con la validación chilena (364 grabaciones desde el 28 nov, con su filtro de Chile), con el mismo criterio de siempre:

| Agregación | Validación: top-1 · F1 | Prueba no vista: top-1 · F1 | Prueba completa: top-1 · F1 |
|---|---|---|---|
| Promedio (elegida) | 80,2 % · 0,801 | 74,5 % · 0,734 | 76,6 % · 0,790 |
| Máximo | 82,7 % · 0,798 | 69,0 % · 0,743 | 77,1 % · 0,794 |

El máximo sube el top-1 en validación, pero baja levemente el F1, así que queda el promedio. En la prueba no vista, el máximo hace caer el top-1 en 5,5 puntos, lo que confirma que no era la explicación de la brecha. **M0 se queda con el promedio**, igual que M1, así que los dos se comparan con la misma regla. Ambas filas quedan en `resultados.csv` (columna `agregacion`). Además, la prueba no vista pudo estar en parte en el entrenamiento de V3.0 (corte en enero de 2026), lo que lo favorecería, y aun así queda bajo M1.

**Tres decisiones de método del 27 nov:**
1. **Activación de Perch.** Perch entrega logits de softmax, no multietiqueta: en una sola ventana, miles de clases tienen logit positivo. Con la sigmoide de BirdNET, cientos de clases quedan cerca de 1,0 y gana cualquier especie común europea (top-1 de 32 %). La activación se eligió con la **validación** chilena (364 grabaciones desde el 28 nov: softmax 68,1 % frente a sigmoide 46,2 %), no con la prueba, y quedó como dato propio de cada modelo en el arnés.
2. **El ONNX comunitario de Perch es fiel al oficial.** El notebook `05b_verificacion_perch_tf.ipynb` pasó 20 grabaciones (121 ventanas) por el modelo oficial de Kaggle en TensorFlow 2.21, en un entorno aparte con Python 3.12. Coincidió en el top-1 de todas las ventanas, con diferencia máxima de logits de 0,004 (redondeo de float16) y correlación 1,0.
3. **Especies que un modelo divide.** El chercán es *Troglodytes aedon* en XC, en sentido amplio. V3.0 lo separa en *T. musculus* (Sudamérica) y *T. aedon* (Norteamérica), y su propio geomodelo deja *T. aedon* dentro de Chile (puntaje 0,15). Como la etiqueta de XC no permite distinguir entre ambas, las dos cuentan como acierto (`ACEPTA_TAMBIEN` en el arnés). Es la regla inversa a la de las "especies madre" de 2.4 y el único caso entre las 308 especies. Afecta a 4 grabaciones de la prueba completa.

**M1 — BirdNET 2.4 recortado a Chile.** El modelo original con el filtro de ubicación de Chile, sin entrenar nada. También se informa la versión sin filtro, para mostrar cuánto aporta el filtro. **Hecho el 26 nov** (`notebooks/06_M1_birdnet24_chile.ipynb`): la salida de 2.4 es una capa densa sobre el embedding, así que M1 se calcula aplicando esa capa (leída del `.tflite`) a los embeddings del notebook 03, sin volver a procesar audio (verificado contra el modelo completo). El filtro son las 751 clases que el geomodelo de 2.4 espera en Chile. El "modelo filtrado" (la capa recortada a esas clases, ~3 MB) quedó en `modelos/M1_birdnet24_chile/`.

| M1, BirdNET 2.4 | Prueba no vista (145 grab., 27 esp.) | Prueba completa (555 grab., 70 esp.) |
|---|---|---|
| Sin filtro (6.522 clases) | top-1 73,8 % · F1 0,771 | top-1 71,0 % · F1 0,758 |
| **Filtro Chile (751 clases) = M1** | **top-1 80,7 % · top-3 93,1 % · F1 0,839** | **top-1 78,2 % · top-3 89,2 % · F1 0,800** |
| **Solo especies de la app (233 clases) = modelo a batir** | **top-1 83,4 % · top-3 93,1 % · F1 0,850** | **top-1 80,5 % · top-3 91,9 % · F1 0,801** |

El filtro sube unos 7 puntos el acierto. La última fila responde solo nuestras especies, igual que M2: es la vara directa para nuestra cabeza y, desde el 28 nov, el **modelo a batir** oficial. Las especies más débiles de M1 (F1 ≤ 0,4) son *Podiceps major*, *Cistothorus platensis*, *Asthenes modesta* y *Ardenna creatopus*; las confusiones más repetidas son *Pseudasthenes humicola* → *Asthenes dorbignyi*, *Phrygilus gayi* ↔ *P. patagonicus* y *Troglodytes aedon* → *Cistothorus platensis*.

**M2 — BirdNET 2.4 + cabeza propia con audios reales.** **Decisión del equipo (26 nov): la cabeza la entrenamos nosotros** (sklearn o Keras) sobre los embeddings de 1.024 dimensiones que calcula el notebook 03, leídos con `cargar_conjunto` desde `data/embeddings/birdnet24/`. No se usa el comando `train` de BirdNET-Analyzer, por tres razones: calcula sus propios embeddings desde carpetas de audio, separa la validación al azar sin saber de grabadores y entrega un `.tflite` que habría que convertir para la web. La cabeza solo responde especies chilenas (equivale al modo *Replace*). Tiene dos variantes: **M2-Mundo** y **M2-Chile**. Se hace un barrido corto, siempre medido con nuestra validación por grabador: regresión logística o red con una capa oculta, épocas, *mixup* y sobremuestreo de especies con pocos datos (las opciones que trae BirdNET-Analyzer, replicadas a mano). Cada entrenamiento toma minutos. Las métricas por grabación se calculan juntando las predicciones de sus ventanas (columna `rec`).

**M2 hecho el 28 nov** (`notebooks/07_M2_cabeza_propia.ipynb`), recalculado el mismo día con las decisiones del equipo. Decisiones de método, todas tomadas con la validación chilena:

- **Clases:** cada variante aprende las especies de la Lista Chile con al menos 3 grabaciones de entrenamiento en sus propios datos. Es la clase "pocos ejemplos", que el equipo confirmó el 28 nov. Son 261 especies en M2-Mundo y 133 en M2-Chile. Solo con el criterio de trabajo, M2 cubriría 33 de las 70 especies evaluables. Los resultados se informan también por grupo.
- **Pares que 2.4 junta** (regla del equipo, sección 3.4): solo cambia M2-Chile. *Numenius phaeopus* (2 grabaciones) entra como *N. hudsonicus* y *Tyto alba* (1) como *T. furcata*. M2-Mundo tiene las 10 especies como clase y las separa.
- **La cabeza parte de los pesos de 2.4.** Es una capa softmax cuyos pesos iniciales son las filas de la capa de salida de 2.4 para nuestras especies (las 36 sin clase en 2.4 parten en cero). Se ajusta con Adam y una penalización que la mantiene cerca de 2.4. Una cabeza entrenada desde cero (logística o red de 512) quedó en ~74–79 % de top-1 en la validación, contra ~85 % partiendo de 2.4, y se sobreajusta rápido.
- **Barrido:** probó λ (0,001 / 0,01 / 0,1), épocas (0 a 10), y todas las ventanas o solo las que 2.4 oye con algún ave. Se eligió (corrida del 30 nov, sin XC783602 ni XC881240):
  - M2-Mundo: λ 0,01, solo las ventanas con ave, 7 épocas. Validación: top-1 85,7 %, F1 0,869; el punto de partida era 84,9 % / 0,834.
  - M2-Chile: λ 0,1, todas las ventanas, 2 épocas. Validación: 85,2 % / 0,764; partida 82,4 % / 0,740.

  En cada variante, las mejores configuraciones quedan a menos de 0,005 de F1 entre sí, que es ruido de validación, y la elección cambia con cualquier cambio mínimo de datos. Al sacar *L. spiloptera* de la validación (una grabación), M2-Chile pasó de 73,1 % a 68,3 % en la prueba no vista; al sacar XC783602 del entrenamiento (una grabación de 1.407), volvió a 72,4 %. Al sacar XC881240 (silencio digital, 1 de 8.093 grabaciones de entrenamiento de Chile + mundo), M2-Mundo pasó de λ 0,1 con todas las ventanas (F1 de validación 0,870) a λ 0,01 con ventanas con ave (0,869, que no cambió porque esa grabación no tenía ventanas con ave). En la prueba, la completa bajó de 81,3 % a 80,0 % (7 grabaciones) y la no vista subió de 81,4 % a 82,1 % (1). Se mantiene la regla de no elegir con la prueba.

| Prueba chilena | No vista (145 grab., 27 esp.) | Completa (555 grab., 70 esp.) |
|---|---|---|
| **M1, solo especies de la app (233 clases) = modelo a batir** | top-1 83,4 % · top-3 93,1 % · F1 0,850 | top-1 80,5 % · top-3 91,9 % · F1 0,801 |
| **M2-Mundo** (261 clases) | top-1 82,1 % · top-3 91,0 % · F1 0,868 | top-1 80,0 % · top-3 89,7 % · F1 0,814 |
| **M2-Chile** (133 clases) | top-1 72,4 % · top-3 78,6 % · F1 0,720 (24 sin clase) | top-1 76,4 % · top-3 84,5 % · F1 0,688 (55 sin clase) |
| M1, filtro Chile (751 clases) | top-1 80,7 % · F1 0,839 | top-1 78,2 % · F1 0,800 |
| M0, V3.0 + filtro Chile | top-1 74,5 % · F1 0,734 | top-1 76,6 % · F1 0,790 |

**Lectura.** En top-1, la métrica principal, M2-Mundo empata con el modelo a batir: queda 1,4 puntos abajo en la prueba no vista (2 grabaciones) y 0,5 abajo en la completa (3 grabaciones). En F1 macro lo supera (0,868 frente a 0,850 y 0,814 frente a 0,801), porque acierta mejor las especies menos frecuentes. M2-Chile pierde sobre todo porque no tiene clase para las especies sin grabaciones chilenas de entrenamiento. Por grupo, en la prueba completa:

| Variante | Criterio de trabajo (33 esp., 312 grab.) | Pocos ejemplos (37 esp., 243 grab.) |
|---|---|---|
| M2-Mundo | top-1 81,7 % | top-1 77,8 % |
| M2-Chile | top-1 83,7 % | top-1 67,1 % |

En las especies con datos suficientes, M2-Chile iguala o supera levemente a M2-Mundo (6 grabaciones de diferencia). Con las 133 clases en común también empatan, tanto en la prueba chilena (84,4 % M2-Chile frente a 83,7 % M2-Mundo) como en la del resto del mundo (87,7 % ambos). La señal débil de "acento" regional que se veía el 28 nov (M2-Mundo 3 puntos arriba en la prueba mundial) desapareció al cambiar la configuración elegida, así que no hay evidencia de acento. M2-Chile necesita más datos en las especies escasas, no en las que ya tiene.

**M3 — M2-Chile + datos ficticios creados por nosotros.** Responde la pregunta central del equipo: *¿los datos chilenos más datos sintéticos alcanzan o superan a los datos mundiales?* El audio sintético se genera por versiones:
- v1: recortes chilenos mezclados con ruido de fondo (viento, agua, ciudad, otras aves) a distintos niveles de señal/ruido.
- v2: cambios leves de tono (±1 semitono), velocidad (±10 %) y ecualización.
- v3 (después de la presentación): mezclas de dos especies, cantos generados, etc.

**Sintéticos generados el 28 nov** (notebook 08 de Pablo, corrido en el equipo de Nicolás; detalle en [datos_sinteticos.md](datos_sinteticos.md)):
- grupo A: 3.559 archivos para las 133 clases de M2-Chile, a 1:3, con 1:1 y 1:2 como subconjuntos;
- grupo B: 144 archivos a 1:9 para 11 especies evaluables con 1–2 grabaciones chilenas, que forman la variante M3+.

Falta la escucha de control antes de entrenar M3. Los audios sintéticos pasan por el mismo cálculo de embeddings del notebook 03 y se suman como filas extra de entrenamiento. Si sobra tiempo se corre también M3-Mundo. El material sintético **solo entra en entrenamiento**, se registra la proporción real:sintético (1:1 y 1:2), y M3 gana solo si mejora en la prueba real.

**M3 hecho el 28 nov** (`notebooks/09_M3_sinteticos.ipynb`). Usa el mismo método que M2-Chile, más los sintéticos del notebook 08. La proporción real:sintético y la configuración se eligieron juntas con la validación chilena. Las cifras son de la corrida del 29 nov: sin los 25 sintéticos descartados (20 en la escucha y 5 cuyo canto salía de XC783602; quedan 3.678) y sin XC783602 en el entrenamiento. Hay dos variantes:
- **M3:** las 133 clases de M2-Chile más los sintéticos del grupo A. Se eligió 1:3, con λ 0,1, todas las ventanas y 3 épocas.
- **M3+:** suma las 11 especies del grupo B, con sus 1 o 2 grabaciones reales y 9 sintéticos por cada una. Se informa aparte, porque baja el mínimo a 1 grabación por clase.

| Prueba chilena | No vista (145 grab., 27 esp.) | Completa (555 grab., 70 esp.) |
|---|---|---|
| **M1, solo especies de la app = modelo a batir** | top-1 83,4 % · top-3 93,1 % · F1 0,850 | top-1 80,5 % · top-3 91,9 % · F1 0,801 |
| M2-Mundo | top-1 82,1 % · top-3 91,0 % · F1 0,868 | top-1 80,0 % · top-3 89,7 % · F1 0,814 |
| M2-Chile | top-1 72,4 % · top-3 78,6 % · F1 0,720 | top-1 76,4 % · top-3 84,5 % · F1 0,688 |
| **M3** (133 clases, 1:3) | top-1 69,0 % · top-3 79,3 % · F1 0,700 | top-1 75,3 % · top-3 84,0 % · F1 0,688 |
| **M3+** (144 clases) | top-1 81,4 % · top-3 91,7 % · F1 0,832 | top-1 81,3 % · top-3 92,3 % · F1 0,811 |

**Lectura.**
1. **Los sintéticos no mejoran las especies que ya tenían datos.** En la validación, las cuatro proporciones quedan empatadas (F1 entre 0,760 y 0,765; 1:0 en 0,764). En la prueba, M3 queda igual o algo bajo M2-Chile: 69,0 % frente a 72,4 % en la no vista (5 grabaciones) y 75,3 % frente a 76,4 % en la completa. Con las 133 clases en común, M3 tampoco gana: 83,1 % en la prueba chilena (M2-Chile 84,4 %, M2-Mundo 83,7 %) y 84,0 % en la del resto del mundo (87,7 % ambos).
2. **Lo que sube el acierto es dar clase a las especies escasas.** M3+ acierta el 81,2 % de las 48 grabaciones de prueba del grupo B, que antes eran error seguro. En la prueba completa supera al modelo a batir por 0,8 puntos (4 grabaciones) y en la no vista queda 2,1 puntos abajo (3 grabaciones); M2-Mundo queda en 80,0 % y 82,1 %.
3. **Control: casi toda la mejora de M3+ viene de las grabaciones reales del grupo B, no de sus sintéticos.** Se repitió M3+ sin sintéticos de B (1:0) y con 1:3:

| Sintéticos de B | Validación F1 | No vista top-1 | Completa top-1 · F1 | Grupo B top-1 |
|---|---|---|---|---|
| 1:0 (solo reales) | 0,885 | 77,9 % | 81,3 % · 0,816 | 75,0 % |
| 1:3 | 0,883 | 78,6 % | 80,7 % · 0,823 | 81,2 % |
| 1:9 (M3+) | 0,882 | 81,4 % | 81,3 % · 0,811 | 81,2 % |

Los sintéticos suman a lo más unas 2 grabaciones en el grupo B, lo que está dentro del ruido. **Respuesta a la pregunta central:** con estos sintéticos (variantes v1 y v2), los datos chilenos no superan a los mundiales en las mismas especies, pero empatan en la prueba chilena. La mejora real viene de incluir como clase las especies con 1 o 2 grabaciones.

**Cuánto ruido tienen estas cifras.** Cambios mínimos en los datos mueven la configuración elegida en una validación casi empatada, y con ella la prueba. Sacar 20 de 3.703 sintéticos (0,5 %) movió M3+ en 1,4 puntos en ambas pruebas; sacar después una grabación real de entrenamiento lo devolvió 2,1 puntos arriba en la no vista y cambió la configuración de las dos variantes de M2. El 30 nov, sacar XC881240 volvió a cambiar la configuración de M2-Mundo y movió su prueba completa 1,3 puntos. Diferencias de 1 a 2 puntos (5 a 10 grabaciones en la completa, 1 a 3 en la no vista) no deben leerse como victorias: **M1-app, M2-Mundo y M3+ están empatados en top-1**.

**M3-Mundo+ (29–30 nov, propuesta del equipo).** Es M3+ con la base de M2-Mundo. Como esa base entrena con Chile y con el resto del mundo, los grupos y los sintéticos se recalcularon con ese criterio en el notebook 08b; el detalle está en `docs/datos_sinteticos.md`.

- **Clases:** el grupo A Mundo son las 261 clases de M2-Mundo, cada una con al menos 3 grabaciones de entrenamiento entre Chile y mundo. El grupo B Mundo son 36 especies de la Lista Chile con 1 o 2, de las cuales solo *Nothoprocta perdicaria* es evaluable. M3-Mundo+ tiene así 297 clases y cubre las 70 especies evaluables.
- **Sintéticos:** se usaron los criterios de M3+ (A 1:3, B 1:9, tope de 200). Se usan 14.557: 3.583 reutilizados del 08 y 10.974 nuevos, con canto de Chile o del mundo y fondo chileno; los 17 descartados de la escucha del 30 nov quedan fuera.
- **Selección:** la validación chilena eligió λ 0,1, todas las ventanas y 2 épocas.
- **Dónde quedó:** notebook `09b_M3_mundo_sinteticos.ipynb`, carpeta `modelos/M3_mundo/` y M3 `mundo_mas` en `resultados.csv`.
- **Cifras:** son de la corrida del 30 nov, sin XC783602 ni XC881240 y sin los descartes.

| Prueba chilena (top-1 · F1) | Clases | Validación | No vista (145 grab.) | Completa (555 grab.) | Grupo B de M3+ (completa, 48 grab.) |
|---|---|---|---|---|---|
| M1-app (modelo a batir) | 233 | — | **83,4 %** · 0,850 | 80,5 % · 0,801 | — |
| M2-Mundo | 261 | 85,7 % · 0,869 | 82,1 % · 0,868 | 80,0 % · 0,814 | 68,8 % |
| M3+ | 144 | — | 81,4 % · 0,832 | **81,3 %** · 0,811 | 81,2 % |
| Control: 297 clases sin sintéticos | 297 | 86,3 % · 0,885 | 80,7 % · 0,848 | 79,6 % · 0,817 | 70,8 % |
| **M3-Mundo+** | 297 | 86,3 % · 0,884 | 79,3 % · 0,846 | 81,1 % · **0,833** | 72,9 % |

**Lectura.**

- **Top-1:** M3-Mundo+ no supera al modelo a batir.
  - En la prueba no vista es el más bajo del grupo de arriba: 115 aciertos, contra 121 de M1-app, 119 de M2-Mundo y 118 de M3+.
  - En la completa queda segundo, con 450 aciertos: 1 menos que M3+, 3 más que M1-app y 6 más que M2-Mundo.
  - Tiene el mejor F1 macro de la completa (0,833) y el mejor top-3 de la no vista (93,8 %).
- **Costo de las clases nuevas:** las 35 clases B nuevas no se evalúan, pero compiten con las demás. Se llevan 7 de los 105 errores de la completa, por ejemplo 4 de *Pseudasthenes humicola* como *Asthenes arequipae*. Es el costo de que la app reconozca 36 especies más con 1 o 2 grabaciones reales.
- **Aporte de los sintéticos:** frente al control sin sintéticos, suman 8 aciertos en la completa y restan 2 en la no vista, lo que está dentro del ruido.
- **Grupo B de M3+:** el aporte es de 1 grabación de 48 (72,9 % contra 70,8 %), menos que los 9,6 puntos que aporta en M3+.
- **Versión descartada:** la versión preliminar del 29 nov reutilizaba los sintéticos chilenos y tenía solo 262 clases (M2-Mundo + *N. perdicaria*). Llegaba a 83,4 % / 82,0 % precisamente porque no sumaba esas 35 clases.
- **Conclusión:** M1-app, M2-Mundo, M3+ y M3-Mundo+ quedan empatados en top-1, con diferencias de 2 a 6 grabaciones en la no vista y de 1 a 9 en la completa. M3-Mundo+ es el que cubre más especies.

**Decisión de modelo final (30 nov): M3-Mundo+ es el modelo de la app y M1-app es el modelo base del informe. No se itera más sobre los modelos.**

- **En top-1 ninguno gana.** La comparación pareada, grabación por grabación con McNemar y bootstrap, no encuentra diferencias significativas entre M1-app, M2-Mundo, M3+ y M3-Mundo+. El p más bajo es 0,15: corresponde a M1-app sobre M3-Mundo+ en la no vista, con 9 contra 3 grabaciones discordantes y un IC95 de la diferencia entre 0 y +9 puntos. En la completa, todos los IC95 incluyen el cero.
- **Por eso se decide por los criterios secundarios, y en ellos gana M3-Mundo+:**
  - **Cobertura:** 297 especies. Incluye todas las de M1-app (las 8 que parecen faltar son la misma especie con otro nombre en 2.4, como *Accipiter chilensis* y *A. bicolor*) y suma unas 64 que M1-app nunca puede acertar, entre ellas el cóndor, el picaflor de Arica, el picaflor de Juan Fernández, el pingüino de Humboldt y el ñandú.
  - **F1 macro:** el mejor de la prueba completa, 0,833.
  - **Top-3:** el mejor de la no vista, 93,8 %, que es lo que muestra el panel de alternativas.
  - **Trabajo del equipo:** es el único modelo que usa todo lo que hizo el equipo: la división por grabador, la cabeza propia sobre 2.4 y los sintéticos.
- **Riesgos, que se informan:**
  - 35 clases tienen solo 1 o 2 grabaciones reales y ninguna grabación de prueba.
  - Esas clases atraen 7 de los 105 errores de la completa.
  - En la no vista, la prueba más limpia, M3-Mundo+ queda último del grupo, aunque sin significancia.
  - Se mitigan con el umbral de "no estoy seguro", que se elige en la validación chilena, y con las alternativas en pantalla.
- **Alternativa conservadora:** si se prefiere no depender de los sintéticos, M2-Mundo, con el mejor F1 de la no vista, 0,868, y 261 clases.
- **Lo que queda:**
  - umbral de "no estoy seguro": **hecho** (ver el párrafo siguiente);
  - F1 por especie y matriz de confusión para el informe: **hecho** (notebook `10_metricas_informe.ipynb`, salidas en `modelos/M3_mundo/informe/`);
  - exportar la cabeza a la web.
  
  El experimento de fuga queda como limitación.

**Umbral de "no estoy seguro" (30 nov, notebook `11_umbral_no_seguro.ipynb`).** La app da una respuesta "segura" (especie con foto) solo si la especie más probable supera a la segunda por un **margen de al menos 0,11** en probabilidad (promedio de las ventanas de 3 s). Si no, dice "no estoy seguro" y muestra las 3 más probables. Se eligió en la validación chilena con todas las especies (448 grabaciones, 112 especies) como el corte más bajo con el que al menos 9 de cada 10 respuestas seguras son correctas; desde ese corte la precisión no vuelve a bajar de 0,90. El margen separa aciertos de errores mejor que la probabilidad de la primera (AUC 0,829 contra 0,791). En la validación, 86 % de las grabaciones reciben respuesta segura, con 90,6 % de acierto; en las no seguras, la especie correcta está entre las 3 mostradas en el 71 % de los casos.

En la prueba, sin usarla para decidir: no vista 80,7 % de respuestas seguras con 90,6 % de acierto (11 errores con foto de 145 grabaciones); completa 81,6 % con 90,3 % (44 de 555); con todas las especies, 80,0 % con 88,4 %. Comparado con responder siempre (79,3 % y 81,1 % de top-1), la respuesta con foto pasa a acertar 9 de cada 10 veces a cambio de que 1 de cada 5 grabaciones quede como "no estoy seguro". Para un equilibrio distinto: 85 % de precisión pide margen 0,02 (96 % de cobertura) y 95 % pide 0,37 (65 %). **Limitación:** las 4 grabaciones de prueba de especies sin clase (3 de *Tachyeres pteneres*, 1 de *Thalassarche chrysostoma*) se responden con su especie hermana (*T. patachonicus*, *T. melanophris*) y el umbral no las ataja; el umbral filtra dudas entre clases, no detecta especies que el modelo no conoce. Archivos: `modelos/M3_mundo/umbral.json` (lo lee la app) e `informe/umbral_no_seguro.png` y `umbral_curva.csv`.

**Hallazgo de la escucha: XC783602** (*Theristicus melanopis*, entrenamiento chileno, calidad B). En XC está declarada como *begging call* de un juvenil, no como el graznido típico del adulto, y fue grabada junto a la Carretera Austral. BirdNET 2.4 no le da a la bandurria más de 0,004 en ninguna de sus 14 ventanas; en 6 de ellas la clase más alta es "Engine" (hasta 0,58) y los últimos 15 s están casi en silencio. La calidad A–E de XC la pone quien sube la grabación, así que una "B" no garantiza que el ave se oiga bien. Además de servir de canto para 5 sintéticos de bandurria (90232010, 90232011, 90232012, 90232041, 90232051), sus tramos sin ave sirven de fondo para otros 17 sintéticos, que es un uso correcto. **Decisión (29 nov): se excluye.** Queda anotada en `data/metadata/grabaciones_excluidas.csv`, que leen el arnés (sale del manifiesto al cargarlo), `cargar_conjunto` del notebook 03 y las fuentes del notebook 08; sus 5 sintéticos se descartaron y se volvieron a correr los notebooks 07 y 09. No se excluyen en bloque las grabaciones que BirdNET no reconoce: en el entrenamiento hay 481 de 7.853 (94 chilenas, muchas de calidad A) con puntaje máximo < 0,01 para su especie, y muchas deben ser llamados reales que BirdNET no conoce; sacarlas sesgaría nuestras cabezas hacia lo que BirdNET ya sabe.

**Hallazgo de la escucha del 08b: XC881240** (*Systellura longirostris*, entrenamiento del resto del mundo, Colombia, calidad A). Al escucharla se oye casi silencio, y el archivo lo confirma: es un WAV de 24 bits de 207 s con pico de −118 dBFS, es decir, silencio digital. BirdNET 2.4 no le da más de 0,0002 a ninguna clase en sus 69 ventanas. El archivo pesa lo esperado, así que la descarga no se cortó.

Se revisaron los embeddings de las 12.998 grabaciones y es la única con ventanas de silencio digital. Se excluyó el 30 nov en `grabaciones_excluidas.csv`. Los 102 sintéticos nuevos de ñañarca del 08b, 5 de los cuales usaban su audio, se regeneraron sin ella y se volvieron a correr el 07 y el 09b. No afecta a M0, M1, M2-Chile, M3 ni M3+, porque esos modelos no entrenan con grabaciones del resto del mundo.

**Métricas.** Exactitud top-1 y top-3, F1 macro sobre las especies con ≥ 3 grabaciones de prueba (informada en la prueba no vista y en la completa), F1 por especie, matriz de confusión y porcentaje de "no estoy seguro". Una respuesta fuera de la Lista Chile cuenta como error. La meta original de F1 ≥ 0,80 era para 10–15 especies. Con alcance nacional, la meta realista es **superar claramente a M1 con las especies de la app (el modelo a batir, 28 nov) en top-1, la métrica principal, y ganarle a M0**. Todo se evalúa con el **arnés común** (`notebooks/04_arnes_evaluacion.ipynb`): la unidad es la grabación, y su puntaje por especie es el **promedio de la probabilidad entre sus ventanas** (elegido el 26 nov con la validación chilena de M1, donde le ganó al máximo: top-1 0,822 frente a 0,806). Un acierto exige que el top-1 sea la clase que el modelo usa para la especie (las clases compartidas y las "especies madre" de 2.4 cuentan como acierto; en nuestras cabezas rige la regla de pares del 28 nov, sección 3.4). Cada corrida se anota en `modelos/resultados.csv`.

**Sobre YouTube** (descartado el 28 nov por falta de tiempo; se deja como registro). Sirve para la prueba porque ningún modelo se entrenó con YouTube, pero tiene tres riesgos. Los términos de YouTube no permiten descargar fuera de sus propias herramientas. La identificación de la especie en el video puede estar mal. Y muchos videos traen música o voz encima. Para manejarlo: preferir videos con licencia Creative Commons, verificar la especie con una segunda fuente (por ejemplo, que el canto coincida con Xeno-canto), usar los clips solo para prueba, no redistribuirlos y citar cada video. Sus resultados se informan aparte de los de Xeno-canto.

**La app (decisiones del 28 nov).**
- **Modelo final:** se elige cuando esté M3, con la comparación final contra M1-app.
- **Resultado principal:** la especie más probable, con su foto.
- **Alternativas:** debajo, la 2.ª y la 3.ª especie más probable, solo con su nombre y el texto *"La IA podría cometer errores, tal vez es una de las siguientes"*.
- **Umbral de "no estoy seguro":** se fija con la validación cuando estén los modelos finales.
- **Fotos sin guardar imágenes ni gestionar licencias a mano.** Se propone pedir la foto en línea a la API pública de iNaturalist (`api.inaturalist.org/v1/taxa?q=<nombre científico>`) en el momento de mostrar el resultado. El campo `default_photo` trae:
  - la imagen (`medium_url`, alojada en el bucket de datos abiertos de iNaturalist);
  - su licencia (`license_code`, por ejemplo `cc-by`);
  - el crédito ya redactado (`attribution`).

  La página muestra la foto con ese crédito en letra chica, sin copiar ninguna imagen al repositorio. Wikipedia entrega una foto parecida, pero sin autor ni licencia en la respuesta. Las imágenes de Google no tienen una forma permitida de insertarse; a lo más, un enlace "ver más fotos" que abra la búsqueda. Falta verificarlo en la prueba técnica de la web: que el navegador permita la llamada y que todas las especies de la app tengan foto.

## 4. Roles con 3 integrantes

El equipo quedó en tres personas desde el 19 de noviembre. No se siguió un reparto fijo: cada uno tomó tareas según avanzaba el trabajo.

| Integrante | Lo hecho y lo que le toca |
|---|---|
| Nicolás Torres (líder) | Inventario, descarga y embeddings con BirdNET 2.4 (notebooks 01–03), arnés de evaluación (04), M0, M1 y M2 (05–07), M3 e integración |
| Pablo Rojas | Lista Chile y equivalencias de nombres (notebook 01b), revisión de la división (encontró la fuga por nombres de grabador) y notebook de datos sintéticos para M3 |
| Noemi Calabuig | El resto del cierre: web en GitHub Pages, textos e imágenes de la página, créditos, figuras y PPT |

## 5. Cronograma (24 nov – 3 dic, reiniciado con BirdNET 2.4)

La meta sigue siendo tener todo listo el **martes 1 de diciembre**, con GitHub Pages como último día. El 2 de diciembre queda para resolver problemas y armar el PPT. Es posible ponerse al día porque con BirdNET 2.4 el trabajo pesado (los embeddings) se hace una vez y de noche, y después cada experimento toma minutos. El riesgo principal es la descarga, que tiene un tope fijo de 200 grabaciones de entrenamiento por especie. El notebook 02 baja primero la prueba y Chile y después el mundo, y se puede retomar. Así, si el 26 nov no terminó, M1 y M2-Chile avanzan con lo que ya está y el mundo sigue bajando la noche siguiente, sin mover las fechas.

### Vista general

```mermaid
gantt
    title BirdSonar — 24 nov a 3 dic 2026 (base BirdNET 2.4)
    dateFormat YYYY-MM-DD
    axisFormat %d/%m
    section Datos
    Inventario Chile y mundo, manifiesto (hecho) :done, a0, 2026-11-24, 1d
    Listas, equivalencias taxonómicas, splits    :crit, a1, 2026-11-25, 1d
    Descarga de audios (hecho)                   :done, b1, 2026-11-24, 1d
    Embeddings BirdNET 2.4                       :crit, b4, 2026-11-26, 1d
    Datos sintéticos v1 y v2                     :b3, 2026-11-27, 2d
    section Experimentos
    Prueba rápida de 3 modelos                   :a2, 2026-11-25, 1d
    M0 (Perch 2.0 / V3.0) y M1 (2.4 + Chile)     :c0, 2026-11-26, 1d
    M2-Mundo y M2-Chile                          :c2, 2026-11-27, 1d
    M3 Chile + sintético                         :c3, 2026-11-28, 1d
    Holgura técnica y comparación final          :c4, 2026-11-29, 1d
    section Web
    Prueba técnica en el navegador               :w1, 2026-11-27, 1d
    section Cierre
    Congelar modelo y exportar                   :crit, d1, 2026-11-30, 1d
    Creación de GitHub Pages                     :crit, d2, 2026-12-01, 1d
    section Después del cronograma
    Holgura, PPT y ensayo                        :e1, 2026-12-02, 1d
    Presentación final (7 min)                   :milestone, e2, 2026-12-03, 0d
```

### Día a día

| Fecha | Objetivo del día | Nicolás | Pablo | Noemi | Resultado |
|---|---|---|---|---|---|
| **Mar 24 nov** | Arranque | ✔ Notebook 01: inventario de Chile y del mundo para las 308 especies, división 70/15/15 por grabador, criterios de viabilidad y `manifest_descarga.csv`. Carpetas en `BIRDSONAR_DATA/` (`metadata/`, `audio/`, `embeddings/`, `splits/`); instalar BirdNET-Analyzer | Revisar `inventario_especies.csv` | Instalar Perch 2.0 (Kaggle u ONNX) y BirdNET+ V3.0 (`pip install birdnet`) | Inventario y entornos listos |
| **Mié 25 nov** | Descarga, listas y prueba rápida | Notebook 02: tanda piloto de 20 audios para medir velocidad y después la descarga completa en la noche, a 1 solicitud por segundo como pide la API (originales sin convertir ni borrar; Chile primero). **Hecho (24–25 nov):** 12.999 de 13.002 audios, 31,2 GB, 14,7 h; fallaron 3 de entrenamiento mundo (2 *Falco peregrinus* con error 500 y 1 *Podilymbus podiceps* con 404) | Lista Chile con el filtro de 2.4; **tabla de equivalencias de nombres** XC ↔ BirdNET 2.4 ↔ Perch ↔ V3.0 (hay géneros renombrados, como *Idiopsar*, *Geospizopsis* o *Leucocarbo*); revisar la división 70/15/15 del notebook 01. **Hecho (25 nov, Pablo Rojas, notebook 01b):** lista Chile, equivalencias y revisión de la división, que encontró la fuga por nombres de grabador; ver [lista_chile_equivalencias.md](lista_chile_equivalencias.md) | Prueba rápida de BirdNET 2.4, Perch 2.0 y V3.0 con ~30 grabaciones de prueba: que corran, cuánto tardan, primeros aciertos | **Hito 1:** listas y splits congelados; descarga corriendo |
| **Jue 26 nov** | Embeddings, M0 y M1 | Notebook 03: embeddings de BirdNET 2.4 sobre lo descargado (**listo el 26 nov**: paquete `birdnet` 1.6 con LiteRT en Python 3.14, 1024 dimensiones por ventana de 3 s, un `.npy` por grabación en `BIRDSONAR_DATA/embeddings/birdnet24/` como caché, empaquetados en un `.npz` por especie en `data/embeddings/birdnet24/` (Drive) para compartir y entrenar M2/M3 en cualquier PC; ~115–150 veces el tiempo real, ~1–1,5 h para todo; validado contra `birdnet` con coseno 1,0); **M1:** 2.4 con filtro Chile y sin filtro (**hecho el 26 nov**, notebook 06: top-1 80,7 % en la prueba no vista) | ~~Clips de YouTube para prueba~~ (descartado el 28 nov) | Arnés de evaluación común (**hecho**, notebook 04); **M0:** Perch y V3.0 (**hecho el 27 nov**, notebook 05: M0 = V3.0 con su filtro de Chile, top-1 74,5 % en la prueba no vista frente a 80,7 % de M1; Perch verificado contra TensorFlow en el notebook 05b) | **Hito 2:** tabla M0 vs. M1 |
| **Vie 27 nov** | M2 | **M2-Mundo y M2-Chile** (cabeza propia sobre los embeddings del 03) y barrido corto de opciones | Datos sintéticos **v1** (ruido de fondo) sobre recortes chilenos de train | Prueba técnica web: BirdNET 2.4 en el navegador sacando embeddings, más la cabeza propia | M2 listo y riesgo web despejado |
| **Sáb 28 nov** | M3 | **M3-Chile** con v1 y después v2; ablación 1:1 y 1:2 | Datos sintéticos **v2** (tono, velocidad, ecualización); escuchar y descartar los malos | Métricas por especie, matrices de confusión, umbral "no estoy seguro" | M3 listo |
| **Dom 29 nov** | Holgura técnica | Repetir corridas fallidas; elegir el modelo final | Créditos (IDs de Xeno-canto, licencias, videos) y fotos de referencia con licencia | Tabla final M0–M3 y figuras | **Hito 3:** modelo final elegido |
| **Lun 30 nov** | Cierre del modelo | Congelar y exportar para la web; verificar que la versión web da las mismas predicciones | Textos de la página | Documento de resultados | **Hito 4:** modelo congelado y exportado |
| **Mar 1 dic** | **Creación de GitHub Pages** | Integrar el modelo en la página | Fotos, textos y créditos | Página: subir audio, top-3 con confianza, foto, "no estoy seguro"; publicar y probar en celulares | **Hito 5:** app publicada |
| Mié 2 dic | *Después del cronograma* | Problemas de último momento | PPT | Ensayo de 7 minutos | PPT listo |
| Jue 3 dic | *Presentación final* | | | | |

### Nota técnica sobre GitHub Pages con BirdNET 2.4

**Para entrenar no hay ningún problema con los embeddings:** los calcula el notebook 03 (paquete `birdnet`, vectores de 1.024 dimensiones) y la cabeza propia se entrena sobre ellos. También se puede cargar el modelo Keras con los pesos abiertos (`sammlapp/BirdNET_v2.4` o el *checkpoint* de BirdNET-Analyzer) y ajustar la red completa, aunque eso es más pesado y queda como extensión si sobra tiempo.

El detalle es solo para la **web**. La versión ONNX publicada en Hugging Face (`tphakala/BirdNET-v2.4`) tiene como salida las 6.522 puntuaciones. Los embeddings existen dentro del grafo, pero no están expuestos como salida. Como la cabeza es propia, la página necesita dos piezas: un extractor de embeddings de BirdNET 2.4 en ONNX y nuestra cabeza, que es pequeña (1.024 × n.º de especies pesos, más la capa oculta si la tiene). La cabeza se exporta a ONNX (`skl2onnx` o `tf2onnx`) o incluso como pesos en JSON para multiplicarla en JavaScript. Para el extractor hay dos caminos:
1. **(Preferido)** Abrir el ONNX de Hugging Face y agregar como salida el tensor de embeddings (`onnx.utils.extract_model` o editando el grafo).
2. Cortar el modelo Keras en la capa de embeddings y exportarlo con `tf2onnx`.

En la prueba técnica hay que verificar que el extractor web entregue los mismos embeddings que el notebook 03 (similitud coseno ≈ 1), igual que se validó el 03 contra `birdnet`. El camino que se descartó era convertir el `.tflite` que exporta BirdNET-Analyzer, porque ya no lo usamos.

Cualquiera se ejecuta con onnxruntime-web. Por eso la prueba técnica va el viernes 27 y no el último día. El plan B es una página estática que llama a un Space de Hugging Face con Gradio. **Licencia:** BirdNET 2.4 es CC BY-NC-SA 4.0. La página debe citar a BirdNET, no tener fines comerciales, y nuestro modelo derivado queda bajo la misma licencia.

---

## Fuentes

- Ficha del modelo EfficientNet-B1-BirdSet-XCL: https://huggingface.co/DBD-research-group/EfficientNet-B1-BirdSet-XCL
- Grupo DBD (BirdSet) en Hugging Face: https://huggingface.co/DBD-research-group
- Paper BirdSet (Rauch et al., ICLR 2025): https://arxiv.org/abs/2403.10380
- BirdNET v2.4 en ONNX (Hugging Face): https://huggingface.co/tphakala/BirdNET-v2.4
- BirdNET v2.4 en Keras (Hugging Face): https://huggingface.co/sammlapp/BirdNET_v2.4
- BirdNET-Analyzer, entrenamiento de clasificadores propios: https://birdnet-team.github.io/BirdNET-Analyzer/best-practices/training.html
- BirdNET-Analyzer, repositorio: https://github.com/birdnet-team/BirdNET-Analyzer
- BirdNET+ V3.0, repositorio oficial y documentación del modelo: https://github.com/birdnet-team/birdnet-V3.0-dev
- BirdNET+ V3.0, archivos del modelo en Zenodo: https://zenodo.org/records/24162518
- Geomodelo de BirdNET (copia comunitaria en Hugging Face): https://huggingface.co/sammlapp/BirdNET_GeoModel
- Paper Perch 2.0, "The Bittern Lesson for Bioacoustics" (arXiv 2508.04665): https://arxiv.org/abs/2508.04665
- Perch 2.0 en Google Research: https://research.google/pubs/perch-20-the-bittern-lesson-for-bioacoustics/
- Perch, modelo oficial en Kaggle: https://www.kaggle.com/models/google/bird-vocalization-classifier
- Perch 2.0 en ONNX y TFLite (comunitario): https://huggingface.co/justinchuby/Perch-onnx
- Perch 2.0 sin cabeza, solo embeddings (comunitario): https://huggingface.co/sammlapp/Perch_v2_headless
- BirdNET-Analyzer, modelos (v2.4: backbone tipo EfficientNetB0, embedding de 1.024): https://birdnet-team.github.io/BirdNET-Analyzer/stable/models.html
- Inventario propio de Xeno-canto, Chile y mundo (24 nov 2026): `notebooks/01_inventario_xc.ipynb` → `BIRDSONAR_DATA/metadata\inventario_especies.csv` y `manifest_descarga.csv`
- Criterio de 20 grabaciones y 50 minutos: notebook de la Clase 21 (`Clase 21 - Apoyo en clases/sic_2026_ia_Clase_21.ipynb`) y `metricas_xc_chile.csv`
