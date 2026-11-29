# División 70/15/15: versión del 24 nov, propuesta de Pablo y versión actual

BirdSonar · Las Cotorras · 26 nov 2026

Este documento compara tres formas de dividir las 12.999 grabaciones en entrenamiento, validación y prueba, y explica por qué recomendamos quedarnos con la **versión actual** del notebook `01_inventario_xc.ipynb`. Las cifras salen de volver a correr la celda de división del notebook 01 con sus distintas opciones, sobre los mismos metadatos guardados y sin consultar la API.

## 1. Las tres versiones

**v1 (24 nov).** Fue la primera división, la que se usó para bajar los audios. Agrupa por grabador usando el texto de `rec` tal como viene de Xeno-canto y reparte por número de grabaciones con una sola semilla para todas las especies.

**Propuesta de Pablo (25 nov).** Al revisar la v1 con el notebook 01b, Pablo encontró que una misma persona escrita de dos formas ("Ignacio Escobar" / "ignacio escobar", espacios al final, `&#039;`) contaba como dos grabadores. Por eso 13 grabadores quedaron en dos conjuntos de la misma especie (61 grabaciones), entre ellas *Zonotrichia capensis* y *Caracara plancus*. Propuso:

1. normalizar el grabador (`rec_norm`) y volver a hacer solo la asignación de conjuntos, sin bajar audios;
2. sacar de "evaluable" las especies sin grabaciones de entrenamiento (*Tachyeres pteneres*, *Thalassarche chrysostoma*);
3. aplicar la regla de "menos de 3 grabadores = solo entrenamiento" en la parte mundial de *Mimus thenca*, *Pyrope pyrope* y *Tachyeres pteneres*.

**Versión actual (26 nov).** Incorpora los puntos 1 y 2 de Pablo y agrega tres decisiones propias:

| Decisión | Qué cambia | Por qué |
|---|---|---|
| Grabador normalizado (`rec_norm`) | Igual que la propuesta de Pablo | Elimina la fuga |
| Selección congelada (`CONGELAR_SELECCION`) | Se reutilizan exactamente las 12.999 grabaciones ya descargadas | No hay que bajar nada nuevo |
| División **por minutos** | Las metas del 15 % se miden en minutos de audio, no en número de grabaciones | El modelo aprende de ventanas de 3 s: una grabación de 5 min pesa 100 veces más que una de 3 s |
| **Semilla por especie** | Cada especie tiene su propio sorteo | Cambiar una especie ya no reordena a todas las demás |
| ~~Excepción *Tachyeres pteneres*~~ | **Descartada (26 nov, tarde).** Todas las especies siguen las mismas reglas; *Tachyeres* queda con sus 4 grabaciones en prueba, sin entrenamiento y fuera de M1–M3 | Una regla para todos |
| Viabilidad sobre el total | El criterio de ≥ 20 grabaciones y ≥ 30 min se mide antes de dividir | No cambia la división, solo qué especies se marcan viables |

El punto 3 de Pablo **no era un error**. Esas grabaciones mundiales son de grabadores que también grabaron la especie en Chile y que allá quedaron en prueba. La regla dice que un grabador conserva su conjunto en Chile y en el mundo. Si se hubieran mandado a entrenamiento, ese grabador quedaría en dos conjuntos, que es justamente la fuga que se quería evitar.

## 2. Resultados

Porcentajes en minutos de audio (entrenamiento / validación / prueba).

| Variante | Chile | Mundo | Prueba Chile (grab.) | Grabadores con fuga | Cambian vs. v1 | Evaluables | Evaluables no vistas | Entren. Chile (min) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| v1 (24 nov) | 68,0 / 9,8 / 22,2 | 73,1 / 12,9 / 13,9 | 510 | **13** | 0 | 54 | 28 | ~1.348 |
| Parche mínimo sobre v1 (solo los 13 grabadores) | 68,0 / 9,8 / 22,2 | 73,2 / 12,9 / 13,9 | 510 | 0 | 14 | — | — | — |
| Propuesta de Pablo (`rec_norm`, semilla global, sin excepción) | 63,4 / 12,9 / 23,6 | 68,8 / 15,8 / 15,4 | 655 | 0 | 5.472 | 72 | 27 | 1.258 |
| **Actual (26 nov, sin excepción)** | **64,0 / 12,2 / 23,8** | **68,8 / 15,7 / 15,4** | **658** | **0** | **5.362** | **71** | **27** | **1.269** |
| Actual, pero por nº de grabaciones | 65,9 / 11,4 / 22,7 | 71,0 / 14,7 / 14,3 | 520 | 0 | 4.994 | 54 | 27 | 1.306 |
| Actual, pero con semilla global | 63,5 / 12,9 / 23,6 | 68,8 / 15,8 / 15,4 | 653 | 0 | 5.474 | 72 | 27 | 1.259 |

*La prueba chilena supera el 15 % en todas las variantes porque las grabaciones no vistas (subidas desde el 1 abr 2025) van siempre a prueba y arrastran a las grabaciones más antiguas de sus mismos grabadores. Es un costo aceptado del diseño.*

Lo que muestra la tabla:

- **Todas las variantes nuevas eliminan la fuga.** La diferencia real entre Pablo y la versión actual es pequeña: ±1 especie evaluable y menos de 1 punto porcentual en cada conjunto.
- **Lo que más pesa es medir por minutos.** Con minutos, la prueba chilena tiene 658 grabaciones y 71 especies evaluables; por número de grabaciones, 520 y 54. El mundo queda más cerca de 70/15/15 (68,8 / 15,7 / 15,4 frente a 73,1 / 12,9 / 13,9 en la v1). A cambio, el entrenamiento chileno baja de ~1.348 a 1.269 minutos (−6 %).
- **La semilla por especie casi no cambia los números**, pero da estabilidad: si mañana se corrige una especie, las otras 300 no se mueven. Se comprobó al quitar la excepción de *Tachyeres*: cambiaron solo sus 2 grabaciones. La semilla de cada especie se deriva de la semilla global (`"42-<especie>"`), así que sigue habiendo una sola semilla que controla todo.

## 3. ¿Por qué cambiaron 5.364 grabaciones de conjunto?

La división es un **sorteo**: dentro de cada especie se barajan los grabadores y se van asignando a prueba y validación hasta acercarse al 15 % de los minutos; el resto va a entrenamiento. El sorteo es reproducible (semilla 42), pero cualquier cambio en lo que se baraja da otro orden y, por lo tanto, otra asignación.

Al normalizar los nombres cambian los grupos que se barajan ("Ignacio Escobar" pasa a ser "ignacio escobar", y en minúsculas el orden alfabético inicial también cambia). A eso se suma que ahora se reparte por minutos y con una semilla por especie. El resultado es un sorteo nuevo para **todas** las especies, no solo para las 16 que tenían nombres duplicados:

- en las especies **sin** nombres duplicados cambiaron 4.276 de 10.556 grabaciones (41 %);
- en las especies **con** nombres duplicados cambiaron 1.088 de 2.443 (45 %).

Cualquier forma de volver a sortear da del orden de 5.000 cambios: la propuesta de Pablo, 5.472; la actual, 5.362. Es lo esperable cuando se repite un sorteo con tres conjuntos, no una señal de error. **Por eso no es un problema:**

1. **Todavía no se entrenó nada con la v1.** Ningún modelo aprendió con esa división, así que nada queda contaminado.
2. **La prueba no se ha mirado.** Volver a sortear sin haber visto resultados es legítimo. Lo que no se puede hacer es volver a sortear *después* de ver resultados para que salgan mejor.
3. **Los embeddings no dependen de la división.** Se calculan por archivo (notebook 03), así que no hay que recalcular nada.
4. **Solo hay que regenerar tablas derivadas:** las salidas del notebook 01b (`lista_chile.csv`, `revision_splits.csv`) y las cifras del plan (510 → 658 grabaciones de prueba, 54 → 71 especies evaluables, 28 → 27 no vistas).

La única alternativa con pocos cambios es el **parche mínimo**: mover solo las grabaciones de los 13 grabadores con fuga a un único conjunto. Cambia 14 grabaciones y elimina la fuga, pero conserva la v1, con su validación chilena baja (9,8 %) y su reparto por número de grabaciones. Además no sale del código del notebook, sino de un arreglo a mano. Solo valdría la pena si ya se hubiera entrenado algo con la v1, y no es el caso.

## 4. Recomendación

**Quedarse con la versión actual** y declararla la división definitiva del proyecto:

- elimina la fuga, igual que la propuesta de Pablo;
- reparte por minutos, que es lo que el modelo consume, y deja el mundo prácticamente en 70/15/15;
- da 71 especies evaluables en la prueba completa y 27 en la no vista;
- se reproduce desde el código, y la semilla por especie la hace estable ante correcciones puntuales.

Los controles del notebook 01b de Pablo quedan como **verificación permanente**: cada vez que se regenere el manifiesto, el control A (fuga de grabador) debe dar 0.

**Regla desde hoy:** la división no se vuelve a sortear, salvo para corregir un error de datos (como la normalización de grabadores). Nunca después de mirar resultados de validación o prueba. Si hubiera que corregir una especie, la semilla por especie asegura que solo esa especie cambie.

## Pendientes que siguen abiertos (de la nota de Pablo)

1. Sacar de la salida de la app a *Laterallus spiloptera* y *Megarynchus pitangua*, que ni el filtro de 2.4 ni el de V3.0 esperan en Chile.
2. Decidir qué hacer en M2/M3 con los 5 pares de especies que BirdNET trata como una sola clase. La única con datos suficientes para que importe es *Elaenia chilensis*.
3. Excluir de las métricas a *Thalassarche chrysostoma* (1 grabación de prueba, sin entrenamiento). Ya figura como no evaluable.
