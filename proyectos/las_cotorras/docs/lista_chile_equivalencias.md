# BirdSonar — Lista Chile, equivalencias de nombres y revisión de la división

Pablo Rojas · 25 nov 2026 · tarea del miércoles 25 (Hito 1). Resultados con `inventario_especies.csv` (308 especies) y `manifest_descarga.csv` (13.002 grabaciones) del notebook 01.

## Archivos

- `notebooks/01b_lista_chile_equivalencias.ipynb`: lee `data/metadata/inventario_especies.csv` y `data/metadata/manifest_descarga.csv` (notebook 01), y escribe en `data/metadata/` los archivos `lista_chile.csv`, `equivalencias_nombres.csv`, `revision_splits.csv` y `revision_splits_resumen.txt`.
- `data/referencias/`: el filtro geográfico ya calculado (`geo_chile_v24.csv`, `geo_chile_v3.csv`, `grilla_chile.csv`, `calcular_geo_chile.py`) y las etiquetas de los cuatro modelos: BirdNET 2.4, BirdNET+ V3.0 (taxonomía y modelo acústico) y Perch 2.0. También está `lista_chile_birdnet24.csv`, con las 752 clases que el filtro de 2.4 espera en Chile, sin cruzar con XC.

*Integrado al proyecto el 26 nov. Las cifras de las secciones 1 a 3 no cambiaron al volver a correr el notebook (las equivalencias son idénticas). La sección 4 está actualizada con la división corregida.*

## 1. Lista Chile

Usé el filtro de ubicación de BirdNET 2.4, el mismo que usa BirdNET-Analyzer. Lo evalué en una grilla de 1.669 puntos de Chile (cada 0,25°) más Juan Fernández, Desventuradas, Rapa Nui y Salas y Gómez, en las 48 semanas del año, con el umbral por defecto de 0,03.

**Resultado: 306 de las 308 especies quedan en la lista Chile.** 238 de ellas tienen clase en 2.4 y el filtro las da como presentes. Las otras 68 no tienen clase en 2.4 (ver la sección 2) y se incluyen igual, porque M2 y M3 pueden aprenderlas.

Las 2 que quedan fuera son *Laterallus spiloptera* (6 grabaciones chilenas) y *Megarynchus pitangua* (1). Ni el filtro de 2.4 ni el de V3.0 las esperan en Chile. Probablemente son aves divagantes o identificaciones dudosas en XC. Propongo sacarlas de la salida de la app.

## 2. Cobertura de BirdNET 2.4

68 de las 308 especies no tienen ninguna clase en BirdNET 2.4. Entre ellas están el cóndor, el vari, el colegial, el piquero, el pingüino de Humboldt, el picaflor de Juan Fernández y los cormoranes *Leucocarbo*. Casi todas tienen muy pocos datos: la mediana es de 3 grabaciones útiles, contra 24 de las especies que sí tienen clase.

**Para los experimentos el efecto es casi nulo.** Las 66 especies entrenables con el criterio de trabajo (perspectiva Mundo) tienen clase en 2.4. Con el criterio más permisivo (140 especies), solo falta una, *Oceanites oceanicus*. De las especies evaluables, solo falta *Tachyeres pteneres*.

En mi entrega anterior calculé que faltaba el 18 %. Ese cálculo usaba una lista de prueba con las especies más extendidas según V3.0. Con el inventario real, el problema se concentra en las especies que de todas formas no se van a entrenar.

Otras 4 especies existen en 2.4 solo como la especie de la que se separaron. El tucúquere aparece como *Bubo virginianus*, el peuquito como *Accipiter bicolor*, el zarapito como *Numenius phaeopus* y el canastero de Arequipa como *Asthenes dorbignyi*. Para evaluar M1, la predicción de esa especie madre debería contar como acierto.

## 3. Equivalencias de nombres

XC no está del todo al día con la taxonomía actual. Por ejemplo, usa *Milvago chimango*, *Troglodytes aedon*, *Charadrius modestus* y *Chloephaga melanoptera*. BirdNET 2.4 usa eBird/Clements de 2021, y V3.0 usa eBird/Clements de 2025–2026.

El notebook busca cada especie en este orden:

1. nombre exacto,
2. código eBird (no cambia cuando una especie cambia de género),
3. nombre en inglés,
4. tabla manual.

Resultados con V3.0:

- 288 calzan por nombre exacto.
- 12 calzan por código o por nombre en inglés.
- 5 se resolvieron con la tabla manual.
- El chercán se resolvió con el filtro geográfico: en V3.0 es *Troglodytes musculus*, porque *T. aedon* quedó para la especie de Norteamérica.
- 1 queda sin par: *Leucocarbo atriceps*, que no figura en V3.0. La lechuza americana (*Tyto furcata*) tampoco está en V3.0 y se asignó a mano a *Tyto alba*, igual que en 2.4.

**Modelo acústico de V3.0 y Perch 2.0.** El modelo acústico de V3.0 tiene 300 de las 308 especies. Faltan *Oxyura ferruginea*, *Leucocarbo atriceps*, *Halobaena caerulea*, *Spheniscus humboldti*, *Rhea pennata*, *Pelecanoides magellani*, *Oceanites pincoyae* y *Thalassarche chrysostoma*: ninguna es entrenable ni evaluable. Perch 2.0 tiene 306 de 308; le faltan *Laterallus spiloptera* (que además queda fuera de la lista Chile) y *Thalassarche chrysostoma*.

XC también tiene erratas que se resolvieron por el nombre en inglés: *Sicalis uropigyalis* y *Sylviorthorhynchus desmurii*.

**Clases compartidas.** Hay 5 pares de especies que XC separa, pero que en BirdNET van en una sola clase:

| Especies en XC | Clase en BirdNET | Afecta a |
|---|---|---|
| *Elaenia chilensis* y *E. albiceps* | *Elaenia albiceps* | 2.4 y V3.0 |
| *Himantopus melanurus* y *H. mexicanus* | *Himantopus mexicanus* | 2.4 y V3.0 |
| *Pyrocephalus obscurus* y *P. rubinus* | *Pyrocephalus rubinus* | 2.4 y V3.0 |
| *Numenius hudsonicus* y *N. phaeopus* | *Numenius phaeopus* | solo 2.4 |
| *Tyto furcata* y *T. alba* | *Tyto alba* | 2.4 y V3.0 |

M0 y M1 no pueden distinguir esos pares, así que hay que fusionarlos al evaluar. M2 y M3 sí pueden separarlos. La fiofío chilena (*E. chilensis*, 38 grabaciones útiles) es la única con datos suficientes para que esto importe.

Primero probé una regla que, si una especie casi no aparece en Chile, la reemplazaba por una especie hermana que sí aparece. Esa regla confundía especies distintas: mandaba *Sicalis auriventris* a *S. luteola* y *Systellura decussata* a *S. longirostris*. Ahora la regla exige que las dos sean del mismo género y que la hermana no sea otra especie del inventario.

## 4. Revisión de la división 70/15/15

En la primera versión de la división (v1, 24 nov) Pablo encontró **fuga por nombres de grabador mal normalizados**. El notebook 01 agrupaba a los grabadores por el texto exacto, así que una misma persona escrita de dos formas ("Ignacio Escobar" / "ignacio escobar", espacios al final, `&#039;`) contaba como dos grabadores. Había 18 casos, y por eso 13 especies tenían al mismo grabador en dos conjuntos (61 grabaciones).

**Corregido el 26 nov.** El notebook 01 agrupa ahora por grabador normalizado (`rec_norm`) y rehizo la división sin bajar audios. Además reparte por minutos y usa una semilla por especie. Con el 01b vuelto a correr sobre el manifiesto nuevo:

| Origen | Entrenamiento | Validación | Prueba |
|---|---:|---:|---:|
| Chile, minutos | 64,0 % | 12,2 % | 23,8 % |
| Mundo, minutos | 68,8 % | 15,7 % | 15,4 % |

- **Control A (fuga de grabador): 0 casos.** El control G sigue mostrando los 18 nombres escritos distinto, pero solo es informativo: ahora cuentan como un mismo grabador.
- La prueba chilena tiene 658 grabaciones; 71 especies tienen al menos 3 (antes 54) y 27 tienen al menos 3 en la prueba no vista (antes 28).
- **Control C (no vistas fuera de prueba): 0 casos.**
- **Control E, menos de 3 grabadores (3 casos):** no es un error. En *Mimus thenca*, *Pyrope pyrope* y *Tachyeres pteneres*, esas grabaciones mundiales son de grabadores que también grabaron la especie en Chile, y un grabador conserva su conjunto en ambos orígenes.
- **Control E, sin entrenamiento (2 casos):** *Thalassarche chrysostoma* (1 grabación de prueba) y *Tachyeres pteneres* (4). Las dos figuran como no evaluables. Por eso el resumen del 01b cuenta 72 especies con ≥ 3 en la prueba completa y 28 en la no vista, mientras que las evaluables (que además exigen entrenamiento) son 71 y 27.

La comparación entre la v1, la propuesta de este documento y la versión adoptada está en [division_conjuntos_comparacion.md](division_conjuntos_comparacion.md).

## Pendiente

1. ~~Normalizar `rec` en el notebook 01 y rehacer la división~~ (hecho el 26 nov).
2. Decidir qué hacer con los 5 pares de clases compartidas en M2/M3 y con las 2 especies que quedan fuera del filtro (ver `docs/plan_modelos_y_cronograma.md`).

## Cómo usar `equivalencias_nombres.csv` al evaluar M0 y M1

- Para traducir cada especie de XC a la etiqueta de cada modelo: `v24_label` (BirdNET 2.4), `v3_sci` / `v3_code` (BirdNET+ V3.0) y `perch_label` (Perch 2.0).
- `comparte_clase_2.4` y `comparte_clase_v3`: los 5 pares de especies que el modelo trata como una sola. Se juntan antes de calcular las métricas de M0 y M1.
- `v24_metodo = "especie_madre"` (4 especies): 2.4 solo conoce la especie anterior a la división (por ejemplo, *Bubo magellanicus* aparece como *B. virginianus*). Esa predicción cuenta como acierto.
- `v24_metodo = "no_existe_en_2.4"` (68 especies, casi todas con muy pocos datos): M1 no puede acertarlas. Ninguna de las 66 especies entrenables está en este grupo.

## Fuentes

- BirdNET-Analyzer v1.5.1 (etiquetas y *meta-model* de 2.4): https://github.com/birdnet-team/BirdNET-Analyzer/tree/v1.5.1/birdnet_analyzer/checkpoints/V2.4
- Códigos eBird de las etiquetas de 2.4: https://github.com/birdnet-team/BirdNET-Analyzer/blob/main/birdnet_analyzer/eBird_taxonomy_codes_2024E.json
- Geomodelo y taxonomía de BirdNET+ V3.0 (v3.0.4): https://github.com/birdnet-team/geomodel
- Paquete `birdnet` 1.6.0 (filtro y umbral de 0,03): https://pypi.org/project/birdnet/
- Perch 2.0, etiquetas iNaturalist y conversión a eBird: https://huggingface.co/cgeorgiaw/Perch
