# Matriz comparativa de paradigmas de RNA · P2 v2.0

Corresponde al Anexo A (matriz y Tabla A2) del entregable P2. Los números entre corchetes remiten a la lista de referencias del entregable. La versión para Excel es `matriz_RNA_P2.csv`.

## Criterios de selección (sección 2.1 del entregable)

| Criterio | Descripción |
|---|---|
| C-a | Resolver una clasificación supervisada con etiquetas conocidas |
| C-b | Sustituir una sola etapa de la cascada sin alterar las demás, para aislar su efecto |
| C-c | Entrenarse con recursos ordinarios |
| C-d | Atender la limitación observada en P1: la red 3 obtuvo F1 = 0.247, por debajo del azar entre tres clases, con unos 3.7 millones de pesos para cerca de 67 ejemplos por combinación de tipo y gravedad |

## Matriz

| # | Paradigma | Principio | Aprendizaje | Aplicación | Ventaja | Restricción | Vínculo con el reto |
|---|---|---|---|---|---|---|---|
| 1 | Perceptrón / MLP [2], [3] | Neuronas con suma ponderada y activación, en capas hacia adelante; el MLP agrega capas ocultas no lineales | Supervisado: regla del perceptrón o retropropagación del error con descenso de gradiente | Clasificación y regresión; base de las CNN para imágenes | Aproxima funciones no lineales complejas; herramientas maduras | Requiere muchos datos etiquetados; puede sobreajustar; poco interpretable | Base de las CNN de C1 y C2 (bloques convolucionales y capa densa) |
| 2 | Recurrente (Elman, LSTM) [5], [6] | Conexiones de realimentación que conservan un estado oculto entre los pasos de una secuencia | Supervisado: retropropagación a través del tiempo [16] | Series de tiempo, voz, texto y video | Modela dependencias temporales y entradas de longitud variable | Desvanecimiento o explosión del gradiente [17]; entrenamiento secuencial lento | No aplica a recortes estáticos; útil para video de dron o datos SCADA |
| 3 | Hopfield [7] | Red totalmente conectada y simétrica cuyos estados descienden hacia mínimos de una función de energía (memoria asociativa) | Regla de Hebb, en un solo paso | Recuperar patrones incompletos o ruidosos; optimización | Recupera patrones a partir de entradas parciales; converge a un estado estable | Capacidad baja (≈ 0.14 N patrones); estados espurios; no es un clasificador | Podría limpiar ruido de recortes; no decide tipo ni gravedad |
| 4 | Kohonen (SOM) [9] | Capa competitiva en una malla que preserva la topología; la ganadora y sus vecinas se acercan a la entrada | No supervisado, competitivo, con vecindad decreciente | Agrupamiento y visualización de datos de alta dimensión | Mapas interpretables; no requiere etiquetas | Hay que etiquetar los nodos después; sensible al tamaño de la malla y a la tasa | Explorar cómo se agrupan los rasgos de las fallas; antecedente de LVQ |
| 5 | Boltzmann [8] | Red estocástica de unidades visibles y ocultas con una función de energía; los estados siguen una distribución de Boltzmann | Generativo, por muestreo y recocido simulado; la variante restringida usa divergencia contrastiva | Modelar distribuciones; preentrenamiento; recomendación | Aprende representaciones generativas de los datos | Entrenamiento lento por muestreo; difícil de escalar a imágenes | Costo superior al presupuesto del reto; no seleccionado |
| 6 | Contrapropagación [10] | Capa de Kohonen (ganadora) seguida de una capa de Grossberg que asigna la salida; actúa como tabla de búsqueda autoprogramada | Híbrido: competitivo no supervisado y supervisado en la capa de salida | Mapeo y clasificación rápida; compresión | Entrenamiento rápido | Precisión limitada por el número de nodos; respuesta escalonada | Candidato secundario para la etapa de gravedad |
| 7 | ART [11] | Compara la entrada con una categoría almacenada; si la semejanza supera el parámetro de vigilancia hay resonancia; si no, crea una categoría | No supervisado e incremental; ARTMAP es la variante supervisada | Reconocimiento en línea; detección de novedad | Aprende sin olvidar (dilema estabilidad-plasticidad) | Sensible a la vigilancia y al orden de presentación | Detectar daños no vistos en datos reales (versiones posteriores) |
| 8 | Cuantización vectorial con aprendizaje (LVQ) [12] | Prototipos etiquetados; la entrada recibe la clase del prototipo más cercano | Supervisado competitivo: el ganador se acerca si acierta y se aleja si falla | Clasificación con pocos datos; reconocimiento de patrones | Pocos parámetros, rápido e interpretable | Depende de la calidad de los rasgos y de la métrica de distancia | Seleccionado: sustituye a la red 3 en C3 |
| 9 | Función de base radial (RBF) [4], [18] | Capa oculta de funciones radiales (gaussianas) centradas en prototipos y salida lineal | Híbrido: centros por agrupamiento y pesos de salida por mínimos cuadrados o gradiente | Aproximación de funciones, clasificación y control | Entrenamiento rápido; respuesta local | El número de centros crece con la dimensión; sensible al ancho | Alternativa para la gravedad en P3, con rasgos de tamaño del daño |

## Aplicación de los criterios (Tabla A2)

| # | Paradigma | Criterios que cumple | Decisión |
|---|---|---|---|
| 1 | Perceptrón / MLP | a, b, c | Ya presente: es la base de las CNN de C1 y C2 |
| 2 | Recurrente (Elman, LSTM) | c | Descartado: los recortes son estáticos, sin secuencia temporal |
| 3 | Hopfield | c | Descartado: memoria asociativa que recupera patrones; no clasifica por niveles |
| 4 | Kohonen (SOM) | b, c | Descartado como intervención: no supervisado; requiere etiquetar los nodos después |
| 5 | Boltzmann | a | Descartado: el entrenamiento por muestreo excede el presupuesto de cómputo |
| 6 | Contrapropagación | a, b, c | Candidato secundario: combina capa de Kohonen y capa de salida; LVQ es más directa |
| 7 | ART | b, c | Descartado para P2: orientado a crear categorías sin supervisión (útil para daños no vistos) |
| 8 | Cuantización vectorial con aprendizaje (LVQ) | a, b, c, d | Seleccionado: clasifica por cercanía a prototipos con muy pocos parámetros |
| 9 | Función de base radial (RBF) | a, b, c | Alternativa para P3: también decide por distancia a centros |

**Resultado:** solo LVQ cumple los cuatro criterios; se implementó como LVQ1 en la condición C3 (9 prototipos × 64 rasgos = 576 valores ajustables).
