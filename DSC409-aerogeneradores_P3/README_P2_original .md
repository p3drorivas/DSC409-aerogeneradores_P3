# DSC409 · Detección automatizada de fallas en aerogeneradores con redes neuronales

**Versión actual: P2 · PoC v2.0 — Laboratorio experimental e innovación** (P1 · v1.0 se conserva en el repositorio)

Doctorado en Sistemas Computacionales · Universidad del Sur (UNISUR) · Seminario de Redes Neuronales (DSC409) · Asesor académico: Dr. José Alejandro Concha Iucab

Integrantes (Equipo 01): Jose Eduardo Castillo Morales, Pedro Cruz Rivas, Luz María Marquez Agundez e Ileana Berenice Santiago García.

## Pregunta e hipótesis

¿En qué medida una cascada secuencial de tres redes neuronales (presencia, tipo y gravedad de la falla) modifica el F1 macro de extremo a extremo en el análisis automatizado de imágenes de aerogeneradores, frente a una red neuronal única que asigna directamente la categoría final?

| # | Hipótesis | Contraste | Origen |
|---|---|---|---|
| 1 | H1: el F1 de extremo a extremo de la cascada (C1) difiere del de la red única (C2) | C2 − C1 | P1 |
| 2 | H2: el F1 de extremo a extremo de la cascada con LVQ (C3) difiere del de la cascada (C1) | C3 − C1 | P2 (intervención) |

Ambas son bilaterales: prueba t pareada por semilla, α = 0.05, IC 95 %, tamaño del efecto dz; una diferencia es relevante solo si además |ΔF1| ≥ 0.02.

## Condiciones comparadas en P2

| # | Condición | Cómo decide | Modelos que entrena | Pesos ajustables |
|---|---|---|---|---|
| 1 | C1 · Cascada (línea base de P1) | Red 1 (¿falla?) → red 2 (grieta / erosión / impacto) → red 3 (leve / moderada / grave) | 3 CNN por semilla | 3 705 921 + 2 × 3 706 051 |
| 2 | C2 · Red única | Una CNN elige entre las 10 categorías (softmax de 10) | 1 CNN por semilla | 3 706 506 |
| 3 | C3 · Cascada con LVQ | Redes 1 y 2 de C1 → LVQ1 sobre los 64 rasgos de la red 2 | Solo LVQ1 | 576 en la etapa de gravedad |

Todas las CNN tienen la arquitectura de P1: dos bloques convolucionales de 32 y 64 filtros de 3 × 3 con ReLU y MaxPooling de 2 × 2, aplanado, Dropout de 0.3, capa densa de 64 y salida propia. LVQ1 usa 3 prototipos por nivel de gravedad, 40 épocas y una tasa inicial de 0.05 que decrece linealmente.

## Contenido del repositorio

```
DSC409-aerogeneradores/
├── README.md                              Este archivo (v2.0)
├── requirements.txt                       Dependencias
├── data/LEEME_datos.md                    Datos sintéticos y particiones
├── notebooks/
│   ├── 01_linea_base_v1.0.ipynb           P1 · línea base (cascada, 3 semillas)
│   └── 02_laboratorio_v2.0.ipynb          P2 · PoC v2.0 (C1, C2, C3; 10 semillas)
├── src/
│   └── laboratorio_v2.py                  Mismo código del notebook v2.0, como script
├── splits/
│   └── splits_v1.0.csv                    Partición de P1
├── results/
│   ├── splits_P2.csv                      Partición de P2, congelada para P3
│   ├── bitacora_P2.csv                    50 entrenamientos: condición, modelo, semilla, épocas, mejor época y minutos
│   ├── metricas_por_semilla_P2.csv        30 evaluaciones (3 condiciones × 10 semillas)
│   ├── resumen_P2.csv                     Media y desviación estándar por condición (Tabla 4)
│   ├── contrastes_P2.csv                  Prueba t pareada, IC 95 %, dz y relevancia (Tabla 5)
│   ├── comparacion_P2.png                 F1 por semilla y matrices de confusión (Figura 2)
│   ├── entorno_P2.json                    Versiones, semillas, hiperparámetros, huella y prueba_usada = false
│   └── (resultados de P1)                 metricas_por_semilla.csv, resumen_validacion.csv, tabla4_protocolo.txt,
│                                          entorno.json, matriz_y_curvas.png, ejemplos.png, 01_linea_base_v1.0_ejecutado.ipynb
└── docs/
    ├── DSC409_P2_Equipo01.pdf / .docx     Entregable P2 (protocolo v2.0)
    ├── DSC409_P1_Equipo01_Final.pdf / .docx   Entregable P1 (protocolo v1.0)
    ├── matriz_RNA_P2.csv / .md            Matriz comparativa de 9 paradigmas de RNA y criterios de selección (Anexo A)
    ├── bitacora_P2.md                     Bitácora legible con observaciones (Anexo D)
    ├── registro_cambios.md                Registro de cambios del protocolo (Anexo C)
    └── matriz_bibliografica.csv           Matriz bibliográfica de P1
```

## Cómo ejecutar la PoC v2.0 en Google Colab

1. Abre https://colab.research.google.com
2. Ve a **Archivo → Subir notebook** y elige `notebooks/02_laboratorio_v2.0.ipynb`.
3. Ve a **Entorno de ejecución → Cambiar tipo de entorno de ejecución**, elige **T4 GPU** y presiona **Guardar**.
4. Ve a **Entorno de ejecución → Ejecutar todas**.

No hay que subir datos: el notebook genera los mismos recortes que P1 y descarga `results/splits_P2.csv` de este repositorio. Si no puede descargarlo, súbelo a Colab junto al notebook. Si tampoco lo encuentra así, regenera la partición y avisa que la huella no coincide.

| # | Línea en la sección 1 | Para qué | Tiempo aproximado con GPU |
|---|---|---|---|
| 1 | `MODO_DEMO = True` | Demostración en vivo con 1 semilla (sin prueba t) | 1 a 2 minutos |
| 2 | `MODO_DEMO = False` | Resultados de las Tablas 4 y 5 con 10 semillas | 9 a 12 minutos |

Fuera de Colab, desde la raíz del repositorio: `pip install -r requirements.txt` y `python src/laboratorio_v2.py`. Los archivos quedan en `resultados/` y en `resultados_P2.zip`.

### Qué debe verse

1. **Sección 2:** `Recortes: 1200 | sin falla: 600 | con falla: 600 | fotografías: 300` y la tabla de 67, 67 y 66 recortes por tipo y gravedad.
2. **Sección 3:** 844 / 172 / 184 recortes y `Coincide con la huella registrada de P2: True`.
3. **Sección 4:** los parámetros de las tres CNN y `LVQ1: 9 prototipos × 64 rasgos = 576 valores ajustables`.
4. **Sección 5:** una línea por semilla con el F1 de extremo a extremo de C1, C3 y C2, y `Bitácora: 50 registros`.
5. **Sección 6:** la Tabla 4, la Tabla 5 y el análisis exploratorio sin la semilla 4.
6. **Secciones 7 y 8:** la Figura 2, el tiempo total y la descarga de `resultados_P2.zip`.

Al importar TensorFlow pueden aparecer avisos (`oneDNN`, `absl`, `cuda`); son informativos. En GPU algunas operaciones no son exactamente deterministas, por lo que una reejecución puede variar un poco respecto de los resultados registrados.

## Resultados registrados de P2 (validación, 10 semillas)

Ejecución del 12 de diciembre de 2026 en Google Colab con GPU: 9.5 minutos en total; 8.6 minutos de entrenamiento en 50 entrenamientos.

**Tabla 4.** Media ± desviación estándar

| # | Métrica | C1 · Cascada | C2 · Red única | C3 · Con LVQ |
|---|---|---|---|---|
| 1 | F1 macro de extremo a extremo (principal) | 0.204 ± 0.060 | 0.150 ± 0.033 | 0.170 ± 0.040 |
| 2 | F1 de presencia de falla | 0.810 ± 0.169 | 0.611 ± 0.166 | 0.810 ± 0.169 |
| 3 | F1 macro de tipo | 0.526 ± 0.201 | 0.454 ± 0.161 | 0.526 ± 0.201 |
| 4 | F1 macro de gravedad | 0.235 ± 0.110 | 0.260 ± 0.082 | 0.137 ± 0.055 |
| 5 | Fallas no detectadas (%) | 32.9 ± 25.3 | 33.7 ± 21.6 | 32.9 ± 25.3 |
| 6 | Minutos por semilla | 0.62 ± 0.10 | 0.20 ± 0.03 | 0.51 ± 0.09 |

**Tabla 5.** Prueba t pareada por semilla (gl = 9)

| # | Contraste | ΔF1 medio | IC 95 % | t | p | dz | Decisión |
|---|---|---|---|---|---|---|---|
| 1 | C2 − C1 | −0.054 | [−0.111, 0.004] | −2.10 | 0.065 | −0.67 | No se rechaza H0 |
| 2 | C3 − C1 | −0.034 | [−0.060, −0.008] | −2.94 | 0.017 | −0.93 | Se rechaza H0₂ (relevante) |

**Lectura:** H1 sigue pendiente para la prueba reservada de P3. H2 se resuelve en contra de la intervención: LVQ1 sobre los rasgos de tipo empeora la etapa de gravedad.

Un análisis exploratorio, declarado a posteriori, repite los contrastes sin la semilla 4, en la que la red 1 no detectó ninguna falla. Da C2 − C1 = −0.072 (p = 0.005) y C3 − C1 = −0.038 (p = 0.015). No sustituye el resultado oficial.

Detalle por semilla en `results/metricas_por_semilla_P2.csv` y bitácora en `docs/bitacora_P2.md`.

## Resultados de P1 (v1.0, 3 semillas, partición `splits_v1.0.csv`)

| # | Métrica | Media ± desviación estándar |
|---|---|---|
| 1 | F1 de la red 1 (presencia de falla) | 0.942 ± 0.025 |
| 2 | F1 macro de la red 2 (tipo) | 0.748 ± 0.032 |
| 3 | F1 macro de la red 3 (gravedad) | 0.247 ± 0.071 |
| 4 | F1 macro de extremo a extremo (principal) | 0.220 ± 0.017 |
| 5 | Fallas no detectadas por la red 1 (%) | 11.4 ± 5.0 |

P1 y P2 usan particiones distintas, por lo que estos valores no se comparan directamente con la C1 de P2.

## Reglas del protocolo v2.0

1. Semilla de los datos y de la partición: 42. Semillas de entrenamiento en P2: 0 a 9, pareadas entre condiciones.
2. La partición de **prueba no se usa en P1 ni en P2** (`prueba_usada = false`); se reserva para P3.
3. `results/splits_P2.csv` queda congelado para P3.
4. Cualquier cambio al protocolo se registra en `docs/registro_cambios.md` (Anexo C) antes de ejecutar.

## Registro de huellas

| # | Archivo | SHA-256 |
|---|---|---|
| 1 | `splits/splits_v1.0.csv` | 13e860378f9cd03eaa8aeae1e298ba6b6426d744be9010cf74baa4cf86a2d995 |
| 2 | `results/splits_P2.csv` | 712d7574697693a6ecd6d89c24ee2d5b012b0221af278741283dc54770776ebe |

## Roles en P2 (semana 2 de la rotación)

| # | Integrante | Rol | Aporte |
|---|---|---|---|
| 1 | Pedro Cruz Rivas | Ingeniería | Implementó la PoC v2.0 (C2, C3 y LVQ1) y ejecutó el experimento |
| 2 | Jose Eduardo Castillo Morales | Validación | Verificó métricas por semilla, contrastes y bitácora |
| 3 | Ileana Berenice Santiago García | Investigación | Elaboró la matriz comparativa, los criterios y la selección del mecanismo |
| 4 | Luz María Marquez Agundez | Validación | Verificó particiones y huella, registró los cambios y redactó la discusión |

## Uso de IA generativa

El código base de los notebooks, incluido el generador de datos sintéticos, se generó con apoyo de un asistente de IA (Claude, de Anthropic) a partir del protocolo del equipo. El equipo lo revisó y ejecutó. Todas las métricas provienen de esa ejecución: la IA no generó resultados experimentales.
