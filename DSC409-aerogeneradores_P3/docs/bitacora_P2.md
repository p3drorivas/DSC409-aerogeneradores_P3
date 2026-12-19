# Bitácora del experimento · P2 v2.0

Resumen legible de `results/bitacora_P2.csv` (Anexo D del entregable). El archivo CSV es el registro original de la ejecución y no se modifica.

| # | Campo | Valor |
|---|---|---|
| 1 | Fecha de ejecución | 12 de diciembre de 2026, 16:45 a 16:53 |
| 2 | Entorno | Google Colab con GPU; Python 3.13.18, TensorFlow 2.21.0 (`results/entorno_P2.json`) |
| 3 | Notebook | `notebooks/02_laboratorio_v2.0.ipynb` |
| 4 | Registros | 50 entrenamientos (10 semillas × 5 modelos) |
| 5 | Tiempo de entrenamiento | 8.6 min (ejecución completa: 9.5 min) |
| 6 | Partición | `results/splits_P2.csv`, SHA-256 `712d7574697693a6ecd6d89c24ee2d5b012b0221af278741283dc54770776ebe` |
| 7 | Prueba usada | No (`prueba_usada = false`); reservada para P3 |

## Entrenamientos por semilla

Cada celda indica **épocas / mejor época / minutos**. LVQ1 corre 40 épocas fijas y no tiene mejor época; en C3 las redes 1 y 2 se reutilizan de C1.

| Semilla | Red 1 · presencia (C1, C3) | Red 2 · tipo (C1, C3) | Red 3 · gravedad (C1) | Red única (C2) | LVQ1 · gravedad (C3), min |
|---|---|---|---|---|---|
| 0 | 13 / 8 / 0.38 | 13 / 8 / 0.27 | 10 / 5 / 0.16 | 12 / 7 / 0.28 | 0.04 |
| 1 | 11 / 6 / 0.19 | 25 / 20 / 0.22 | 11 / 6 / 0.16 | 13 / 8 / 0.21 | 0.04 |
| 2 | 30 / 29 / 0.34 | 11 / 6 / 0.23 | 8 / 3 / 0.18 | 9 / 4 / 0.18 | 0.04 |
| 3 | 15 / 10 / 0.31 | 15 / 10 / 0.18 | 6 / 1 / 0.14 | 12 / 7 / 0.20 | 0.04 |
| 4 | 6 / 1 / 0.16 | 12 / 7 / 0.16 | 9 / 4 / 0.14 | 15 / 10 / 0.21 | 0.04 |
| 5 | 30 / 26 / 0.35 | 10 / 5 / 0.15 | 8 / 3 / 0.14 | 10 / 5 / 0.18 | 0.04 |
| 6 | 13 / 8 / 0.24 | 13 / 8 / 0.17 | 8 / 3 / 0.14 | 9 / 4 / 0.19 | 0.04 |
| 7 | 30 / 25 / 0.35 | 12 / 7 / 0.15 | 7 / 2 / 0.14 | 10 / 5 / 0.19 | 0.04 |
| 8 | 24 / 19 / 0.31 | 14 / 9 / 0.16 | 7 / 2 / 0.14 | 8 / 3 / 0.17 | 0.04 |
| 9 | 16 / 11 / 0.24 | 13 / 8 / 0.17 | 11 / 6 / 0.16 | 11 / 6 / 0.20 | 0.04 |
| **Media** | 18.8 / 14.3 / 0.29 | 13.8 / 8.8 / 0.19 | 8.5 / 3.5 / 0.15 | 10.9 / 5.9 / 0.20 | 0.04 |

## Observaciones registradas

| # | Observación | Efecto en los resultados |
|---|---|---|
| 1 | Semilla 4: la red 1 alcanzó su mejor pérdida de validación en la época 1 y se detuvo en la 6 | No detectó ninguna falla (100 % no detectadas); C1 y C3 cayeron a F1 = 0.070 |
| 2 | Semillas 1 y 3 (C2): la red única clasificó todos los recortes como alguna falla | 0 % no detectadas, pero F1 de presencia de 0.315 |
| 3 | Semillas 2, 5 y 7: la red 1 llegó al límite de 30 épocas con su mejor época entre la 25 y la 29 | El presupuesto de épocas limitó a la red 1 |
| 4 | Red 3: mejor época promedio 3.5, con paradas entre las épocas 6 y 11 | Deja de mejorar en validación casi de inmediato |
| 5 | Análisis sin la semilla 4 (exploratorio, a posteriori) | C2 − C1 = −0.072 (p = 0.005, dz = −1.27); C3 − C1 = −0.038 (p = 0.015). No sustituye el resultado oficial de 10 semillas |

## Pendientes para P3 (registrar en el Anexo C antes de abrir la prueba)

1. Estabilizar la red 1 (paciencia o criterio de parada).
2. Revisar su umbral como análisis exploratorio declarado.
3. Dar a la etapa de gravedad información sobre el tamaño del daño (rasgos propios o una RBF).
