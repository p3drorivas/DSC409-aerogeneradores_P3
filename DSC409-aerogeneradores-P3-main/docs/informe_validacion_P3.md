# Informe de validación P3 · ejecución del equipo (16 dic 2026)

Fuente de todas las cifras: `results/` de este repositorio, generados por `notebooks/03_artefacto_v3.0.ipynb` (ejecutado: `results/03_artefacto_v3.0_ejecutado.ipynb`). Entorno: CPU de 4 núcleos, sin GPU; Python 3.13.18, TensorFlow 2.22.0 (detalle en `results/entorno_P3.json`). Configuración congelada `73f07b7d…`, partición `712d7574…`. Ninguna cifra se escribió a mano.

## 1. Prueba reservada (184 recortes, 10 semillas)

| Métrica | C1 · Cascada | C2 · Red única | C3 · Cascada con LVQ |
|---|---|---|---|
| **F1 macro de extremo a extremo** | **0.166 ± 0.069** | **0.169 ± 0.079** | **0.144 ± 0.055** |
| IC 95 % de la media | [0.117, 0.216] | [0.113, 0.226] | [0.104, 0.183] |
| F1 de presencia | 0.712 ± 0.259 | 0.681 ± 0.211 | 0.712 ± 0.259 |
| F1 macro de tipo | 0.403 ± 0.286 | 0.352 ± 0.168 | 0.403 ± 0.286 |
| F1 macro de gravedad | 0.137 ± 0.100 | 0.219 ± 0.091 | 0.119 ± 0.089 |
| Fallas no detectadas (%) | 46.6 ± 37.1 | 35.6 ± 27.5 | 46.6 ± 37.1 |

`resumen_prueba_P3.csv`, `metricas_por_semilla_P3.csv`.

## 2. Contrastes confirmatorios (t pareada, gl = 9)

| Contraste | ΔF1 | IC 95 % | t | p (Holm) | dz | Semillas mejor / peor / empate | Decisión |
|---|---|---|---|---|---|---|---|
| H1: C2 − C1 | +0.003 | [−0.068, 0.074] | 0.09 | 0.933 (0.933) | 0.03 | 5 / 4 / 1 | No se rechaza H0 |
| H2: C3 − C1 | −0.023 | [−0.042, −0.004] | −2.69 | 0.025 (0.049) | −0.85 | 0 / 7 / 3 | **Se rechaza H0** (p < 0.05 y \|ΔF1\| ≥ 0.02) |

`contrastes_prueba_P3.csv`. **H1 inconclusa. H2: C3 es peor que C1** en la prueba; la diferencia (−0.023) apenas supera el umbral de relevancia de 0.02, y sigue siendo significativa con Holm (0.049).

## 3. Dispersión y fallos

- **Colapso de la red 1** (AUC = 0.500 en prueba) en las semillas **0, 1 y 3**: la cascada archiva todo como «sin falla» (C1 = C3 = 0.068). En las otras 7, AUC de 0.914 a 0.988.
- **Colapso de la red única** en la semilla **1** (todo «sin falla», 0.068) y en la semilla **4** (F1 = 0.009).
- La cascada pierde sobre todo **erosión**: 218 de 290 erosiones archivadas como «sin falla» sumando semillas (75.2 %), frente a 32.6 % de grietas y 33.3 % de impactos.
- Recortes sin falla bien filtrados (suma de semillas): C1 927 de 940; C2 759 de 940.
- Ejemplos: `fig3_fallos_P3.png`. Por semilla: `tabla_por_semilla_P3.csv`, `bitacora_P3.csv` (50 registros).

## 4. Límites (exploratorio; no cambia la decisión)

| Análisis | Variante | C1 | C2 | C3 |
|---|---|---|---|---|
| Ablación | sin oráculo (oficial) | 0.166 | 0.169 | 0.144 |
| Ablación | red 1 oráculo | 0.258 | — | 0.197 |
| Ablación | redes 1 y 2 oráculo | 0.299 | — | 0.248 |
| Perturbación | brillo × 0.6 | 0.170 | 0.180 | 0.152 |
| Perturbación | ruido σ = 15 | 0.158 | 0.162 | 0.137 |
| Perturbación | desenfoque σ = 1.5 | 0.081 | 0.071 | 0.077 |
| Cómputo | parámetros (millones) | 11.1 | 3.7 | 7.4 |
| Cómputo | entrenamiento por semilla (min, CPU) | 1.42 | 0.56 | 1.24 |
| Cómputo | inferencia por recorte (ms, CPU) | 3.3 | 1.2 | 3.8 |

- **Umbral de la red 1** (`umbral_P3.csv`): C1 sube a 0.19-0.20 con umbrales de 0.2 a 0.4, sobre todo porque las semillas colapsadas (salida ≈ 0.49) pasan a marcar todo como falla. La prueba no puede usarse para elegir el umbral.
- **Sensibilidad a las semillas** (`sensibilidad_semillas_P3.csv`): sin la semilla 4 (declarado), H1 +0.025 (p = 0.325) y H2 −0.025 (p = 0.026). Sin las semillas con colapso de la red 1 (a posteriori), H1 −0.033 (p = 0.352) y H2 −0.033 (p = 0.018). La dirección de H2 se mantiene; el signo de H1 depende de qué semillas colapsan.
- Con desenfoque, las fallas no detectadas suben a 70-74 % en las tres condiciones.

Los minutos y milisegundos dependen de la máquina; las cifras de F1 no (ver §6).

## 5. Validación: P2 frente a P3

Mismo código, datos, partición y semillas; otro entorno (P2: Colab GPU, TF 2.21.0; P3: CPU, TF 2.22.0). F1 de extremo a extremo medio en validación: C1 0.204 → 0.170; C2 0.150 → 0.149; C3 0.170 → 0.152. **0 de 30** valores por semilla coinciden a 3 decimales; diferencia absoluta media 0.072 (`validacion_P2_vs_P3.csv`).

## 6. Repetibilidad en el mismo entorno

El notebook se ejecutó **dos veces** completo en este entorno (la primera se descartó solo porque la Fig. 3 rotulaba mal la predicción de C2; ver `registro_reproduccion_P3.md`). Las 5 520 predicciones de prueba, la validación, la ablación, la perturbación y el umbral fueron **idénticos byte a byte**; solo cambiaron los tiempos. En el mismo hardware y versiones, el resultado es determinista; entre GPU y CPU no lo es.

## 7. Qué no se puede concluir

(a) Que la cascada sea mejor o peor que la red única (H1). (b) Que LVQ1 empeore la gravedad en general: solo se observa en estos datos sintéticos y con 10 semillas, y el efecto es apenas mayor que el umbral de relevancia. (c) Que un umbral distinto de 0.5 convenga. (d) Nada sobre imágenes reales de inspección.
