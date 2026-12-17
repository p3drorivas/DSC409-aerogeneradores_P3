# Protocolo de prueba P3 (congelado antes de la evaluación)

Archivo de configuración: `docs/configuracion_congelada_P3.json`, SHA-256 `73f07b7d36ab382638e76693e74544cb3d969da82da05cdc48ff0d37056b0747`. El notebook v3.0 verifica esta huella antes de entrenar y se detiene si no coincide.

1. **Configuración.** La de la PoC v2.0 de P2 sin cambios: CNN de 32 y 64 filtros 3 × 3, MaxPooling 2 × 2, Dropout 0.3, densa de 64; Adam 0.001, lote 32, 30 épocas máx., parada temprana con paciencia 5 sobre la pérdida de validación (restaurando los mejores pesos), pesos de clase balanceados. Umbral de la red 1: 0.5. LVQ1: 3 prototipos por nivel, 40 épocas, tasa inicial 0.05 decreciente, sobre los 64 rasgos estandarizados de la red 2.
2. **Datos.** 1 200 recortes sintéticos (semilla 42). Partición `data/splits_P2.csv` (844 / 172 / 184), agrupada por fotografía.
3. **Semillas.** 0 a 9, pareadas entre condiciones.
4. **Evaluación.** Cada condición (C1, C2, C3) y semilla se evalúa **una vez** en los 184 recortes de prueba. La validación solo interviene en la parada temprana.
5. **Métrica principal.** F1 macro de extremo a extremo sobre las 10 categorías.
6. **Contraste confirmatorio.** H1: C2 − C1; H2: C3 − C1. t pareada por semilla, bilateral, α = 0.05, IC 95 %, dz. Se rechaza H0 solo si p < 0.05 **y** |ΔF1| ≥ 0.02. Holm se reporta como referencia.
7. **Exploratorio (no cambia la decisión).** Umbral de la red 1 de 0.1 a 0.9; contraste sin la semilla 4; ablación con oráculo (red 1; redes 1 y 2); perturbación de la prueba (brillo × 0.6, ruido gaussiano σ = 15 con semilla 123, desenfoque gaussiano σ = 1.5); cómputo (parámetros, minutos de entrenamiento, ms de inferencia por recorte). Cualquier otro análisis (por ejemplo, excluir semillas con colapso de la red 1) se marca *a posteriori*.
