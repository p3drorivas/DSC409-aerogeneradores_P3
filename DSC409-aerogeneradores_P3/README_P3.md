# DSC409 · P3 · Artefacto reproducible (v3.0)

Base: P2 · PoC v2.0 **sin modificar** (ver `docs/registro_congelamiento_P3.md`). P3 solo agrega scripts que reutilizan las secciones 1 a 4 de `src/laboratorio_v2.py` tal cual.

## Estado de cada paso

| Paso | Qué es | Estado |
|---|---|---|
| 01 | Congelar configuración | Hecho: huellas, versiones, base (C1), propuesta (C3), criterio de reproducción |
| 02 | Validar sobre datos reservados | **Ejecutado** el 19 dic. 2026 (ejecución oficial, Colab 2026.10, GPU T4). Prueba nueva, semilla 43, 184 recortes. Resultados en `resultados_oficiales_P3/` |
| 03 | Evaluar límites | **Ejecutado** en la misma corrida, solo validación: umbral 0.1 a 0.9, ablación con oráculo, perturbaciones y costo. Resultados en `resultados_oficiales_P3/` |
| 04 | Reproducir y auditar | Pendiente. Lo hace Pedro Cruz Rivas en una sesión nueva de Colab, con su propia cuenta. Plantilla: `docs/registro_reproduccion_P3.md` |
| 05 | Comunicar | Paper v3.0 con las cifras de `resultados_oficiales_P3/`. Falta completar el Anexo C con la reproducción |

## Pasos de ejecución en Colab

Todo se corre en Colab. Corrida oficial: Luz María Márquez Agúndez. Reproducción (paso 04): Pedro Cruz Rivas, con el mismo zip y notebook, en otra sesión nueva y con su propia cuenta.

1. Abrir Colab y subir `notebooks/03_artefacto_v3.0.ipynb` (**Archivo → Subir notebook**).
2. Elegir entorno: **Entorno de ejecución → Cambiar tipo de entorno → GPU T4** y, en "Versión del entorno de ejecución", la versión **2026.10** (con "Última", TensorFlow 2.21.0 no detecta la GPU). Si no hay GPU, usar CPU y anotarlo.
3. Subir `DSC409_P3_congelado.zip` a `/content` (panel de archivos, carpeta raíz).
4. Ejecutar la celda de **descompresión**.
5. Ejecutar la celda de **instalación** (versiones de P2).
6. **Entorno de ejecución → Reiniciar sesión**. No volver a ejecutar las dos celdas anteriores.
7. Ejecutar la celda de **verificación**. Deben salir `712d7574…` (partición P2), `ddcf6caa…` (código P2) y `1dc96ce0…` (prueba nueva). Anotar las versiones y la GPU que muestra. Si una huella no coincide, detenerse.
8. Ejecutar la celda del **paso 02** (prueba nueva). Se corre una sola vez.
9. Ejecutar la celda del **paso 03** (límites, solo validación).
10. Ejecutar la celda de **figuras y tablas** (`resultados/paper/`).
11. Ejecutar la celda de **descarga**: baja `resultados_P3.zip`.
12. Llenar `docs/registro_reproduccion_P3.md` (fecha, entorno, GPU, versiones, minutos y huellas) y guardar el notebook ejecutado (**Archivo → Descargar → .ipynb**).

## Dónde quedan los resultados

`src/laboratorio_v2.py` escribe en `resultados/` (su `DIR_RES`), así que todo lo nuevo de P3 queda ahí:

- Paso 02: `metricas_prueba_P3.csv`, `predicciones_prueba_P3.csv`, `contrastes_prueba_P3.csv`, `resumen_prueba_P3.csv`, `bitacora_prueba_P3.csv`, `entorno_prueba_P3.json`
- Paso 03: `limites_validacion_P3.csv`, `costo_computo_P3.csv`
- Paper: `resultados/paper/`
  - Tablas: prueba (media ± DE), contrastes H1 y H2, costo, P3 contra P2 en validación, confusiones más frecuentes
  - Figuras: F1 por semilla (fig. 1), sensibilidad al umbral 0.1 a 0.9 (fig. 2), ablación y perturbaciones (fig. 3), matrices de confusión (fig. 4), ejemplos de fallo de C3 (fig. 5)

`results/` guarda los archivos congelados de P2 y no se modifica. Las cifras del paper se toman solo de `resultados/`.
