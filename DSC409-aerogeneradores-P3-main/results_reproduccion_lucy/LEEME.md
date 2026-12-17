# Reproducción de Lucy (Colab, GPU T4, TensorFlow 2.21.0)

Resultados de la corrida de P3 que ejecutó Lucy en Google Colab, desde un entorno limpio.
Es la única corrida de P3 que usa el paper. La comparación es P3 (esta corrida) contra P2 (zip del 12 dic 2026, Colab GPU, misma partición 712d7574...).

- `comparacion_P2_vs_P3_lucy.csv`: F1 de extremo a extremo en validación, semilla por semilla, P2 contra P3.
- Prueba reservada: `metricas_por_semilla_P3.csv`, `contrastes_prueba_P3.csv`, `resumen_prueba_P3.csv`.
