# Registro de cambios del artefacto

| Versión | Fecha | Cambio |
|---|---|---|
| v1.0 | 11 dic 2026 | Línea base P1: cascada de 3 CNN, solo validación (repo del equipo DSC409-aerogeneradores, hoy vacío). |
| v2.0 | 12 dic 2026 | P2: agrega C2 (red única) y C3 (LVQ1 en la gravedad), 10 semillas, solo validación. Corrida en Colab GPU con partición `712d7574…`. |
| v3.0 | 16 dic 2026 | P3: mismos modelos y entrenamiento que v2.0. Cambios: (a) lee la partición congelada `data/splits_P2.csv` en vez de regenerarla y verifica su huella y las etiquetas; (b) verifica la huella de `docs/configuracion_congelada_P3.json`; (c) evalúa una vez en la prueba reservada; (d) agrega contrastes con Holm, predicciones por recorte, ejemplos de fallo y los análisis exploratorios declarados; (e) recalcula la validación para compararla con P2. |

| v3.0 (enlaces) | 16 dic 2026 | Después de la ejecución del equipo: el notebook clona el repo de Lucecitaxd/DSC409-aerogeneradores-P3 en vez del de p3drorivas, y se agrega el enlace para abrirlo en Colab. No cambia el cálculo ni la configuración. El notebook ejecutado de `results/` conserva la URL anterior. |

## Nota sobre la reconstrucción de v3.0

El paper P3 (borrador del equipo) cita `notebooks/03_artefacto_v3.0.ipynb` (SHA-256 `04c9cc6e…`), una configuración con huella `6f951c16…` y una ejecución oficial de 38 min (C1 0.174, C2 0.190, C3 0.147). Ninguno de esos archivos estaba en el repo del equipo ni en los archivos del proyecto, así que **este v3.0 se reconstruyó** el 16 dic 2026 a partir del notebook v2.0 y del `splits_P2.csv` de P2, con los valores congelados del Anexo A del paper. Por eso sus huellas de notebook y de configuración son otras (la de la partición sí coincide: `712d7574…`). Las cifras de este repo son las de la ejecución de este notebook, no las del borrador.
