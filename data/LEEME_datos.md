# Datos

Los datos son **sintéticos** y no se guardan como imágenes: el notebook los regenera con la semilla 42 (1 200 recortes de 128 × 128 px de 300 fotografías simuladas de pala; 600 sin falla y 600 con falla, 200 por tipo: grieta, erosión, impacto; gravedad leve, moderada o grave según el área del daño). No hay datos personales ni confidenciales.

| Archivo | Contenido |
|---|---|
| `splits_P2.csv` | Partición congelada de P2: `id, grupo (fotografía), falla, tipo, gravedad, categoria, particion`. 844 entrenamiento / 172 validación / 184 prueba, agrupada por fotografía. SHA-256 `712d7574697693a6ecd6d89c24ee2d5b012b0221af278741283dc54770776ebe`. Es el `splits_P2.csv` del `resultados_P2.zip` de la corrida de P2 (12 dic 2026, Colab GPU). |
| `referencia_P2/` | Archivos de esa misma corrida de P2 (métricas por semilla en validación, resumen, contrastes, bitácora y entorno), sin cambios. Se usan solo para comparar la validación de P2 con la de P3. |

El notebook se detiene si la huella de `splits_P2.csv` no coincide o si las etiquetas regeneradas (id, grupo, falla, tipo, gravedad, categoría) no son idénticas a las de este archivo.

**Nota de trazabilidad.** La partición de P1 (`splits_v1.0.csv`, SHA-256 `13e86037…6a2d995`) es distinta: la de P2 se regeneró en Colab con otra versión de scikit-learn. El paper P3 congela la de P2 (`712d7574…`), y este artefacto usa esa.
