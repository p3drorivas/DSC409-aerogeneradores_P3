# Datos del prototipo (P1 v1.0 y P2 v2.0)

Los datos son **sintéticos y declarados**: los notebooks los generan en su sección 2, con semilla 42, por lo que no se descarga nada ni se necesita acceso autorizado. **P2 usa exactamente los mismos 1 200 recortes que P1**: el código del generador es idéntico en ambos notebooks.

| # | Campo | Valor |
|---|---|---|
| 1 | Volumen | 1 200 recortes de 128 x 128 píxeles, de 300 fotografías simuladas (4 recortes por fotografía) |
| 2 | Sin falla | 600 recortes |
| 3 | Con falla | 600 recortes: 200 de grieta, 200 de erosión y 200 de impacto |
| 4 | Gravedad | Proporción del recorte que ocupa el daño: leve 0.5-1.5 %, moderada 2-4 %, grave 5-9 % (67, 67 y 66 por tipo) |
| 5 | Categorías finales | 10: sin falla y las 9 combinaciones de tipo y gravedad |
| 6 | Variaciones | Iluminación, contraste y ruido por fotografía; suciedad en todas las categorías |
| 7 | Licencia | No aplica: datos generados por el equipo |
| 8 | Datos personales | No contiene |

## Particiones

| # | Archivo | Uso | Entrenamiento / validación / prueba | SHA-256 |
|---|---|---|---|---|
| 1 | `splits/splits_v1.0.csv` | P1 | 70 / 15 / 15, agrupada por fotografía | `13e860378f9cd03eaa8aeae1e298ba6b6426d744be9010cf74baa4cf86a2d995` |
| 2 | `results/splits_P2.csv` | P2 y P3 (congelada) | 844 / 172 / 184 recortes; validación con 93 sin falla y 79 con falla | `712d7574697693a6ecd6d89c24ee2d5b012b0221af278741283dc54770776ebe` |

Ambas usan el mismo procedimiento (agrupada por fotografía, estratificada por categoría, semilla 42) y los mismos recortes; difieren en la asignación de 548 recortes, por lo que los resultados de P1 y P2 no se comparan directamente. Ninguna fotografía aparece en más de una partición.

## Conjunto real previsto para versiones posteriores

Imágenes de inspección con dron de la turbina Nordtank (DTU), descritas por Shihavuddin et al. (2019), https://doi.org/10.3390/en12040676. Requerirán anotar tipo y gravedad antes de usarse.
