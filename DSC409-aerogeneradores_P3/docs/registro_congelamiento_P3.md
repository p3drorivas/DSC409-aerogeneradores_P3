# Registro de congelamiento · P3 (paso 01)

**Versión evaluada:** P2 v2.0, sin modificaciones.
**Fecha de congelamiento:** 18 de diciembre de 2026.
**Confirmado por:** Luz María Márquez Agúndez (autora adicional, reproduce el notebook en el paso 04), 18 de diciembre de 2026.
**Estado de la prueba reservada:** no usada (`prueba_usada = false`). Se evalúa una sola vez en el paso 02.

## 1. Archivos congelados (SHA-256)

| # | Archivo | SHA-256 |
|---|---|---|
| 1 | `notebooks/02_laboratorio_v2.0.ipynb` | ea3d1bedf9b0c47aa158d242abed783d2a944180e8fdf4aa96a3f72a4a51b076 |
| 2 | `src/laboratorio_v2.py` | ddcf6caa6d11f3945b50b739793ccc4dff605f430920d4d24aa8bf62d56047d5 |
| 3 | `results/splits_P2.csv` | 712d7574697693a6ecd6d89c24ee2d5b012b0221af278741283dc54770776ebe |
| 4 | `splits/splits_v1.0.csv` (P1) | 13e860378f9cd03eaa8aeae1e298ba6b6426d744be9010cf74baa4cf86a2d995 |
| 5 | `results/entorno_P2.json` | de82dce1d7d42926503b3366e64ecabb955132cf33e11175bda1babb620e6cc6 |
| 6 | `results/bitacora_P2.csv` | 7eb0ea9f37b9cca7b7818ab9cb872c415185272f2f5104ddc20688ecce76d64f |
| 7 | `results/metricas_por_semilla_P2.csv` | def4a08ad9d533b8a46f9e519ee61cb7410d6006ac876002eb45d37630176a82 |
| 8 | `results/contrastes_P2.csv` | a1a3a874fc9b422241d96a278306512e48469ef6b121a6b0f72af55944b557fb |
| 9 | `results/resumen_P2.csv` | 62bf139328f54226607106da46075d4e27da8da1eee0761916d883c8a9b16bbf |
| 10 | `requirements.txt` | ad3af1db90e68de89f81016bd125f7c56acd2dbfa3e481023e5c070efeecee4e |
| 11 | `data/LEEME_datos.md` | b334bab6106027a4b8a71bcfaf20e87206c8a5830f898332aeca11db38cfd151 |

## 2. Configuración congelada (de `results/entorno_P2.json`)

| Parámetro | Valor |
|---|---|
| Python | 3.13.18 |
| TensorFlow | 2.21.0 (GPU) |
| NumPy | 2.4.6 |
| scikit-learn | 1.6.1 |
| SciPy | 1.16.3 |
| OpenCV | 4.14.0 |
| Semillas de entrenamiento | 0 a 9, pareadas entre condiciones |
| Semilla de datos y partición | 42 |
| Épocas máximas | 30 |
| Paciencia | 5 |
| Tamaño de lote | 32 |
| Tasa de aprendizaje (CNN) | 0.001 |
| Umbral de la red 1 | 0.5 |
| LVQ1 | 3 prototipos por nivel, 40 épocas, tasa inicial 0.05 |

## 3. Condiciones y contrastes (de `docs/registro_cambios.md`)

- C1 cascada (línea base de P1), C2 red única, C3 cascada con LVQ1 en gravedad.
- H1: C2 − C1. H2: C3 − C1. Prueba t pareada por semilla, α = 0.05, IC 95 %, dz; relevante si |ΔF1| ≥ 0.02.

## 4. Reglas de congelamiento

1. Ningún archivo listado en la sección 1 se modifica para P3.
2. Los pendientes de la bitácora (estabilizar la red 1, revisar el umbral, información de tamaño de daño) no se aplican a esta versión. Si el equipo los quiere, se registran en `docs/registro_cambios.md` como versión nueva, con sus propios hashes, antes de evaluar la prueba, y se reportan como análisis exploratorio.
3. La partición de prueba (184 recortes) no se usa para ajustar nada antes del paso 02.

## 5. Decisión para el paso 02

- Base: C1 (cascada, línea base de P1). Propuesta: C3 (cascada con LVQ1 en gravedad, H2). C2 se compara con C1 en H1.
- Registrada en `docs/registro_cambios.md` (entrada 9), 18 de diciembre de 2026.
- Ningún resultado de la prueba reservada se ha obtenido todavía (paso 02 pendiente).
