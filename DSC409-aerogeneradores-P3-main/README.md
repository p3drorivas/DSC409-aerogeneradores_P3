# DSC409 · P3 · Artefacto reproducible v3.0

**Cascada de tres redes neuronales frente a una red única para clasificar fallas en palas de aerogeneradores: validación en una partición de prueba reservada.**

Equipo 1 · Seminario DSC409 · Doctorado en Sistemas Computacionales, Universidad del Sur · Versión 3.0 (16 dic 2026).

## Qué contiene

| Ruta | Contenido |
|---|---|
| `notebooks/03_artefacto_v3.0.ipynb` | Artefacto v3.0: datos, partición, entrenamiento de C1, C2 y C3, evaluación única en la prueba, contrastes, fallos, límites y trazabilidad |
| `src/artefacto_v3.py` | El mismo código como script (el notebook se genera con `python tools/construir_notebook.py`) |
| `requirements.txt` | Dependencias con las versiones de la ejecución del equipo |
| `data/splits_P2.csv`, `data/LEEME_datos.md` | Partición congelada (844 / 172 / 184) y descripción de los datos sintéticos |
| `data/referencia_P2/` | Resultados de validación de P2 (sin cambios), para comparar |
| `docs/configuracion_congelada_P3.json`, `docs/protocolo_prueba_P3.md` | Configuración y protocolo congelados antes de evaluar |
| `docs/informe_validacion_P3.md` | Informe de validación |
| `docs/registro_reproduccion_P3.md` | Registro de reproducción (Anexo C), con la columna para la reproducción independiente |
| `docs/registro_cambios.md` | Historia v1.0 → v3.0 y nota sobre la reconstrucción |
| `results/` | Carpeta de salida del notebook para la ejecución del equipo (vacía en el repo hasta que el equipo corra) |
| `results_referencia_claude/` | Corrida de prueba hecha por Claude el 16 dic 2026, solo como referencia (ver su `LEEME_referencia.md`) |

## Cómo ejecutarlo

**Local (Linux, macOS o Windows con Python 3.13):**

```bash
git clone https://github.com/Lucecitaxd/DSC409-aerogeneradores-P3
cd DSC409-aerogeneradores-P3
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                       # sin GPU: tensorflow-cpu==2.22.0
cd notebooks
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
  03_artefacto_v3.0.ipynb --output-dir ../results --output 03_artefacto_v3.0_ejecutado.ipynb
```

**Google Colab:** [abrir el notebook en Colab](https://colab.research.google.com/github/Lucecitaxd/DSC409-aerogeneradores-P3/blob/main/notebooks/03_artefacto_v3.0.ipynb) (el repo debe ser público), elegir entorno (CPU o T4 GPU) y *Ejecutar todas*. El notebook clona el repo en `/content` para leer la configuración y la partición. Los resultados quedan en `/content/DSC409-aerogeneradores-P3/results/` (carpeta *Archivos* a la izquierda). Colab usa sus propias versiones de las librerías; quedan anotadas en `entorno_P3.json`.

Tiempo: unos 21 minutos en CPU de 4 núcleos. `MODO_DEMO = True` (primera celda) corre una semilla para una demostración en vivo y guarda en `results_demo/`.

**Qué debe verse.** El notebook se detiene si la huella de la configuración (`73f07b7d…`) o de la partición (`712d7574…`) no coincide, si las etiquetas regeneradas no son las de la partición o si los parámetros de las redes cambian. Al final imprime `entorno_P3.json` con la huella de los píxeles (`9fe8a3be…`) y 50 registros de bitácora. En el mismo entorno el resultado se repite exactamente; en otro hardware cambian los valores por semilla (ver el informe).

## Resultados de referencia (corrida de prueba de Claude, 10 semillas; no son los del equipo)

| | C1 · Cascada | C2 · Red única | C3 · Cascada con LVQ |
|---|---|---|---|
| F1 macro de extremo a extremo | 0.166 ± 0.069 | 0.169 ± 0.079 | 0.144 ± 0.055 |

- **H1** (C2 − C1): +0.003, IC 95 % [−0.068, 0.074], p = 0.933 → no se rechaza H0 (inconclusa).
- **H2** (C3 − C1): −0.023, IC 95 % [−0.042, −0.004], p = 0.025 (Holm 0.049), dz = −0.85 → se rechaza H0: C3 es peor que C1.
- La red 1 colapsó en las semillas 0, 1 y 3; la red única, en las semillas 1 y 4.

Detalle en `docs/informe_validacion_P3.md`. Estas cifras son de la corrida de referencia; la ejecución del equipo y la reproducción independiente se registran en `docs/registro_reproduccion_P3.md`.

## Datos, IA y autoría

Datos **sintéticos** generados por el notebook con semilla fija; sin datos personales. El código de los notebooks v1.0 a v3.0 y esta documentación se generaron con apoyo de un asistente de IA generativa (Claude, de Anthropic) a partir de las especificaciones del equipo; la ejecución del equipo en `results/` se hizo con esa herramienta en un entorno en la nube. El equipo es responsable de revisar el código, los resultados y las conclusiones.
