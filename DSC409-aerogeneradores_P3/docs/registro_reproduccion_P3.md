# Registro de reproducción P3 (paso 04)

Lo llena Pedro Cruz Rivas, integrante **distinto** de quien corrió la ejecución oficial, desde un entorno limpio (sesión nueva de Colab).

## 1. Quién y dónde

| Campo | Ejecución oficial | Reproducción |
|---|---|---|
| Persona | Luz María Márquez Agúndez | Pedro Cruz Rivas |
| Fecha y hora | 19 dic. 2026, 00:29 a 00:39 (hora de Hermosillo; 07:29 a 07:39 UTC) | |
| Entorno (Colab GPU / Colab CPU / local) | Colab GPU T4, versión del entorno de ejecución 2026.10 | |
| GPU (modelo) | NVIDIA T4 | |
| Python / TensorFlow / NumPy / scikit-learn / SciPy / OpenCV | 3.13.16 / 2.21.0 / 2.4.6 / 1.6.1 / 1.16.3 / 4.14.0 | |
| Minutos totales | Paso 02: 9.5; paso 03 y figuras: unos 2 más | |

## 2. Verificación previa

| Huella | Esperada | Obtenida | ¿Coincide? |
|---|---|---|---|
| `results/splits_P2.csv` | 712d7574… | 712d7574… (oficial) | Sí |
| `src/laboratorio_v2.py` | ddcf6caa… | ddcf6caa… (oficial) | Sí |
| `resultados/splits_prueba_nueva_P3.csv` | 1dc96ce0… | 1dc96ce0… (oficial) | Sí |

## 3. Pasos seguidos

1.
2.
3.

## 4. Resultados comparados (F1 macro extremo, media ± DE, 10 semillas)

| Condición | Oficial | Reproducción | ¿Dentro de 1 DE? |
|---|---|---|---|
| C1 | 0.230 ± 0.074 | | |
| C2 | 0.191 ± 0.038 | | |
| C3 | 0.152 ± 0.038 | | |

Decisión H1 (oficial / reproducción): no se rechaza H0 (p = 0.162) / ____ · Decisión H2: se rechaza H0, C3 peor que C1 (p = 0.001) / ____

## 5. Discrepancias y causa probable

- Ejecución oficial: Python 3.13.16 en Colab frente a 3.13.18 en P2 (las demás versiones coinciden).
- Antes de la oficial se lanzó una ejecución en CPU (Colab con "Última" versión del entorno, donde TF 2.21.0 no detecta la GPU), con la misma configuración congelada; la ejecución en GPU se lanzó en paralelo en otra sesión. Se fija como oficial la ejecución en GPU por haber terminado completa y por coincidir con el hardware de P2, no por sus resultados. Estado de la ejecución en CPU: pendiente de registrar.
-

## 6. Criterio (entrada 10 del registro)

Coinciden huellas, recortes, parámetros y los 50 registros de la bitácora; mismas decisiones de H1 y H2; cada media dentro de una DE de la oficial. ¿Se cumple? ____
