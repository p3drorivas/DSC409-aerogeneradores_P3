"""DSC409 · P3 · paso 03 — evaluación de límites (exploratoria, sobre VALIDACIÓN).

No usa la partición de prueba reservada. Reutiliza las secciones 1 a 4 de src/laboratorio_v2.py sin cambios.
Analiza: sensibilidad del umbral de la red 1, ablación con oráculo, perturbaciones controladas y costo de cómputo.
Uso (desde la raíz del repositorio):  python src/limites_P3.py
"""
from pathlib import Path
import time

ORIG = Path(__file__).resolve().parent / "laboratorio_v2.py"
_src = ORIG.read_text(encoding="utf-8")
exec(compile(_src.split("# 5. Experimento")[0], str(ORIG), "exec"))   # secciones 1 a 4, sin cambios

assert HASH == SHA_P2, "La partición no coincide con la huella congelada: no se ejecuta el análisis"

trf = tr[tr.falla == 1]; vaf = va[va.falla == 1]
Xtr, Xva = IMAGENES[tr.id], IMAGENES[va.id]
y_real = va.categoria.to_numpy()
falla_real = va.falla.to_numpy()
tipo_real = np.where(va.tipo.to_numpy() < 0, 0, va.tipo.to_numpy())   # -1 (sin falla) se reemplaza; no se usa donde no hay falla
ahora = lambda: time.strftime("%Y-%m-%d %H:%M")

def f1_ext(final):
    return f1_score(y_real, final, labels=list(range(10)), average="macro", zero_division=0)

def perturbaciones(X, semilla):
    rng = np.random.default_rng(semilla)
    brillo = np.clip(X.astype(np.float32) * 0.6, 0, 255).astype(np.uint8)
    ruido = np.clip(X.astype(np.float32) + rng.normal(0, 15, X.shape), 0, 255).astype(np.uint8)
    desenfoque = np.stack([cv2.GaussianBlur(x, (0, 0), 1.5) for x in X])
    return {"brillo x0.6": brillo, "ruido sigma15": ruido, "desenfoque sigma1.5": desenfoque}

filas, costo = [], []
for s in SEMILLAS:
    r1, _, b1 = entrenar(1, Xtr, tr.falla.to_numpy(), Xva, va.falla.to_numpy(), s)
    r2, _, b2 = entrenar(3, IMAGENES[trf.id], trf.tipo.to_numpy(), IMAGENES[vaf.id], vaf.tipo.to_numpy(), s)
    r3, _, b3 = entrenar(3, IMAGENES[trf.id], trf.gravedad.to_numpy(), IMAGENES[vaf.id], vaf.gravedad.to_numpy(), s)
    ru, _, bu = entrenar(10, Xtr, tr.categoria.to_numpy(), Xva, va.categoria.to_numpy(), s)
    lvq = LVQ1(semilla=s).fit(rasgos(r2, IMAGENES[trf.id]), trf.gravedad.to_numpy())

    def predecir(X, umbral=UMBRAL, p1_real=None, tipo_p=None):
        pr1 = r1.predict(X, verbose=0).ravel()
        p1 = (pr1 >= umbral).astype(int) if p1_real is None else p1_real
        p2 = r2.predict(X, verbose=0).argmax(1) if tipo_p is None else tipo_p
        p3 = r3.predict(X, verbose=0).argmax(1)
        p3l = lvq.predict(rasgos(r2, X))
        c1 = np.where(p1 == 1, 1 + p2 * 3 + p3, 0)
        c3 = np.where(p1 == 1, 1 + p2 * 3 + p3l, 0)
        c2 = ru.predict(X, verbose=0).argmax(1)
        return c1, c3, c2

    def registrar(analisis, variante, c1, c3, c2):
        filas.append(dict(semilla=s, analisis=analisis, variante=variante,
                          C1=f1_ext(c1), C3=f1_ext(c3), C2=f1_ext(c2)))

    # 1. Sensibilidad del umbral de la red 1 (C1 y C3; C2 no usa umbral)
    for u in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
        c1, c3, c2 = predecir(Xva, umbral=u)
        registrar("sensibilidad umbral", f"umbral {u}", c1, c3, c2)

    # 2. Ablación con oráculo (solo C1 y C3; C2 no tiene etapas)
    c1, c3, c2 = predecir(Xva, p1_real=falla_real.astype(int))
    registrar("ablación oráculo", "red 1 oráculo", c1, c3, c2)
    c1, c3, c2 = predecir(Xva, p1_real=falla_real.astype(int), tipo_p=tipo_real)
    registrar("ablación oráculo", "redes 1 y 2 oráculo", c1, c3, c2)

    # 3. Perturbaciones controladas (sobre validación, con los mismos modelos)
    c1, c3, c2 = predecir(Xva)
    registrar("perturbación", "sin perturbar", c1, c3, c2)
    for nombre, Xp in perturbaciones(Xva, s).items():
        c1, c3, c2 = predecir(Xp)
        registrar("perturbación", nombre, c1, c3, c2)

    # 4. Costo de cómputo (parámetros y tiempo de inferencia en validación)
    def tiempo_ms(modelo, X):
        t0 = time.time(); modelo.predict(X, verbose=0); return 1000 * (time.time() - t0) / len(X)
    costo.append(dict(semilla=s, parametros_C1=r1.count_params() + 2 * r2.count_params(),
                      parametros_C2=ru.count_params(),
                      ms_por_recorte_C1=tiempo_ms(r1, Xva) + tiempo_ms(r2, Xva) + tiempo_ms(r3, Xva),
                      ms_por_recorte_C2=tiempo_ms(ru, Xva),
                      min_entrenamiento_C1=b1["minutos"] + b2["minutos"] + b3["minutos"],
                      min_entrenamiento_C2=bu["minutos"]))
    print(f"semilla {s}: análisis de límites listo")
    keras.backend.clear_session()

pd.DataFrame(filas).to_csv(DIR_RES / "limites_validacion_P3.csv", index=False)
pd.DataFrame(costo).to_csv(DIR_RES / "costo_computo_P3.csv", index=False)
print("Exploratorio, sobre validación. No usa la prueba reservada.")
print(pd.DataFrame(filas).groupby(["analisis", "variante"])[["C1", "C3", "C2"]].mean().round(3).to_string())
