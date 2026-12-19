"""DSC409 · P3 · paso 02 (opción A: prueba nueva, entrada 14) — evaluación ÚNICA sobre la partición de prueba reservada (184 recortes).

No modifica src/laboratorio_v2.py. Reutiliza sus secciones 1 a 4 (datos, partición congelada,
modelos y entrenamiento) mediante ejecución del mismo texto, y repite el bucle de la sección 5
con el conjunto de prueba. La parada temprana sigue usando validación, como en P2.
Uso (desde la raíz del repositorio):  python src/prueba_P3.py
Falla si la partición no coincide con la huella congelada o si la prueba ya fue evaluada.
"""
from pathlib import Path
import json, time

ORIG = Path(__file__).resolve().parent / "laboratorio_v2.py"
_src = ORIG.read_text(encoding="utf-8")
exec(compile(_src.split("# 5. Experimento")[0], str(ORIG), "exec"))   # secciones 1 a 4, sin cambios

assert HASH == SHA_P2, "La partición no coincide con la huella congelada de P2/P3: no se evalúa la prueba"
_marca = DIR_RES / "metricas_prueba_P3.csv"
assert not _marca.exists(), "La prueba ya fue evaluada (paso 02 es una sola vez)"

HASH_PRUEBA_NUEVA = "1dc96ce00a3a11c9a2f2a24a4f0f257f10085572d099b1e88705ee142fdf3fe1"   # registrado en docs/registro_cambios.md, entrada 14
PRUEBA = pd.read_csv(DIR_RES / "splits_prueba_nueva_P3.csv")
assert hashlib.sha256((DIR_RES / "splits_prueba_nueva_P3.csv").read_bytes()).hexdigest() == HASH_PRUEBA_NUEVA, "La prueba nueva no coincide con la huella registrada"
assert len(PRUEBA) == 184, len(PRUEBA)
Xte = np.load(DIR_RES / "prueba_nueva_P3_imagenes.npy")
Xtr, Xva = IMAGENES[tr.id], IMAGENES[va.id]   # mismas definiciones que la sección 5 de P2

def evaluar_prueba(final, te):
    real, falla = te.categoria.to_numpy(), te.falla.to_numpy() == 1
    tipo_p = np.where(final > 0, (final - 1) // 3, -1)
    grav_p = np.where(final > 0, (final - 1) % 3, -1)
    return dict(
        f1_presencia=f1_score(falla.astype(int), (final > 0).astype(int), average="macro"),
        f1_tipo=f1_score(te.tipo.to_numpy()[falla], tipo_p[falla], labels=[0, 1, 2], average="macro", zero_division=0),
        f1_gravedad=f1_score(te.gravedad.to_numpy()[falla], grav_p[falla], labels=[0, 1, 2], average="macro", zero_division=0),
        f1_extremo=f1_score(real, final, labels=list(range(10)), average="macro", zero_division=0),
        no_detectadas=100 * np.mean(final[falla] == 0))

trf = tr[tr.falla == 1]; vaf = va[va.falla == 1]
resultados, bitacora, predicciones = [], [], []
ahora = lambda: time.strftime("%Y-%m-%d %H:%M")
OBS_LVQ = "3 prototipos por nivel, 40 épocas; redes 1 y 2 reutilizadas de C1"
t_inicio = time.time()

for s in SEMILLAS:
    r1, h1, b1 = entrenar(1, Xtr, tr.falla.to_numpy(), Xva, va.falla.to_numpy(), s)
    bitacora.append(dict(fecha=ahora(), condicion="C1", modelo="red 1 presencia", semilla=s, **b1))
    r2, h2, b2 = entrenar(3, IMAGENES[trf.id], trf.tipo.to_numpy(), IMAGENES[vaf.id], vaf.tipo.to_numpy(), s)
    bitacora.append(dict(fecha=ahora(), condicion="C1", modelo="red 2 tipo", semilla=s, **b2))
    r3, h3, b3 = entrenar(3, IMAGENES[trf.id], trf.gravedad.to_numpy(), IMAGENES[vaf.id], vaf.gravedad.to_numpy(), s)
    bitacora.append(dict(fecha=ahora(), condicion="C1", modelo="red 3 gravedad", semilla=s, **b3))
    p1 = (r1.predict(Xte, verbose=0).ravel() >= UMBRAL).astype(int)
    p2 = r2.predict(Xte, verbose=0).argmax(1)
    p3 = r3.predict(Xte, verbose=0).argmax(1)
    final = {"C1": np.where(p1 == 1, 1 + p2 * 3 + p3, 0)}

    t0 = time.time()
    lvq = LVQ1(semilla=s).fit(rasgos(r2, IMAGENES[trf.id]), trf.gravedad.to_numpy())
    p3_lvq = lvq.predict(rasgos(r2, Xte))
    min_lvq = (time.time() - t0) / 60
    bitacora.append(dict(fecha=ahora(), condicion="C3", modelo="LVQ1 gravedad", semilla=s,
                         epocas=None, mejor_epoca=None, minutos=min_lvq, observacion=OBS_LVQ))
    final["C3"] = np.where(p1 == 1, 1 + p2 * 3 + p3_lvq, 0)

    ru, hu, bu = entrenar(10, Xtr, tr.categoria.to_numpy(), Xva, va.categoria.to_numpy(), s)
    bitacora.append(dict(fecha=ahora(), condicion="C2", modelo="red única 10 clases", semilla=s, **bu))
    final["C2"] = ru.predict(Xte, verbose=0).argmax(1)

    minutos = {"C1": b1["minutos"] + b2["minutos"] + b3["minutos"],
               "C3": b1["minutos"] + b2["minutos"] + min_lvq, "C2": bu["minutos"]}
    for c in ["C1", "C3", "C2"]:
        resultados.append(dict(condicion=c, semilla=s, **evaluar_prueba(final[c], PRUEBA), minutos=minutos[c]))
        predicciones.append(pd.DataFrame({"semilla": s, "condicion": c, "id": PRUEBA.id.to_numpy(),
                                          "real": PRUEBA.categoria.to_numpy(), "predicha": final[c]}))
    print(f"semilla {s} (prueba): " + " | ".join(f"{r['condicion']} {r['f1_extremo']:.3f}" for r in resultados[-3:]))
    keras.backend.clear_session()

tabla = pd.DataFrame(resultados)
pd.concat(predicciones).to_csv(DIR_RES / "predicciones_prueba_P3.csv", index=False)   # para matriz de confusión y ejemplos de fallo
tabla.to_csv(_marca, index=False)
bit = pd.DataFrame(bitacora)
bit["minutos"] = bit.minutos.round(2)
bit.to_csv(DIR_RES / "bitacora_prueba_P3.csv", index=False)

def contraste_prueba(base, otra):
    piv = tabla.pivot(index="semilla", columns="condicion", values="f1_extremo")
    d = piv[otra] - piv[base]
    t, p = stats.ttest_rel(piv[otra], piv[base])
    n = len(d); se = d.std(ddof=1) / np.sqrt(n); q = stats.t.ppf(0.975, n - 1)
    return dict(comparacion=f"{otra} − {base}", dif_media=d.mean(), ic95_inf=d.mean() - q * se,
                ic95_sup=d.mean() + q * se, t=t, p=p, dz=d.mean() / d.std(ddof=1), relevante=abs(d.mean()) >= DELTA_RELEVANTE)

c1 = contraste_prueba("C1", "C2"); c2 = contraste_prueba("C1", "C3")
p_holm = [c1["p"], c2["p"]]
orden = np.argsort(p_holm); ajus = [0, 0]; acum = 0
for k, i in enumerate(orden):
    acum = max(acum, (2 - k) * p_holm[i]); ajus[i] = min(1.0, acum)
c1["p_holm"], c2["p_holm"] = ajus
pd.DataFrame([c1, c2]).to_csv(DIR_RES / "contrastes_prueba_P3.csv", index=False)

resumen = tabla.groupby("condicion")[["f1_extremo", "f1_presencia", "f1_tipo", "f1_gravedad", "no_detectadas", "minutos"]].agg(["mean", "std"])
resumen.to_csv(DIR_RES / "resumen_prueba_P3.csv")
json.dump(dict(version="P3 · paso 02", prueba_n=len(PRUEBA), sha256_splits=HASH, semillas=SEMILLAS,
               minutos_totales=round((time.time() - t_inicio) / 60, 1), fecha=ahora(),
               prueba_usada=True), open(DIR_RES / "entorno_prueba_P3.json", "w"), indent=2)
print(resumen.round(3).to_string())
print(pd.DataFrame([c1, c2]).round(4).to_string())
