"""DSC409 · P3 · paso 02 (opción A) — genera la prueba NUEVA reservada.

Usa el mismo generador de datos sintéticos que P2 (secciones 1 y 2 de laboratorio_v2.py, sin cambios),
con semilla 43 para las fotografías de prueba. Composición como la tabla II del paper:
94 sin falla y 90 con falla (grieta 8/10/13, erosión 13/11/5, impacto 10/11/9 por leve/moderada/grave),
184 recortes de 46 fotografías. Entrenamiento y validación de P2 no cambian.
Escribe resultados/splits_prueba_nueva_P3.csv y resultados/prueba_nueva_P3_imagenes.npy, e imprime sus huellas.
"""
from pathlib import Path
import hashlib
ORIG = Path(__file__).resolve().parent / "laboratorio_v2.py"
exec(compile(ORIG.read_text(encoding="utf-8").split("# 5. Experimento")[0], str(ORIG), "exec"))  # secciones 1 a 4

SEMILLA_PRUEBA_NUEVA = 43
rng_p = np.random.default_rng(SEMILLA_PRUEBA_NUEVA)
conteo = {("grieta", "leve"): 8, ("grieta", "moderada"): 10, ("grieta", "grave"): 13,
          ("erosion", "leve"): 13, ("erosion", "moderada"): 11, ("erosion", "grave"): 5,
          ("impacto", "leve"): 10, ("impacto", "moderada"): 11, ("impacto", "grave"): 9}
etiq = [None] * 94 + [k for k, n in conteo.items() for _ in range(n)]
assert len(etiq) == 184
rng_p.shuffle(etiq)

imgs, filas = [], []
for f in range(46):
    ets = etiq[f * 4:(f + 1) * 4]
    for img, et in zip(foto_simulada(rng_p, ets), ets):
        filas.append({"id": len(imgs), "grupo": f"nueva{f:03d}", "falla": int(et is not None),
                      "tipo": -1 if et is None else TIPOS.index(et[0]),
                      "gravedad": -1 if et is None else GRAVEDADES.index(et[1]),
                      "categoria": 0 if et is None else 1 + TIPOS.index(et[0]) * 3 + GRAVEDADES.index(et[1]),
                      "particion": "prueba"})
        imgs.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
imgs = np.stack(imgs)
prueba = pd.DataFrame(filas)
prueba.to_csv(DIR_RES / "splits_prueba_nueva_P3.csv", index=False)
np.save(DIR_RES / "prueba_nueva_P3_imagenes.npy", imgs)
print("Prueba nueva:", len(prueba), "recortes |", prueba.grupo.nunique(), "fotografías | sin falla:", (prueba.falla == 0).sum())
print(prueba[prueba.falla == 1].groupby(["tipo", "gravedad"]).size())
print("SHA-256 splits_prueba_nueva_P3.csv:", hashlib.sha256((DIR_RES / "splits_prueba_nueva_P3.csv").read_bytes()).hexdigest())
print("SHA-256 prueba_nueva_P3_imagenes.npy:", hashlib.sha256((DIR_RES / "prueba_nueva_P3_imagenes.npy").read_bytes()).hexdigest())
