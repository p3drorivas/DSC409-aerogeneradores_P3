"""DSC409 · P2 · PoC v2.0 — versión en script del notebook notebooks/02_laboratorio_v2.0.ipynb.

Mismo código, celda por celda. Uso (desde la raíz del repositorio):
    python src/laboratorio_v2.py
Los resultados quedan en ./resultados/ y en ./resultados_P2.zip.
Para una prueba rápida con 1 semilla, cambia MODO_DEMO a True en la sección 1.
"""
import matplotlib
matplotlib.use("Agg")

# ============================================================================
# 1. Configuración
# ============================================================================
MODO_DEMO = False          # True = demostración rápida (1 semilla) | False = protocolo v2.0 (10 semillas)

import os, json, time, zipfile, hashlib, platform, warnings, logging
from pathlib import Path
warnings.filterwarnings("ignore"); os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd, cv2, matplotlib.pyplot as plt, sklearn, scipy
from scipy import stats
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, confusion_matrix
import tensorflow as tf
from tensorflow import keras
tf.get_logger().setLevel(logging.ERROR)

INICIO = time.time()
SEMILLAS = [0] if MODO_DEMO else list(range(10))                       # cambio 1 del protocolo: de 3 a 10
EPOCAS_MAX, PACIENCIA, LOTE, TASA, UMBRAL, TAM = 30, 5, 32, 1e-3, 0.5, 128   # sin cambios respecto de v1.0
N_FOTOS, POR_FOTO, SEMILLA_DATOS, SEMILLA_PARTICION = 300, 4, 42, 42
LVQ_POR_NIVEL, LVQ_EPOCAS, LVQ_TASA = 3, 40, 0.05                       # cambio 2: C3 con LVQ1
ALFA, DELTA_RELEVANTE = 0.05, 0.02
SHA_P1 = "13e860378f9cd03eaa8aeae1e298ba6b6426d744be9010cf74baa4cf86a2d995"   # splits_v1.0.csv
SHA_P2 = "712d7574697693a6ecd6d89c24ee2d5b012b0221af278741283dc54770776ebe"   # splits_P2.csv (congelado para P3)
URL_SPLITS_P2 = "https://raw.githubusercontent.com/p3drorivas/DSC409-aerogeneradores/main/results/splits_P2.csv"
BASE = Path("/content") if Path("/content").exists() else Path.cwd()
DIR_RES = BASE / "resultados"; DIR_RES.mkdir(exist_ok=True)
print("Modo:", "DEMOSTRACIÓN" if MODO_DEMO else "PROTOCOLO v2.0", "| Semillas:", SEMILLAS,
      "| GPU:", bool(tf.config.list_physical_devices("GPU")))

# ============================================================================
# 2. Datos sintéticos (idénticos a v1.0)
# ============================================================================
import numpy as np, cv2

TIPOS = ["grieta", "erosion", "impacto"]
GRAVEDADES = ["leve", "moderada", "grave"]
RANGOS = {"leve": (0.005, 0.015), "moderada": (0.02, 0.04), "grave": (0.05, 0.09)}   # fracción del recorte

def _mascara_dano(rng, tipo, objetivo, tam, y0, alto):
    """Dibuja el daño creciendo hasta ocupar la fracción objetivo del recorte."""
    cx, cy = rng.uniform(20, tam - 20), rng.uniform(y0 + 8, y0 + alto - 8)
    ang = rng.uniform(0, np.pi)
    semilla = int(rng.integers(1_000_000))
    for escala in np.linspace(0.3, 6.0, 60):
        r = np.random.default_rng(semilla)
        m = np.zeros((tam, tam), np.uint8)
        if tipo == "grieta":                  # trazos finos y ramificados
            for _ in range(2):
                x, y = cx, cy
                for _ in range(int(6 + 6 * escala)):
                    x += np.cos(ang) * 3 + r.normal(0, 1.5); y += np.sin(ang) * 1.5 + r.normal(0, 1.5)
                    cv2.circle(m, (int(x), int(y)), max(1, int(escala * 0.6)), 1, -1)
                ang += np.pi
        elif tipo == "erosion":               # zona irregular de bordes difusos
            for _ in range(10):
                ex, ey = cx + r.normal(0, 3 * escala), cy + r.normal(0, 1.5 * escala)
                cv2.ellipse(m, (int(ex), int(ey)), (int(1 + 2.2 * escala), int(1 + 1.2 * escala)), r.uniform(0, 180), 0, 360, 1, -1)
        else:                                 # impacto: cráter circular con borde oscuro
            cv2.circle(m, (int(cx), int(cy)), int(1 + 2.4 * escala), 1, -1)
        m[:y0 + 2] = 0; m[y0 + alto - 2:] = 0        # el daño queda dentro de la pala
        if m.mean() >= objetivo:
            return m
    return m

def foto_simulada(rng, etiquetas, tam=128):
    """Una fotografía simulada de pala; sus recortes comparten luz, contraste y ruido.
    etiquetas: lista de (tipo, gravedad) o None (sin falla) por recorte."""
    brillo, contraste, ruido = rng.uniform(0.55, 1.15), rng.uniform(0.5, 1.0), rng.uniform(0.0, 0.07)
    cielo = np.array([rng.uniform(120, 170), rng.uniform(160, 210), rng.uniform(200, 245)])
    pala = rng.uniform(175, 215)
    recortes = []
    for et in etiquetas:
        img = np.empty((tam, tam, 3), np.float32); img[:] = cielo
        y0 = int(rng.uniform(0.12, 0.3) * tam); alto = min(int(rng.uniform(0.55, 0.75) * tam), tam - y0 - 2)
        img[y0:y0 + alto] = pala + rng.normal(0, 3, (alto, tam, 1))
        for _ in range(rng.integers(0, 3)):   # suciedad: manchas difusas en cualquier categoría
            capa = np.zeros((tam, tam), np.float32)
            cv2.ellipse(capa, (int(rng.uniform(0, tam)), int(rng.uniform(y0, y0 + alto))),
                        (int(rng.uniform(4, 12)), int(rng.uniform(3, 8))), rng.uniform(0, 180), 0, 360, 1, -1)
            capa = cv2.GaussianBlur(capa, (0, 0), 3)[..., None]
            img = img * (1 - 0.3 * capa) + np.array([115, 125, 140]) * 0.3 * capa
        if et is not None:
            tipo, grav = et
            m = _mascara_dano(rng, tipo, rng.uniform(*RANGOS[grav]), tam, y0, alto).astype(bool)
            if tipo == "grieta":
                img[m] = (55, 55, 60)
            elif tipo == "erosion":
                img[m] = img[m] * 0.75 + rng.normal(0, 18, (m.sum(), 1)) + np.array([10, 5, 0])
            else:
                borde = cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)) - cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8))
                img[m] = (120, 115, 112); img[borde.astype(bool)] = (45, 45, 50)
        media = img.mean()
        img = ((img - media) * contraste + media) * brillo + rng.normal(0, ruido * 255, img.shape)
        recortes.append(np.clip(img, 0, 255).astype(np.uint8)[..., ::-1])   # BGR
    return recortes

CATEGORIAS = ["sin falla"] + [f"{t}-{g}" for t in TIPOS for g in GRAVEDADES]   # 10 categorías finales
rnd = np.random.default_rng(SEMILLA_DATOS)
etiquetas = [None] * 600 + [(t, g) for t in TIPOS for g, n in zip(GRAVEDADES, [67, 67, 66]) for _ in range(n)]   # 200 por tipo
rnd.shuffle(etiquetas)
IMAGENES, filas = [], []
for f in range(N_FOTOS):
    ets = etiquetas[f * POR_FOTO:(f + 1) * POR_FOTO]
    for img, et in zip(foto_simulada(rnd, ets), ets):
        filas.append({"id": len(IMAGENES), "grupo": f"foto{f:03d}", "falla": int(et is not None),
                      "tipo": -1 if et is None else TIPOS.index(et[0]),
                      "gravedad": -1 if et is None else GRAVEDADES.index(et[1]),
                      "categoria": 0 if et is None else 1 + TIPOS.index(et[0]) * 3 + GRAVEDADES.index(et[1])})
        IMAGENES.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
IMAGENES = np.stack(IMAGENES)
indice = pd.DataFrame(filas)
print(f"Recortes: {len(indice)} | sin falla: {(indice.falla == 0).sum()} | con falla: {indice.falla.sum()} | fotografías: {indice.grupo.nunique()}")
print(indice[indice.falla == 1].groupby(["tipo", "gravedad"]).size().unstack().rename(index=dict(enumerate(TIPOS)), columns=dict(enumerate(GRAVEDADES))))

fig, ax = plt.subplots(3, 4, figsize=(11, 8.5))
for i, t in enumerate(TIPOS):
    for j, g in enumerate(GRAVEDADES):
        k = indice[(indice.tipo == i) & (indice.gravedad == j)].id.iloc[0]
        ax[i, j].imshow(IMAGENES[k]); ax[i, j].set_title(f"{t} - {g}"); ax[i, j].axis("off")
    k = indice[indice.falla == 0].id.iloc[i]
    ax[i, 3].imshow(IMAGENES[k]); ax[i, 3].set_title("sin falla"); ax[i, 3].axis("off")
plt.tight_layout(); plt.savefig(DIR_RES / "ejemplos.png", dpi=120); plt.show()

# ============================================================================
# 3. Partición congelada de P2
# ============================================================================
CLAVES = ["id", "grupo", "falla", "tipo", "gravedad", "categoria"]

def buscar_particion_p2():
    for ruta in [BASE / "results" / "splits_P2.csv", BASE.parent / "results" / "splits_P2.csv", BASE / "splits_P2.csv"]:
        if ruta.exists():
            return pd.read_csv(ruta), str(ruta)
    try:
        return pd.read_csv(URL_SPLITS_P2), URL_SPLITS_P2
    except Exception:
        return None, None

congelada, origen = buscar_particion_p2()
if congelada is not None:
    assert (congelada[CLAVES].to_numpy() == indice[CLAVES].to_numpy()).all(), "La partición no corresponde a estos datos"
    indice["particion"] = congelada["particion"].to_numpy()
    print("Partición congelada tomada de:", origen)
else:
    sgkf = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEMILLA_PARTICION)
    pliegue = np.zeros(len(indice), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(indice, indice.categoria, indice.grupo)):
        pliegue[idx] = k
    indice["particion"] = np.select([pliegue < 3, pliegue < 6], ["prueba", "validacion"], "entrenamiento")
    print("No se encontró splits_P2.csv: partición regenerada con el procedimiento de v1.0")
assert indice.groupby("grupo").particion.nunique().max() == 1, "Una fotografía quedó en dos particiones"
indice.to_csv(DIR_RES / "splits_P2.csv", index=False)
HASH = hashlib.sha256((DIR_RES / "splits_P2.csv").read_bytes()).hexdigest()
IGUAL_A_P1 = HASH == SHA_P1
print(pd.crosstab(indice.particion, indice.falla.map({0: "sin falla", 1: "con falla"}), margins=True, margins_name="total"))
print("SHA-256 de splits_P2.csv:", HASH)
print("Coincide con la huella registrada de P2:", HASH == SHA_P2, "| Igual a P1:", IGUAL_A_P1)
if HASH != SHA_P2:
    print("AVISO: la partición difiere de la registrada; los resultados no serán comparables con el entregable P2.")
tr, va = indice[indice.particion == "entrenamiento"], indice[indice.particion == "validacion"]
PRUEBA_USADA = False        # la partición de prueba no se toca en P2
print(f"Validación: {len(va)} recortes ({(va.falla == 0).sum()} sin falla, {va.falla.sum()} con falla)")

# ============================================================================
# 4. Modelos: CNN base (sin cambios) y LVQ1
# ============================================================================
def red(salidas):
    m = keras.Sequential([
        keras.layers.Input((TAM, TAM, 3)), keras.layers.Rescaling(1 / 255),
        keras.layers.Conv2D(32, 3, activation="relu"), keras.layers.MaxPooling2D(2),
        keras.layers.Conv2D(64, 3, activation="relu"), keras.layers.MaxPooling2D(2),
        keras.layers.Flatten(), keras.layers.Dropout(0.3),
        keras.layers.Dense(64, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid") if salidas == 1 else keras.layers.Dense(salidas, activation="softmax"),
    ])
    m.compile(keras.optimizers.Adam(TASA), loss="binary_crossentropy" if salidas == 1 else "sparse_categorical_crossentropy")
    return m

assert red(1).count_params() == 3_705_921 and red(3).count_params() == 3_706_051 and red(10).count_params() == 3_706_506
print("Red 1: 3 705 921 | Redes 2 y 3: 3 706 051 cada una | Red única (C2): 3 706 506 parámetros")

def entrenar(salidas, X, y, Xv, yv, semilla):
    keras.utils.set_random_seed(semilla)
    t0 = time.time()
    m = red(salidas)
    w = compute_class_weight("balanced", classes=np.unique(y), y=y)
    h = m.fit(X, y, validation_data=(Xv, yv), epochs=EPOCAS_MAX, batch_size=LOTE, verbose=0,
              class_weight=dict(zip(np.unique(y).tolist(), w)),
              callbacks=[keras.callbacks.EarlyStopping("val_loss", patience=PACIENCIA, restore_best_weights=True)]).history
    registro = dict(epocas=len(h["loss"]), mejor_epoca=int(np.argmin(h["val_loss"])) + 1, minutos=(time.time() - t0) / 60)
    return m, h, registro

def rasgos(m, X):
    # 64 valores de la capa densa (penúltima capa) de una red ya entrenada
    return keras.Model(m.inputs, m.layers[-2].output).predict(X, verbose=0)

class LVQ1:
    def __init__(self, por_clase=LVQ_POR_NIVEL, epocas=LVQ_EPOCAS, tasa=LVQ_TASA, semilla=0):
        self.por_clase, self.epocas, self.tasa, self.semilla = por_clase, epocas, tasa, semilla

    def fit(self, X, y):
        rng = np.random.default_rng(self.semilla)
        X = np.asarray(X, np.float64); y = np.asarray(y)
        ini = [rng.choice(np.flatnonzero(y == c), self.por_clase, replace=False) for c in np.unique(y)]
        self.P = np.vstack([X[i] for i in ini]).copy()                       # prototipos iniciales: recortes de cada nivel
        self.L = np.repeat(np.unique(y), self.por_clase)
        for e in range(self.epocas):
            a = self.tasa * (1 - e / self.epocas)                            # tasa decreciente
            for i in rng.permutation(len(X)):
                k = np.argmin(((self.P - X[i]) ** 2).sum(1))                 # prototipo ganador
                self.P[k] += (1 if self.L[k] == y[i] else -1) * a * (X[i] - self.P[k])
        return self

    def predict(self, X):
        X = np.asarray(X, np.float64)
        return self.L[((X[:, None, :] - self.P[None]) ** 2).sum(2).argmin(1)]

_prueba = LVQ1().fit(np.random.default_rng(0).normal(size=(30, 64)), np.repeat([0, 1, 2], 10))
assert _prueba.P.size == 576
print("LVQ1: 9 prototipos × 64 rasgos = 576 valores ajustables")

# ============================================================================
# 5. Experimento: C1, C2 y C3 con 10 semillas pareadas
# ============================================================================
def evaluar(final, va):
    real, falla = va.categoria.to_numpy(), va.falla.to_numpy() == 1
    tipo_p = np.where(final > 0, (final - 1) // 3, -1)
    grav_p = np.where(final > 0, (final - 1) % 3, -1)
    return dict(
        f1_presencia=f1_score(falla.astype(int), (final > 0).astype(int), average="macro"),
        f1_tipo=f1_score(va.tipo.to_numpy()[falla], tipo_p[falla], labels=[0, 1, 2], average="macro", zero_division=0),
        f1_gravedad=f1_score(va.gravedad.to_numpy()[falla], grav_p[falla], labels=[0, 1, 2], average="macro", zero_division=0),
        f1_extremo=f1_score(real, final, labels=list(range(10)), average="macro", zero_division=0),
        no_detectadas=100 * np.mean(final[falla] == 0))

Xtr, Xva = IMAGENES[tr.id], IMAGENES[va.id]
trf, vaf = tr[tr.falla == 1], va[va.falla == 1]
resultados, bitacora = [], []
mc = {c: np.zeros((10, 10), int) for c in ["C1", "C2", "C3"]}
ahora = lambda: time.strftime("%Y-%m-%d %H:%M")
OBS_LVQ = "3 prototipos por nivel, 40 épocas; redes 1 y 2 reutilizadas de C1"

for s in SEMILLAS:
    # C1 · cascada (línea base)
    r1, h1, b1 = entrenar(1, Xtr, tr.falla.to_numpy(), Xva, va.falla.to_numpy(), s)
    bitacora.append(dict(fecha=ahora(), condicion="C1", modelo="red 1 presencia", semilla=s, **b1))
    r2, h2, b2 = entrenar(3, IMAGENES[trf.id], trf.tipo.to_numpy(), IMAGENES[vaf.id], vaf.tipo.to_numpy(), s)
    bitacora.append(dict(fecha=ahora(), condicion="C1", modelo="red 2 tipo", semilla=s, **b2))
    r3, h3, b3 = entrenar(3, IMAGENES[trf.id], trf.gravedad.to_numpy(), IMAGENES[vaf.id], vaf.gravedad.to_numpy(), s)
    bitacora.append(dict(fecha=ahora(), condicion="C1", modelo="red 3 gravedad", semilla=s, **b3))
    p1 = (r1.predict(Xva, verbose=0).ravel() >= UMBRAL).astype(int)
    p2 = r2.predict(Xva, verbose=0).argmax(1)
    p3 = r3.predict(Xva, verbose=0).argmax(1)
    final = {"C1": np.where(p1 == 1, 1 + p2 * 3 + p3, 0)}

    # C3 · cascada con LVQ1: mismas redes 1 y 2, solo cambia la etapa de gravedad
    t0 = time.time()
    lvq = LVQ1(semilla=s).fit(rasgos(r2, IMAGENES[trf.id]), trf.gravedad.to_numpy())
    p3_lvq = lvq.predict(rasgos(r2, Xva))
    min_lvq = (time.time() - t0) / 60
    bitacora.append(dict(fecha=ahora(), condicion="C3", modelo="LVQ1 gravedad", semilla=s,
                         epocas=None, mejor_epoca=None, minutos=min_lvq, observacion=OBS_LVQ))
    final["C3"] = np.where(p1 == 1, 1 + p2 * 3 + p3_lvq, 0)

    # C2 · red única de 10 categorías
    ru, hu, bu = entrenar(10, Xtr, tr.categoria.to_numpy(), Xva, va.categoria.to_numpy(), s)
    bitacora.append(dict(fecha=ahora(), condicion="C2", modelo="red única 10 clases", semilla=s, **bu))
    final["C2"] = ru.predict(Xva, verbose=0).argmax(1)

    minutos = {"C1": b1["minutos"] + b2["minutos"] + b3["minutos"],
               "C3": b1["minutos"] + b2["minutos"] + min_lvq, "C2": bu["minutos"]}
    for c in ["C1", "C3", "C2"]:
        mc[c] += confusion_matrix(va.categoria, final[c], labels=range(10))
        resultados.append(dict(condicion=c, semilla=s, **evaluar(final[c], va), minutos=minutos[c]))
    linea = " | ".join(f"{r['condicion']} {r['f1_extremo']:.3f}" for r in resultados[-3:])
    print(f"semilla {s}: F1 de extremo a extremo → {linea} | red 1: {b1['epocas']} épocas, mejor {b1['mejor_epoca']}")
    keras.backend.clear_session()

tabla = pd.DataFrame(resultados)
tabla.to_csv(DIR_RES / "metricas_por_semilla_P2.csv", index=False)
bit = pd.DataFrame(bitacora)
bit["observacion"] = bit.get("observacion", pd.Series(dtype=str)).fillna("")
bit["minutos"] = bit.minutos.round(2)
bit["epocas"] = bit.epocas.astype("Int64"); bit["mejor_epoca"] = bit.mejor_epoca.astype("Int64")
bit = bit[["fecha", "condicion", "modelo", "semilla", "epocas", "mejor_epoca", "minutos", "observacion"]]
bit.to_csv(DIR_RES / "bitacora_P2.csv", index=False)
print(f"Bitácora: {len(bit)} registros | entrenamiento total: {bit.minutos.sum():.1f} min")

# ============================================================================
# 6. Resultados y contraste de hipótesis
# ============================================================================
COLS = ["f1_extremo", "f1_presencia", "f1_tipo", "f1_gravedad", "no_detectadas", "minutos"]
resumen = tabla.groupby("condicion")[COLS].agg(["mean", "std"]).round(3)
resumen.to_csv(DIR_RES / "resumen_P2.csv")
NOMBRES = {"f1_extremo": "F1 macro de extremo a extremo (principal)", "f1_presencia": "F1 de presencia de falla",
           "f1_tipo": "F1 macro de tipo", "f1_gravedad": "F1 macro de gravedad",
           "no_detectadas": "Fallas no detectadas (%)", "minutos": "Minutos por semilla"}
medias, desv = tabla.groupby("condicion")[COLS].mean(), tabla.groupby("condicion")[COLS].std(ddof=1)
fmt = lambda c, m, d: (f"{m:.1f} ± {d:.1f}" if c == "no_detectadas" else f"{m:.2f} ± {d:.2f}" if c == "minutos" else f"{m:.3f} ± {d:.3f}")
tabla4 = pd.DataFrame({c: [fmt(k, medias.loc[c, k], desv.loc[c, k]) for k in COLS] for c in ["C1", "C2", "C3"]},
                      index=[NOMBRES[k] for k in COLS])
print(f"Tabla 4 · Desempeño en validación (media ± desviación estándar, {len(SEMILLAS)} semillas)")
print(tabla4.to_string())

def contraste(tabla, base, otra, semillas=None):
    piv = tabla.pivot(index="semilla", columns="condicion", values="f1_extremo")
    if semillas is not None:
        piv = piv.loc[semillas]
    d = (piv[otra] - piv[base]).to_numpy(); n = len(d)
    m, sd = d.mean(), d.std(ddof=1); ee = sd / np.sqrt(n)
    t = m / ee; p = 2 * stats.t.sf(abs(t), n - 1); h = stats.t.ppf(1 - ALFA / 2, n - 1) * ee
    return dict(comparacion=f"{otra} − {base}", dif_media=m, ic95_inf=m - h, ic95_sup=m + h, t=t, p=p, dz=m / sd,
                relevante=bool(p < ALFA and abs(m) >= DELTA_RELEVANTE))

if len(SEMILLAS) >= 2:
    contrastes = pd.DataFrame([contraste(tabla, "C1", "C2"), contraste(tabla, "C1", "C3")])
    contrastes.to_csv(DIR_RES / "contrastes_P2.csv", index=False)
    print(f"\nTabla 5 · Prueba t pareada por semilla (gl = {len(SEMILLAS) - 1})")
    for _, r in contrastes.iterrows():
        h0 = "H0" if r.comparacion.startswith("C2") else "H0₂"
        decision = f"Se rechaza {h0}" if r.p < ALFA else f"No se rechaza {h0}"
        print(f"{r.comparacion}: ΔF1 = {r.dif_media:+.3f} | IC 95 % [{r.ic95_inf:.3f}, {r.ic95_sup:.3f}] | "
              f"t = {r.t:.2f} | p = {r.p:.3f} | dz = {r.dz:.2f} | {decision} | relevante: {r.relevante}")
else:
    print("\nModo demostración: la prueba t pareada necesita al menos 2 semillas (usa MODO_DEMO = False).")

# ============================================================================
# 6.1 Análisis de sensibilidad (exploratorio, declarado a posteriori)
# ============================================================================
if len(SEMILLAS) >= 3 and 4 in SEMILLAS:
    sin4 = [s for s in SEMILLAS if s != 4]
    for otra in ["C2", "C3"]:
        r = contraste(tabla, "C1", otra, sin4)
        print(f"[exploratorio, sin semilla 4] {r['comparacion']}: ΔF1 = {r['dif_media']:+.3f} | "
              f"IC 95 % [{r['ic95_inf']:.3f}, {r['ic95_sup']:.3f}] | p = {r['p']:.3f} | dz = {r['dz']:.2f}")
else:
    print("El análisis de sensibilidad solo aplica en modo protocolo (10 semillas).")

# ============================================================================
# 7. Gráficas
# ============================================================================
TITULOS = {"C1": "C1 · Cascada (P1)", "C2": "C2 · Red única", "C3": "C3 · Cascada con LVQ"}
fig, axs = plt.subplots(1, 4, figsize=(22.5, 5.5), gridspec_kw={"width_ratios": [1, 1.25, 1.25, 1.25]})
for i, c in enumerate(["C1", "C2", "C3"]):
    v = tabla[tabla.condicion == c].f1_extremo
    axs[0].scatter(np.full(len(v), i), v, alpha=0.6, color=f"C{i}")
    axs[0].errorbar(i, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, color="black", capsize=10, marker="_", markersize=25)
axs[0].set_xticks(range(3), ["C1\ncascada", "C2\nred única", "C3\ncascada + LVQ"])
axs[0].set_ylabel("F1 macro de extremo a extremo"); axs[0].set_title("F1 de extremo a extremo por semilla")
for ax, c in zip(axs[1:], ["C1", "C2", "C3"]):
    m = mc[c]
    ax.imshow(m, cmap="Blues")
    for i in range(10):
        for j in range(10):
            if m[i, j]:
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=7, color="white" if m[i, j] > m.max() / 2 else "black")
    ax.set_xticks(range(10), CATEGORIAS, rotation=60, ha="right", fontsize=7); ax.set_yticks(range(10), CATEGORIAS, fontsize=7)
    ax.set_xlabel("predicción"); ax.set_title(f"{TITULOS[c]} (suma de semillas)", fontsize=10)
plt.tight_layout(); plt.savefig(DIR_RES / "comparacion_P2.png", dpi=130); plt.show()

# ============================================================================
# 8. Trazabilidad y descarga
# ============================================================================
entorno = {"version": "PoC v2.0", "modo": "demo" if MODO_DEMO else "P2", "fecha": time.strftime("%Y-%m-%d %H:%M"),
           "python": platform.python_version(), "tensorflow": tf.__version__, "numpy": np.__version__,
           "scikit_learn": sklearn.__version__, "scipy": scipy.__version__, "opencv": cv2.__version__,
           "gpu": bool(tf.config.list_physical_devices("GPU")), "semillas": SEMILLAS, "sha256_splits": HASH,
           "condiciones": ["C1", "C2", "C3"], "igual_a_P1": IGUAL_A_P1, "epocas_max": EPOCAS_MAX, "paciencia": PACIENCIA,
           "lote": LOTE, "tasa": TASA, "umbral": UMBRAL,
           "lvq": {"prototipos_por_nivel": LVQ_POR_NIVEL, "epocas": LVQ_EPOCAS, "tasa": LVQ_TASA},
           "prueba_usada": PRUEBA_USADA, "minutos_totales": round((time.time() - INICIO) / 60, 1)}
(DIR_RES / "entorno_P2.json").write_text(json.dumps(entorno, indent=2, ensure_ascii=False), encoding="utf-8")
with zipfile.ZipFile(BASE / "resultados_P2.zip", "w") as z:
    for f in sorted(DIR_RES.iterdir()):
        z.write(f, f.name)
print(f"Tiempo total: {entorno['minutos_totales']} minutos")
try:
    from google.colab import files
    files.download(str(BASE / "resultados_P2.zip"))
except ImportError:
    print("Resultados en", BASE / "resultados_P2.zip")
