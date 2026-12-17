# %% [markdown]
# # DSC409 · P3 · Artefacto reproducible v3.0
# ## Cascada de tres redes frente a red única para clasificar fallas en palas de aerogenerador: validación en la prueba reservada
#
# Repositorio: https://github.com/Lucecitaxd/DSC409-aerogeneradores-P3
#
# [Abrir en Google Colab](https://colab.research.google.com/github/Lucecitaxd/DSC409-aerogeneradores-P3/blob/main/notebooks/03_artefacto_v3.0.ipynb) (el repo debe ser público)
#
# **Qué hace.** Toma la PoC v2.0 de P2 **sin cambiar modelos ni entrenamiento** y evalúa por primera vez las tres condiciones en la **partición de prueba reservada** (184 recortes), con la configuración congelada en `docs/configuracion_congelada_P3.json`.
#
# | Condición | Qué es |
# |---|---|
# | C1 · Cascada | Red 1 presencia → red 2 tipo → red 3 gravedad |
# | C2 · Red única | Una CNN de 10 categorías |
# | C3 · Cascada con LVQ | Redes 1 y 2 de C1; la gravedad la decide LVQ1 (3 prototipos por nivel) |
#
# **Candados.** El notebook se detiene si la huella SHA-256 de la configuración o de la partición no coincide, o si los datos regenerados no tienen las etiquetas de la partición.
#
# **Cómo ejecutarlo.** Local: `pip install -r requirements.txt` y luego *Run all* (o `jupyter nbconvert --to notebook --execute notebooks/03_artefacto_v3.0.ipynb`). Google Colab: abrirlo con el enlace de arriba y *Ejecutar todas*; si no encuentra los archivos del repo, lo clona solo. CPU de 4 núcleos: unos 30 a 45 minutos; GPU: menos.
#
# `MODO_DEMO = True` corre una sola semilla para mostrarlo en vivo (no sirve para el contraste).

# %% [markdown]
# ## 1. Configuración congelada y entorno

# %%
MODO_DEMO = False          # True = demostración (1 semilla) | False = evaluación oficial P3 (10 semillas)

import os, json, time, hashlib, platform, subprocess, warnings, logging
from pathlib import Path
warnings.filterwarnings("ignore"); os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import numpy as np, pandas as pd, cv2, matplotlib, matplotlib.pyplot as plt, sklearn, scipy
from scipy import stats
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import tensorflow as tf
from tensorflow import keras
tf.get_logger().setLevel(logging.ERROR)

HASH_CONFIG = "73f07b7d36ab382638e76693e74544cb3d969da82da05cdc48ff0d37056b0747"   # docs/configuracion_congelada_P3.json
HASH_SPLITS = "712d7574697693a6ecd6d89c24ee2d5b012b0221af278741283dc54770776ebe"   # data/splits_P2.csv (partición de P2)

URL_REPO = "https://github.com/Lucecitaxd/DSC409-aerogeneradores-P3"

def raiz_repo():
    for p in [Path.cwd(), Path.cwd().parent, Path("/content/DSC409-aerogeneradores-P3")]:
        if (p / "docs" / "configuracion_congelada_P3.json").exists():
            return p
    destino = Path("/content/DSC409-aerogeneradores-P3") if Path("/content").exists() else Path.cwd() / "DSC409-aerogeneradores-P3"
    subprocess.run(["git", "clone", "-q", URL_REPO, str(destino)], check=True)
    return destino

RAIZ = raiz_repo()
RUTA_CONFIG = RAIZ / "docs" / "configuracion_congelada_P3.json"
assert hashlib.sha256(RUTA_CONFIG.read_bytes()).hexdigest() == HASH_CONFIG, "La configuración no coincide con la congelada: no se evalúa"
CFG = json.loads(RUTA_CONFIG.read_text(encoding="utf-8"))
DIR_RES = RAIZ / ("results_demo" if MODO_DEMO else "results"); DIR_RES.mkdir(exist_ok=True)

INICIO = time.time()
SEMILLAS = [0] if MODO_DEMO else CFG["semillas"]
c = CFG["cnn"]
EPOCAS_MAX, PACIENCIA, LOTE, TASA = c["epocas_max"], c["paciencia"], c["lote"], c["tasa"]
UMBRAL, TAM = CFG["umbral_red1"], CFG["datos"]["tam"]
N_FOTOS, POR_FOTO, SEMILLA_DATOS = CFG["datos"]["fotografias"], CFG["datos"]["recortes_por_foto"], CFG["datos"]["semilla_datos"]
LVQ_PROTOTIPOS, LVQ_EPOCAS, LVQ_TASA = CFG["lvq1"]["prototipos_por_nivel"], CFG["lvq1"]["epocas"], CFG["lvq1"]["tasa_inicial"]
EXP = CFG["exploratorio"]
print("Raíz:", RAIZ)
print("Modo:", "DEMOSTRACIÓN" if MODO_DEMO else "P3 oficial", "| Semillas:", SEMILLAS)
print("Configuración congelada verificada:", HASH_CONFIG)
print(f"Python {platform.python_version()} | TensorFlow {tf.__version__} | NumPy {np.__version__} | scikit-learn {sklearn.__version__} | "
      f"SciPy {scipy.__version__} | OpenCV {cv2.__version__} | GPU: {bool(tf.config.list_physical_devices('GPU'))} | CPU: {os.cpu_count()} núcleos")

# %% [markdown]
# ## 2. Datos sintéticos (idénticos a P1 y P2)
# Regenera los 1 200 recortes con la semilla 42: 600 sin falla y 600 con falla (200 por tipo; leve, moderada y grave según el área del daño). Código idéntico al de v1.0 y v2.0.

# %%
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
    """Una fotografía simulada de pala; sus recortes comparten luz, contraste y ruido."""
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

CATEGORIAS = ["sin falla"] + [f"{t}-{g}" for t in TIPOS for g in GRAVEDADES]
rnd = np.random.default_rng(SEMILLA_DATOS)
etiquetas = [None] * 600 + [(t, g) for t in TIPOS for g, n in zip(GRAVEDADES, [67, 67, 66]) for _ in range(n)]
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
generado = pd.DataFrame(filas)
HASH_IMAGENES = hashlib.sha256(IMAGENES.tobytes()).hexdigest()
print(f"Recortes: {len(generado)} | sin falla: {(generado.falla == 0).sum()} | con falla: {generado.falla.sum()}")
print("SHA-256 de los píxeles generados:", HASH_IMAGENES)

# %% [markdown]
# ## 3. Partición congelada de P2 (844 / 172 / 184)
# Lee `data/splits_P2.csv`, comprueba su huella y que las etiquetas coincidan con los datos regenerados. Si algo no coincide, se detiene.

# %%
RUTA_SPLITS = RAIZ / CFG["datos"]["particion"]
assert hashlib.sha256(RUTA_SPLITS.read_bytes()).hexdigest() == HASH_SPLITS, "La partición no es la congelada"
indice = pd.read_csv(RUTA_SPLITS)
cols_et = ["id", "grupo", "falla", "tipo", "gravedad", "categoria"]
assert indice[cols_et].equals(generado[cols_et]), "Los datos regenerados no coinciden con la partición"
conteo = indice.particion.value_counts()
assert conteo.to_dict() == CFG["datos"]["tamanos"], conteo
assert not set(indice[indice.particion == "prueba"].grupo) & set(indice[indice.particion != "prueba"].grupo), "Fuga de fotografías"
print(conteo.to_string()); print("SHA-256 de la partición verificado:", HASH_SPLITS)
tr, va, te = (indice[indice.particion == p] for p in ["entrenamiento", "validacion", "prueba"])
print(f"Prueba: {len(te)} recortes de {te.grupo.nunique()} fotografías; sin falla {int((te.falla == 0).sum())}, con falla {int(te.falla.sum())}")
comp = pd.crosstab(te.tipo.map({-1: "sin falla", 0: "grieta", 1: "erosion", 2: "impacto"}),
                   te.gravedad.map({-1: "-", 0: "leve", 1: "moderada", 2: "grave"}), margins=True, margins_name="total")
comp.to_csv(DIR_RES / "composicion_prueba_P3.csv"); print(comp.to_string())

# %% [markdown]
# ## 4. Modelos (idénticos a v2.0)
# Dos bloques convolucionales de 32 y 64 filtros, Dropout 0.3, densa de 64; Adam 0.001, lote 32, hasta 30 épocas, parada temprana con paciencia 5 sobre la pérdida de validación y pesos de clase balanceados. LVQ1: 3 prototipos por nivel sobre las 64 características de la red 2.

# %%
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

PARAMS = {1: red(1).count_params(), 3: red(3).count_params(), 10: red(10).count_params()}
assert PARAMS == {1: 3_705_921, 3: 3_706_051, 10: 3_706_506}, PARAMS
print("Parámetros | red 1:", PARAMS[1], "| redes 2 y 3:", PARAMS[3], "| red única:", PARAMS[10], "| LVQ: 9 × 64 = 576")

def entrenar(salidas, X, y, Xv, yv, semilla):
    keras.utils.set_random_seed(semilla)
    m = red(salidas)
    w = compute_class_weight("balanced", classes=np.unique(y), y=y)
    h = m.fit(X, y, validation_data=(Xv, yv), epochs=EPOCAS_MAX, batch_size=LOTE, verbose=0,
              class_weight=dict(zip(np.unique(y).tolist(), w)),
              callbacks=[keras.callbacks.EarlyStopping("val_loss", patience=PACIENCIA, restore_best_weights=True)])
    return m, h.history

class LVQ1:
    """Cuantización vectorial con aprendizaje (Kohonen): el prototipo ganador se acerca si acierta y se aleja si falla."""
    def __init__(self, por_clase, epocas, tasa, semilla):
        self.k, self.epocas, self.tasa, self.semilla = por_clase, epocas, tasa, semilla
    def fit(self, X, y):
        rng = np.random.default_rng(self.semilla)
        P, L = [], []
        for c in np.unique(y):                       # inicio: centroides de k-medias de cada clase
            km = KMeans(self.k, n_init=5, random_state=self.semilla).fit(X[y == c])
            P.append(km.cluster_centers_); L += [c] * self.k
        self.P, self.L = np.vstack(P), np.array(L)
        for e in range(self.epocas):
            a = self.tasa * (1 - e / self.epocas)       # tasa decreciente
            for i in rng.permutation(len(X)):
                j = np.argmin(((self.P - X[i]) ** 2).sum(1))
                self.P[j] += (a if self.L[j] == y[i] else -a) * (X[i] - self.P[j])
        return self
    def predict(self, X):
        return self.L[np.argmin(((X[:, None, :] - self.P[None]) ** 2).sum(2), axis=1)]

def caracteristicas(modelo, X):
    """Salida de la capa densa de 64 neuronas (penúltima capa)."""
    return keras.Model(modelo.inputs, modelo.layers[-2].output).predict(X, verbose=0)

# %% [markdown]
# ## 5. Entrenamiento y evaluación única en la prueba
# Por semilla: entrena C1, C3 (reutiliza las redes 1 y 2 de C1) y C2 exactamente como en v2.0, con parada temprana sobre la **validación**. Luego cada condición se evalúa **una vez** en la prueba. También se recalcula la validación para compararla con P2.
#
# Los análisis exploratorios declarados en la configuración (umbral, oráculos, perturbación, cómputo) usan los mismos modelos ya entrenados y no cambian la evaluación oficial.

# %%
Xtr, Xva, Xte = IMAGENES[tr.id], IMAGENES[va.id], IMAGENES[te.id]
trf, vaf = tr[tr.falla == 1], va[va.falla == 1]

def perturbar(X, tipo):
    if tipo == "brillo":
        return np.clip(X.astype(np.float32) * EXP["perturbaciones"]["brillo"], 0, 255).astype(np.uint8)
    if tipo == "ruido":
        r = np.random.default_rng(EXP["perturbaciones"]["semilla_ruido"])
        return np.clip(X.astype(np.float32) + r.normal(0, EXP["perturbaciones"]["ruido_gaussiano_sigma"], X.shape), 0, 255).astype(np.uint8)
    s = EXP["perturbaciones"]["desenfoque_gaussiano_sigma"]
    return np.stack([cv2.GaussianBlur(x, (0, 0), s) for x in X])
PERTURBADAS = {k: perturbar(Xte, k) for k in ["brillo", "ruido", "desenfoque"]}

def metricas(df, final):
    real = df.categoria.to_numpy(); falla = df.falla.to_numpy() == 1
    pres = (final > 0).astype(int); tipo = (final - 1) // 3; grav = (final - 1) % 3
    return dict(f1_extremo=f1_score(real, final, average="macro", labels=range(10)),
                f1_presencia=f1_score(df.falla, pres, average="macro"),
                f1_tipo=f1_score(df.tipo[falla], np.where(pres[falla] == 1, tipo[falla], -1), average="macro", labels=[0, 1, 2]),
                f1_gravedad=f1_score(df.gravedad[falla], np.where(pres[falla] == 1, grav[falla], -1), average="macro", labels=[0, 1, 2]),
                no_detectadas=100 * np.mean(pres[falla] == 0))

def cascada(prob1, p2, p3, umbral=UMBRAL):
    return np.where(prob1 >= umbral, 1 + p2 * 3 + p3, 0)

def ms_por_recorte(fn):
    fn(Xte[:8]); t0 = time.perf_counter(); fn(Xte); return 1000 * (time.perf_counter() - t0) / len(Xte)

res_prueba, res_valid, bitacora, preds, umbrales, ablacion, perturb, computo = [], [], [], [], [], [], [], []
MC = {c: np.zeros((10, 10), int) for c in ["C1", "C2", "C3"]}
prob_falla_C1 = np.zeros((len(SEMILLAS), len(te)))

def anotar(cond, modelo, s, h, minutos, obs=""):
    bitacora.append(dict(fecha=time.strftime("%Y-%m-%d %H:%M"), condicion=cond, modelo=modelo, semilla=s,
                         epocas=len(h["loss"]) if h else "", mejor_epoca=int(np.argmin(h["val_loss"])) + 1 if h else "",
                         minutos=round(minutos, 2), observacion=obs))

for k, s in enumerate(SEMILLAS):
    print(f"Semilla {s}")
    # Entrenamiento idéntico a v2.0
    t0 = time.time(); r1, h1 = entrenar(1, Xtr, tr.falla.to_numpy(), Xva, va.falla.to_numpy(), s); m1 = (time.time() - t0) / 60
    t0 = time.time(); r2, h2 = entrenar(3, IMAGENES[trf.id], trf.tipo.to_numpy(), IMAGENES[vaf.id], vaf.tipo.to_numpy(), s); m2 = (time.time() - t0) / 60
    t0 = time.time(); r3, h3 = entrenar(3, IMAGENES[trf.id], trf.gravedad.to_numpy(), IMAGENES[vaf.id], vaf.gravedad.to_numpy(), s); m3 = (time.time() - t0) / 60
    t0 = time.time()
    f_tr = caracteristicas(r2, IMAGENES[trf.id]); esc = StandardScaler().fit(f_tr)
    lvq = LVQ1(LVQ_PROTOTIPOS, LVQ_EPOCAS, LVQ_TASA, s).fit(esc.transform(f_tr), trf.gravedad.to_numpy())
    m_lvq = (time.time() - t0) / 60
    t0 = time.time(); ru, hu = entrenar(10, Xtr, tr.categoria.to_numpy(), Xva, va.categoria.to_numpy(), s); mu = (time.time() - t0) / 60

    pr1 = r1.predict(Xte, verbose=0).ravel()
    colapso = roc_auc_score(te.falla, pr1) < 0.6
    anotar("C1", "red 1 presencia", s, h1, m1, "colapso: AUC < 0.6 en prueba" if colapso else "")
    anotar("C1", "red 2 tipo", s, h2, m2); anotar("C1", "red 3 gravedad", s, h3, m3)
    anotar("C3", "LVQ1 gravedad", s, None, m_lvq, f"{LVQ_PROTOTIPOS} prototipos por nivel, {LVQ_EPOCAS} épocas; redes 1 y 2 de C1")
    anotar("C2", "red única 10 clases", s, hu, mu)

    def predecir(X, umbral=UMBRAL):
        p1 = r1.predict(X, verbose=0).ravel(); p2 = r2.predict(X, verbose=0).argmax(1); p3 = r3.predict(X, verbose=0).argmax(1)
        p3l = lvq.predict(esc.transform(caracteristicas(r2, X)))
        return p1, p2, p3, p3l, ru.predict(X, verbose=0).argmax(1)

    # Validación (para comparar con P2)
    v1, v2, v3, v3l, vu = predecir(Xva)
    for cond, fin in [("C1", cascada(v1, v2, v3)), ("C2", vu), ("C3", cascada(v1, v2, v3l))]:
        res_valid.append(dict(condicion=cond, semilla=s, **metricas(va, fin)))

    # Prueba reservada: evaluación oficial, una vez por condición y semilla
    p1, p2, p3, p3l, pu = predecir(Xte)
    finales = {"C1": cascada(p1, p2, p3), "C2": pu, "C3": cascada(p1, p2, p3l)}
    minutos = {"C1": m1 + m2 + m3, "C2": mu, "C3": m1 + m2 + m_lvq}
    for cond, fin in finales.items():
        MC[cond] += confusion_matrix(te.categoria, fin, labels=range(10))
        f = dict(condicion=cond, semilla=s, **metricas(te, fin), minutos=minutos[cond],
                 auc_red1=roc_auc_score(te.falla, p1) if cond != "C2" else np.nan)
        res_prueba.append(f)
        print(f"  {cond}: extremo a extremo {f['f1_extremo']:.3f} | presencia {f['f1_presencia']:.3f} | tipo {f['f1_tipo']:.3f} | "
              f"gravedad {f['f1_gravedad']:.3f} | no detectadas {f['no_detectadas']:.1f} % | {minutos[cond]:.1f} min")
        preds.append(pd.DataFrame({"semilla": s, "condicion": cond, "id": te.id.to_numpy(), "real": te.categoria.to_numpy(),
                                   "prediccion": fin, "prob_falla_red1": p1 if cond != "C2" else np.nan}))
    prob_falla_C1[k] = p1

    # Exploratorio 1: umbral de la red 1
    for u in EXP["umbral_red1"]:
        for cond, p3x in [("C1", p3), ("C3", p3l)]:
            umbrales.append(dict(semilla=s, condicion=cond, umbral=u, f1_extremo=metricas(te, cascada(p1, p2, p3x, u))["f1_extremo"]))
    # Exploratorio 2: ablación con oráculo
    pres_real = te.falla.to_numpy().astype(float); tipo_real = np.clip(te.tipo.to_numpy(), 0, 2)
    for cond, p3x in [("C1", p3), ("C3", p3l)]:
        ablacion.append(dict(semilla=s, condicion=cond, variante="sin oráculo", f1_extremo=metricas(te, cascada(p1, p2, p3x))["f1_extremo"]))
        ablacion.append(dict(semilla=s, condicion=cond, variante="red 1 oráculo", f1_extremo=metricas(te, cascada(pres_real, p2, p3x))["f1_extremo"]))
        ablacion.append(dict(semilla=s, condicion=cond, variante="redes 1 y 2 oráculo", f1_extremo=metricas(te, cascada(pres_real, tipo_real, p3x))["f1_extremo"]))
    ablacion.append(dict(semilla=s, condicion="C2", variante="sin oráculo", f1_extremo=metricas(te, pu)["f1_extremo"]))
    # Exploratorio 3: perturbación controlada de la prueba
    for tipo_p, Xp in PERTURBADAS.items():
        q1, q2, q3, q3l, qu = predecir(Xp)
        for cond, fin in [("C1", cascada(q1, q2, q3)), ("C2", qu), ("C3", cascada(q1, q2, q3l))]:
            perturb.append(dict(semilla=s, condicion=cond, perturbacion=tipo_p, **metricas(te, fin)))
    # Exploratorio 4: cómputo (inferencia en CPU/GPU disponible)
    feat = lambda X: lvq.predict(esc.transform(caracteristicas(r2, X)))
    computo.append(dict(semilla=s, condicion="C1", parametros=PARAMS[1] + 2 * PARAMS[3], minutos_entrenamiento=minutos["C1"],
                        ms_inferencia=ms_por_recorte(lambda X: (r1.predict(X, verbose=0), r2.predict(X, verbose=0), r3.predict(X, verbose=0)))))
    computo.append(dict(semilla=s, condicion="C2", parametros=PARAMS[10], minutos_entrenamiento=minutos["C2"],
                        ms_inferencia=ms_por_recorte(lambda X: ru.predict(X, verbose=0))))
    computo.append(dict(semilla=s, condicion="C3", parametros=PARAMS[1] + PARAMS[3] + 9 * 64, minutos_entrenamiento=minutos["C3"],
                        ms_inferencia=ms_por_recorte(lambda X: (r1.predict(X, verbose=0), r2.predict(X, verbose=0), feat(X)))))
    keras.backend.clear_session()

res = pd.DataFrame(res_prueba); val = pd.DataFrame(res_valid); bit = pd.DataFrame(bitacora)
res.to_csv(DIR_RES / "metricas_por_semilla_P3.csv", index=False)
val.to_csv(DIR_RES / "metricas_validacion_P3.csv", index=False)
bit.to_csv(DIR_RES / "bitacora_P3.csv", index=False)
pd.concat(preds).to_csv(DIR_RES / "predicciones_prueba_P3.csv", index=False)
print("Registros en la bitácora:", len(bit))

# %% [markdown]
# ## 6. Resultados oficiales en la prueba y contrastes confirmatorios
# Media ± desviación estándar (10 semillas) e IC 95 % de la media. Contraste: t pareada por semilla, bilateral, α = 0.05, IC 95 %, dz; relevante solo si además |ΔF1| ≥ 0.02. Holm se informa como referencia.

# %%
cols = ["f1_extremo", "f1_presencia", "f1_tipo", "f1_gravedad", "no_detectadas", "minutos"]
nombres = {"C1": "C1 · Cascada", "C2": "C2 · Red única", "C3": "C3 · Cascada con LVQ"}
filas_r = []
for cnd in ["C1", "C2", "C3"]:
    d = res[res.condicion == cnd]; fila = {"condicion": cnd, "n": len(d)}
    for k in cols:
        fila[f"{k}_media"] = d[k].mean(); fila[f"{k}_de"] = d[k].std(ddof=1) if len(d) > 1 else 0.0
    if len(d) > 1:
        fila["f1_extremo_ic95_inf"], fila["f1_extremo_ic95_sup"] = stats.t.interval(0.95, len(d) - 1, loc=d.f1_extremo.mean(), scale=d.f1_extremo.std(ddof=1) / np.sqrt(len(d)))
    filas_r.append(fila)
resumen = pd.DataFrame(filas_r); resumen.to_csv(DIR_RES / "resumen_prueba_P3.csv", index=False)
print(resumen.round(3).T.to_string())

def contrastar(df, conds=("C2", "C3"), etiqueta="oficial"):
    filas = []
    base = df[df.condicion == "C1"].set_index("semilla").f1_extremo
    for cnd in conds:
        x = df[df.condicion == cnd].set_index("semilla").f1_extremo
        d = x - base
        t, p = stats.ttest_rel(x, base)
        ic = stats.t.interval(0.95, len(d) - 1, loc=d.mean(), scale=d.std(ddof=1) / np.sqrt(len(d)))
        filas.append(dict(analisis=etiqueta, hipotesis={"C2": "H1", "C3": "H2"}[cnd], comparacion=f"{cnd} - C1", n=len(d), dif_media=d.mean(),
                          ic95_inf=ic[0], ic95_sup=ic[1], t=t, gl=len(d) - 1, p=p, dz=d.mean() / d.std(ddof=1),
                          semillas_mejor=int((d > 0).sum()), semillas_peor=int((d < 0).sum()), semillas_empate=int((d == 0).sum())))
    out = pd.DataFrame(filas)
    orden = out.p.sort_values().index; m = len(out); acum = 0
    out["p_holm"] = np.nan
    for i, ix in enumerate(orden):
        acum = max(acum, min(1, (m - i) * out.loc[ix, "p"])); out.loc[ix, "p_holm"] = acum
    out["significativo"] = out.p < 0.05
    out["relevante"] = out.significativo & (out.dif_media.abs() >= CFG["protocolo_prueba"]["diferencia_relevante"])
    out["decision"] = np.where(out.relevante, "Se rechaza H0", "No se rechaza H0")
    return out

if len(SEMILLAS) > 1:
    contrastes = contrastar(res); contrastes.to_csv(DIR_RES / "contrastes_prueba_P3.csv", index=False)
    print(contrastes.round(4).to_string(index=False))

auc = res[res.condicion == "C1"][["semilla", "auc_red1", "no_detectadas"]].rename(columns={"no_detectadas": "no_detectadas_red1"})
tabla_b = res.pivot(index="semilla", columns="condicion", values="f1_extremo").join(auc.set_index("semilla"))
b1 = bit[bit.modelo == "red 1 presencia"].set_index("semilla")[["epocas", "mejor_epoca"]].add_prefix("red1_")
tabla_b = tabla_b.join(b1); tabla_b.to_csv(DIR_RES / "tabla_por_semilla_P3.csv"); print(tabla_b.round(3).to_string())

fig, ax = plt.subplots(1, 4, figsize=(22, 5.5), gridspec_kw={"width_ratios": [0.8, 1, 1, 1]})
for i, cnd in enumerate(["C1", "C2", "C3"]):
    v = res[res.condicion == cnd].f1_extremo
    ax[0].scatter([i] * len(v), v, alpha=0.6); ax[0].errorbar(i, v.mean(), yerr=v.std(ddof=1) if len(v) > 1 else 0, fmt="k_", capsize=8, ms=20)
ax[0].set_xticks(range(3), ["C1\ncascada", "C2\nred única", "C3\ncascada + LVQ"]); ax[0].set_ylabel("F1 macro de extremo a extremo")
ax[0].set_title("Prueba: F1 de extremo a extremo por semilla")
for k, cnd in enumerate(["C1", "C2", "C3"]):
    a = ax[k + 1]; m = MC[cnd]; a.imshow(m, cmap="Blues")
    for i in range(10):
        for j in range(10):
            if m[i, j]: a.text(j, i, m[i, j], ha="center", va="center", fontsize=7, color="white" if m[i, j] > m.max() / 2 else "black")
    a.set_xticks(range(10), CATEGORIAS, rotation=60, ha="right", fontsize=7); a.set_yticks(range(10), CATEGORIAS, fontsize=7)
    a.set_title(f"{nombres[cnd]} (suma de semillas)", fontsize=10); a.set_xlabel("predicción")
plt.tight_layout(); plt.savefig(DIR_RES / "fig2_prueba_P3.png", dpi=130); plt.show()

# %% [markdown]
# ## 7. Ejemplos de fallo
# Arriba: recortes con falla que C1 archiva como «sin falla» en más semillas. Abajo: recortes sin falla que C2 clasifica como falla en más semillas.

# %%
P = pd.concat(preds)
c1 = P[(P.condicion == "C1") & (P.real > 0)].groupby("id").agg(perdida=("prediccion", lambda x: (x == 0).mean()), prob=("prob_falla_red1", "mean"))
c2 = P[(P.condicion == "C2") & (P.real == 0)].groupby("id").agg(falsa=("prediccion", lambda x: (x > 0).mean()), pred=("prediccion", lambda x: x[x > 0].mode().iloc[0] if (x > 0).any() else 0))
top1 = c1.sort_values(["perdida", "prob"], ascending=[False, True]).head(4); top2 = c2.sort_values("falsa", ascending=False).head(4)
fig, ax = plt.subplots(2, 4, figsize=(14, 7.5))
for j, (i, r) in enumerate(top1.iterrows()):
    ax[0, j].imshow(IMAGENES[i]); ax[0, j].set_title(f"real: {CATEGORIAS[indice.categoria[i]]}\nC1 la archiva en {r.perdida:.0%} | p(falla) {r.prob:.2f}", fontsize=9)
for j, (i, r) in enumerate(top2.iterrows()):
    ax[1, j].imshow(IMAGENES[i]); ax[1, j].set_title(f"real: sin falla\nC2 → {CATEGORIAS[int(r.pred)]} en {r.falsa:.0%}", fontsize=9)
for a in ax.ravel(): a.axis("off")
plt.tight_layout(); plt.savefig(DIR_RES / "fig3_fallos_P3.png", dpi=130); plt.show()
perdidas = P[(P.condicion == "C1") & (P.real > 0)].assign(tipo=lambda d: ((d.real - 1) // 3).map(dict(enumerate(TIPOS))), perdida=lambda d: d.prediccion == 0)
print("Fallas archivadas por C1, suma de semillas, por tipo:"); print(perdidas.groupby("tipo").perdida.agg(["sum", "count", "mean"]).to_string())
print("Recortes sin falla acertados (suma de semillas): C1", int(((P.condicion == "C1") & (P.real == 0) & (P.prediccion == 0)).sum()),
      "| C2", int(((P.condicion == "C2") & (P.real == 0) & (P.prediccion == 0)).sum()), "de", int(((P.condicion == "C1") & (P.real == 0)).sum()))

# %% [markdown]
# ## 8. Límites (exploratorio): umbral, ablación con oráculo, perturbación y cómputo
# Estos análisis se declararon en la configuración congelada, pero son **exploratorios**: no cambian la decisión sobre H1 y H2.

# %%
U = pd.DataFrame(umbrales); A = pd.DataFrame(ablacion); Pt = pd.DataFrame(perturb); Cm = pd.DataFrame(computo)
U.to_csv(DIR_RES / "umbral_P3.csv", index=False); A.to_csv(DIR_RES / "ablacion_P3.csv", index=False)
Pt.to_csv(DIR_RES / "perturbacion_P3.csv", index=False); Cm.to_csv(DIR_RES / "computo_P3.csv", index=False)
print("Umbral (media de semillas):"); print(U.pivot_table(index="umbral", columns="condicion", values="f1_extremo").round(3).to_string())
print("Ablación:"); print(A.pivot_table(index="variante", columns="condicion", values="f1_extremo", aggfunc=["mean", "std"]).round(3).to_string())
print("Perturbación:"); print(Pt.pivot_table(index="perturbacion", columns="condicion", values=["f1_extremo", "no_detectadas"]).round(3).to_string())
print("Cómputo:"); print(Cm.groupby("condicion")[["parametros", "minutos_entrenamiento", "ms_inferencia"]].agg(["mean", "std"]).round(3).to_string())

if len(SEMILLAS) > 1:
    sin = res[res.semilla != EXP["sin_semilla"]]
    col = tabla_b.index[tabla_b.auc_red1 < 0.6].tolist()
    extra = [contrastar(sin, etiqueta=f"sin semilla {EXP['sin_semilla']} (declarado)")]
    if col and len(SEMILLAS) - len(col) > 2:
        extra.append(contrastar(res[~res.semilla.isin(col)], etiqueta=f"sin semillas con colapso de la red 1 {col} (a posteriori)"))
    sens = pd.concat(extra); sens.to_csv(DIR_RES / "sensibilidad_semillas_P3.csv", index=False)
    print(sens[["analisis", "comparacion", "n", "dif_media", "ic95_inf", "ic95_sup", "p"]].round(4).to_string(index=False))

fig, ax = plt.subplots(1, 3, figsize=(20, 4.8))
for cnd in ["C1", "C3"]:
    g = U[U.condicion == cnd].groupby("umbral").f1_extremo; ax[0].errorbar(g.mean().index, g.mean(), yerr=g.std(), capsize=3, marker="o", label=nombres[cnd])
ax[0].axvline(UMBRAL, ls="--", c="gray"); ax[0].set_xlabel("umbral de la red 1"); ax[0].set_ylabel("F1 de extremo a extremo"); ax[0].set_title("Sensibilidad al umbral"); ax[0].legend()
var = ["sin oráculo", "red 1 oráculo", "redes 1 y 2 oráculo"]
for i, cnd in enumerate(["C1", "C3"]):
    g = A[A.condicion == cnd].groupby("variante").f1_extremo
    ax[1].bar(np.arange(3) + 0.38 * i, g.mean()[var], 0.38, yerr=g.std()[var], capsize=3, label=nombres[cnd])
ax[1].axhline(A[A.condicion == "C2"].f1_extremo.mean(), c="k", ls=":", label="C2 (sin oráculo)")
ax[1].set_xticks(np.arange(3) + 0.19, var); ax[1].set_title("Ablación con oráculo"); ax[1].legend()
base = res.groupby("condicion").f1_extremo.mean()
pv = Pt.groupby(["perturbacion", "condicion"]).f1_extremo.mean().unstack()
etq = ["original", "brillo", "ruido", "desenfoque"]
for i, cnd in enumerate(["C1", "C2", "C3"]):
    ax[2].bar(np.arange(4) + 0.27 * i, [base[cnd]] + [pv.loc[k, cnd] for k in etq[1:]], 0.27, label=nombres[cnd])
ax[2].set_xticks(np.arange(4) + 0.27, ["original", "brillo × 0.6", "ruido σ = 15", "desenfoque σ = 1.5"]); ax[2].set_title("Perturbación controlada de la prueba"); ax[2].legend()
plt.tight_layout(); plt.savefig(DIR_RES / "fig4_limites_P3.png", dpi=130); plt.show()

# %% [markdown]
# ## 9. Validación: P2 frente a esta ejecución
# Mismo código, datos, partición y semillas que P2, en otro entorno. Compara el F1 de extremo a extremo en validación, semilla por semilla.

# %%
ref = RAIZ / "data" / "referencia_P2" / "metricas_por_semilla_P2.csv"
if ref.exists():
    p2 = pd.read_csv(ref)[["condicion", "semilla", "f1_extremo"]].rename(columns={"f1_extremo": "f1_P2"})
    vs = val[["condicion", "semilla", "f1_extremo"]].rename(columns={"f1_extremo": "f1_P3"}).merge(p2, on=["condicion", "semilla"])
    vs["diferencia"] = vs.f1_P3 - vs.f1_P2; vs["identico_3_decimales"] = vs.f1_P3.round(3) == vs.f1_P2.round(3)
    vs.to_csv(DIR_RES / "validacion_P2_vs_P3.csv", index=False)
    print(vs.groupby("condicion")[["f1_P2", "f1_P3", "diferencia"]].mean().round(3).to_string())
    print(f"Valores idénticos (3 decimales): {int(vs.identico_3_decimales.sum())} de {len(vs)} | diferencia absoluta media: {vs.diferencia.abs().mean():.3f}")

# %% [markdown]
# ## 10. Trazabilidad

# %%
entorno = {"version": "artefacto v3.0", "modo": "demo" if MODO_DEMO else "P3 oficial", "fecha_fin": time.strftime("%Y-%m-%d %H:%M"),
           "python": platform.python_version(), "tensorflow": tf.__version__, "keras": keras.__version__, "numpy": np.__version__,
           "pandas": pd.__version__, "scikit_learn": sklearn.__version__, "scipy": scipy.__version__, "opencv": cv2.__version__,
           "matplotlib": matplotlib.__version__, "sistema": platform.platform(), "cpu_nucleos": os.cpu_count(),
           "gpu": bool(tf.config.list_physical_devices("GPU")), "semillas": SEMILLAS,
           "sha256_configuracion": HASH_CONFIG, "sha256_particion": HASH_SPLITS, "sha256_pixeles": HASH_IMAGENES,
           "prueba_usada": True, "evaluaciones_por_condicion_y_semilla": 1, "registros_bitacora": len(bit),
           "minutos_totales": round((time.time() - INICIO) / 60, 1)}
(DIR_RES / "entorno_P3.json").write_text(json.dumps(entorno, indent=2, ensure_ascii=False), encoding="utf-8")
print(json.dumps(entorno, indent=2, ensure_ascii=False))
