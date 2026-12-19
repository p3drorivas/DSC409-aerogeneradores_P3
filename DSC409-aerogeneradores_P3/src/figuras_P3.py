"""
Paso 05 (insumos): genera las figuras y tablas del paper P3 a partir de los
CSV que producen prueba_P3.py (paso 02) y limites_P3.py (paso 03).

No entrena nada: solo lee resultados ya guardados. Si falta algún CSV, se detiene
con un mensaje claro. Escribe en resultados/paper/.

Salidas:
  resultados/paper/tabla_prueba_P3.md        Tabla principal (media ± DE por condición)
  resultados/paper/tabla_contrastes_P3.md    H1 y H2 con IC 95 %, p, p Holm, dz y relevancia
  resultados/paper/tabla_costo_P3.md         Costo de cómputo (media ± DE)
  resultados/paper/fig1_prueba_por_semilla.png   F1 extremo por semilla en la prueba
  resultados/paper/fig2_sensibilidad_umbral.png  Sensibilidad al umbral de la red 1 (validación)
  resultados/paper/fig3_limites.png              Ablación y perturbaciones (validación)
  resultados/paper/tabla_P3_vs_P2_validacion.md  Reproducción: validación de P3 (sin perturbar) contra P2
  resultados/paper/fig4_matriz_confusion_prueba.png  Matrices de confusión en la prueba (suma de 10 semillas)
  resultados/paper/fig5_ejemplos_fallo.png           Recortes de prueba mal clasificados por C3 (propuesta)
  resultados/paper/tabla_fallos_frecuentes_P3.md     Confusiones más frecuentes por condición
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RAIZ = Path(__file__).resolve().parent.parent
RES = RAIZ / "resultados"          # mismo DIR_RES que usa src/laboratorio_v2.py
P2 = RAIZ / "results" / "metricas_por_semilla_P2.csv"   # resultados congelados de P2
OUT = RES / "paper"
OUT.mkdir(parents=True, exist_ok=True)

ARCHIVOS = {
    "prueba": RES / "metricas_prueba_P3.csv",
    "contrastes": RES / "contrastes_prueba_P3.csv",
    "limites": RES / "limites_validacion_P3.csv",
    "costo": RES / "costo_computo_P3.csv",
    "predicciones": RES / "predicciones_prueba_P3.csv",
    "imagenes": RES / "prueba_nueva_P3_imagenes.npy",
}
faltan = [str(p.name) for p in ARCHIVOS.values() if not p.exists()]
if faltan:
    sys.exit("Faltan resultados, no se generan figuras: " + ", ".join(faltan)
             + ". Corre primero los pasos 02 y 03.")

ETIQUETA = {"C1": "C1 cascada", "C2": "C2 red única", "C3": "C3 cascada + LVQ1"}
ORDEN = ["C1", "C2", "C3"]


def ms(s, dec=3):
    return f"{s.mean():.{dec}f} ± {s.std(ddof=1):.{dec}f}"


# ---------- Tabla principal (prueba) ----------
prueba = pd.read_csv(ARCHIVOS["prueba"])
filas = []
for c in ORDEN:
    g = prueba[prueba.condicion == c]
    filas.append({
        "Condición": ETIQUETA[c],
        "F1 extremo (principal)": ms(g.f1_extremo),
        "F1 presencia (red 1)": ms(g.f1_presencia),
        "F1 tipo (red 2)": ms(g.f1_tipo),
        "F1 gravedad (red 3)": ms(g.f1_gravedad),
        "No detectadas (%)": ms(g.no_detectadas, 1),
        "Semillas": len(g),
    })
tabla_prueba = pd.DataFrame(filas)
(OUT / "tabla_prueba_P3.md").write_text(tabla_prueba.to_markdown(index=False), encoding="utf-8")

# ---------- Tabla de contrastes ----------
con = pd.read_csv(ARCHIVOS["contrastes"])
filas = []
for _, r in con.iterrows():
    filas.append({
        "Hipótesis": r.comparacion,
        "Diferencia media": f"{r.dif_media:+.4f}",
        "IC 95 %": f"[{r.ic95_inf:+.4f}, {r.ic95_sup:+.4f}]",
        "t": f"{r.t:.3f}",
        "p": f"{r.p:.3f}",
        "p Holm (referencia)": f"{r.p_holm:.3f}",
        "dz": f"{r.dz:.2f}",
        "|ΔF1| ≥ 0,02": "sí" if r.relevante else "no",
    })
tabla_con = pd.DataFrame(filas)
(OUT / "tabla_contrastes_P3.md").write_text(tabla_con.to_markdown(index=False), encoding="utf-8")

# ---------- Costo ----------
costo = pd.read_csv(ARCHIVOS["costo"])
filas = [
    {"Métrica": "Parámetros C1 (red 1 + 2 × red 2/3)", "Valor": ms(costo.parametros_C1, 0)},
    {"Métrica": "Parámetros C2 (red única)", "Valor": ms(costo.parametros_C2, 0)},
    {"Métrica": "ms por recorte C1", "Valor": ms(costo.ms_por_recorte_C1, 2)},
    {"Métrica": "ms por recorte C2", "Valor": ms(costo.ms_por_recorte_C2, 2)},
    {"Métrica": "Minutos de entrenamiento C1", "Valor": ms(costo.min_entrenamiento_C1, 2)},
    {"Métrica": "Minutos de entrenamiento C2", "Valor": ms(costo.min_entrenamiento_C2, 2)},
]
(OUT / "tabla_costo_P3.md").write_text(pd.DataFrame(filas).to_markdown(index=False), encoding="utf-8")

# ---------- Fig 1: F1 por semilla en la prueba ----------
fig, ax = plt.subplots(figsize=(6, 4))
for i, c in enumerate(ORDEN):
    g = prueba[prueba.condicion == c].sort_values("semilla")
    x = np.full(len(g), i) + np.linspace(-0.08, 0.08, len(g))
    ax.scatter(x, g.f1_extremo, s=22, alpha=0.7)
    ax.hlines(g.f1_extremo.mean(), i - 0.2, i + 0.2, color="black", lw=2)
ax.set_xticks(range(3))
ax.set_xticklabels([ETIQUETA[c] for c in ORDEN])
ax.set_ylabel("F1 macro extremo a extremo (prueba)")
ax.set_title("F1 por semilla en la prueba (línea: media)")
ax.grid(axis="y", alpha=0.3)
fig.tight_layout()
fig.savefig(OUT / "fig1_prueba_por_semilla.png", dpi=200)
plt.close(fig)

# ---------- Fig 2: sensibilidad al umbral ----------
lim = pd.read_csv(ARCHIVOS["limites"])
sens = lim[lim.analisis == "sensibilidad umbral"].copy()
sens["umbral"] = sens.variante.str.replace("umbral ", "", regex=False).astype(float)
if len(sens):
    res = sens.groupby("umbral")[["C1", "C3", "C2"]].agg(["mean", "std"])
    fig, ax = plt.subplots(figsize=(6, 4))
    for c in ["C1", "C3"]:
        m, s = res[(c, "mean")], res[(c, "std")]
        ax.plot(res.index, m, marker="o", label=ETIQUETA[c])
        ax.fill_between(res.index, m - s, m + s, alpha=0.15)
    ax.axhline(res[("C2", "mean")].iloc[0], ls="--", color="gray", label="C2 (sin umbral)")
    ax.axvline(0.5, ls=":", color="black", lw=1)
    ax.set_xlabel("Umbral de la red 1")
    ax.set_ylabel("F1 macro extremo a extremo (validación)")
    ax.set_title("Sensibilidad al umbral de la red 1")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_sensibilidad_umbral.png", dpi=200)
    plt.close(fig)

# ---------- Fig 3: ablación y perturbaciones ----------
otros = lim[lim.analisis != "sensibilidad umbral"]
if len(otros):
    res = otros.groupby(["analisis", "variante"])[["C1", "C3", "C2"]].mean()
    etiquetas = [f"{a}: {v}" for a, v in res.index]
    y = np.arange(len(res))
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(res) + 1.5))
    ancho = 0.27
    for k, c in enumerate(ORDEN):
        ax.barh(y + (k - 1) * ancho, res[c], height=ancho, label=ETIQUETA[c])
    ax.set_yticks(y)
    ax.set_yticklabels(etiquetas, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("F1 macro extremo a extremo (validación, media de semillas)")
    ax.set_title("Ablación con oráculo y perturbaciones controladas")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_limites.png", dpi=200)
    plt.close(fig)

# ---------- P3 contra P2 en validación (mismo entrenamiento, mismas semillas) ----------
if P2.exists():
    p2 = pd.read_csv(P2)
    p3v = lim[(lim.analisis == "perturbación") & (lim.variante == "sin perturbar")]
    filas = []
    for c in ORDEN:
        a = p2[p2.condicion == c].set_index("semilla").f1_extremo
        b = p3v.set_index("semilla")[c]
        comunes = a.index.intersection(b.index)
        d = b[comunes] - a[comunes]
        filas.append({"Condición": ETIQUETA[c], "P2 validación": ms(a[comunes]),
                      "P3 validación (rerun)": ms(b[comunes]),
                      "Diferencia media P3 − P2": f"{d.mean():+.4f}",
                      "Máx. |dif| por semilla": f"{d.abs().max():.4f}", "Semillas": len(comunes)})
    (OUT / "tabla_P3_vs_P2_validacion.md").write_text(pd.DataFrame(filas).to_markdown(index=False), encoding="utf-8")

# ---------- Fig 4: matrices de confusión en la prueba ----------
CATEG = ["sin falla"] + [f"{t}-{g}" for t in ["grieta", "erosion", "impacto"] for g in ["leve", "moderada", "grave"]]
pred = pd.read_csv(ARCHIVOS["predicciones"])
fig, axs = plt.subplots(1, 3, figsize=(16, 5.4))
for ax, c in zip(axs, ORDEN):
    g = pred[pred.condicion == c]
    m = np.zeros((10, 10), int)
    np.add.at(m, (g.real.to_numpy(), g.predicha.to_numpy()), 1)
    mn = m / np.maximum(m.sum(1, keepdims=True), 1)
    ax.imshow(mn, cmap="Blues", vmin=0, vmax=1)
    for i in range(10):
        for j in range(10):
            if m[i, j]:
                ax.text(j, i, m[i, j], ha="center", va="center", fontsize=6,
                        color="white" if mn[i, j] > 0.5 else "black")
    ax.set_xticks(range(10)); ax.set_yticks(range(10))
    ax.set_xticklabels(CATEG, rotation=60, ha="right", fontsize=7)
    ax.set_yticklabels(CATEG if c == ORDEN[0] else [""] * 10, fontsize=7)
    ax.set_title(ETIQUETA[c], fontsize=10)
    ax.set_xlabel("Predicha")
axs[0].set_ylabel("Real")
fig.suptitle("Matrices de confusión en la prueba (conteos sumados en 10 semillas; color = proporción por fila)", fontsize=10)
fig.tight_layout()
fig.savefig(OUT / "fig4_matriz_confusion_prueba.png", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---------- Tabla: confusiones más frecuentes ----------
filas = []
for c in ORDEN:
    g = pred[(pred.condicion == c) & (pred.real != pred.predicha)]
    top = g.groupby(["real", "predicha"]).size().sort_values(ascending=False).head(5)
    total = (pred.condicion == c).sum()
    for (r, q), n in top.items():
        filas.append({"Condición": ETIQUETA[c], "Real": CATEG[r], "Predicha": CATEG[q],
                      "Casos (10 semillas)": int(n), "% de predicciones": f"{100 * n / total:.1f}"})
(OUT / "tabla_fallos_frecuentes_P3.md").write_text(pd.DataFrame(filas).to_markdown(index=False), encoding="utf-8")

# ---------- Fig 5: ejemplos de fallo (C3, la propuesta) ----------
imgs = np.load(ARCHIVOS["imagenes"])          # RGB, mismo formato que IMAGENES de P2
g = pred[pred.condicion == "C3"]
mal = g[g.real != g.predicha]
err = mal.groupby("id").agg(real=("real", "first"), fallos=("predicha", "size"),
                            predicha=("predicha", lambda x: x.mode().iloc[0]))   # predicción errónea más frecuente
err = err.sort_values("fallos", ascending=False)
# un ejemplo por categoría real, empezando por los que fallan en más semillas
ejemplos = err.groupby("real", sort=False).head(1).head(8)
if len(ejemplos):
    n = len(ejemplos); cols = min(4, n); filas_f = int(np.ceil(n / cols))
    fig, axs = plt.subplots(filas_f, cols, figsize=(3.2 * cols, 4.0 * filas_f), squeeze=False)
    for ax in axs.ravel():
        ax.axis("off")
    for ax, (i, r) in zip(axs.ravel(), ejemplos.iterrows()):
        ax.imshow(imgs[int(i)])
        ax.set_title(f"Real: {CATEG[int(r.real)]}\nPredicha: {CATEG[int(r.predicha)]}\n"
                     f"error en {int(r.fallos)}/10 semillas", fontsize=8)
    fig.suptitle("Ejemplos de fallo de C3 (cascada + LVQ1) en la prueba", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_ejemplos_fallo.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

print("Listo. Archivos en resultados/paper/:")
for p in sorted(OUT.iterdir()):
    print(" -", p.name)
