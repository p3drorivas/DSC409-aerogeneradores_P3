"""Genera notebooks/03_artefacto_v3.0.ipynb a partir de src/artefacto_v3.py (celdas separadas por '# %%')."""
import json, re, sys
from pathlib import Path
raiz = Path(__file__).resolve().parent.parent
texto = (raiz / "src" / "artefacto_v3.py").read_text(encoding="utf-8")
celdas = []
for bloque in re.split(r"^# %%", texto, flags=re.M)[1:]:
    cabecera, _, cuerpo = bloque.partition("\n")
    if "[markdown]" in cabecera:
        lineas = [re.sub(r"^# ?", "", l) for l in cuerpo.strip("\n").split("\n")]
        celdas.append({"cell_type": "markdown", "metadata": {}, "source": "\n".join(lineas)})
    else:
        celdas.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": cuerpo.strip("\n")})
for c in celdas:
    s = c["source"].split("\n"); c["source"] = [l + "\n" for l in s[:-1]] + [s[-1]]
nb = {"cells": celdas, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}, "accelerator": "GPU", "colab": {"provenance": []}}, "nbformat": 4, "nbformat_minor": 5}
(raiz / "notebooks" / "03_artefacto_v3.0.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(len(celdas), "celdas")
