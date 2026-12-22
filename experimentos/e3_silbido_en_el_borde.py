"""Experimento 3: el silbido en el borde. Si el silbido apenas alcanza, ¿deciden los demás ingredientes?

Pasos, para cada canto copiado:
  1. bajar la f0 del silbido hasta el borde inferior de su ventana: el factor donde el barrido del experimento 1 da
     logit 0.5 (se interpola en resultados/barridos.csv);
  2. desde ese canto, repetir las ablaciones que no tocan el silbido y cambiar por un factor 2 los parámetros de la
     válvula, la respiración y los clusters (4 semillas cada una);
  3. un cambio DECIDE EN EL BORDE si baja el logit más de 1 respecto del canto en el borde, en 3 de los 5 cantos.

    python experimentos/e3_silbido_en_el_borde.py     -> resultados/silbido_en_el_borde.csv"""
import csv
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from cowbird import variantes as v   # noqa: E402

OBJETIVO = 0.5
SV, ST, UD = dict(sin_valvula=True), dict(sin_tracto=True), dict(una_fuente="D")


def borde(tipo):
    """Factor de f0 del silbido (< 1) donde el logit cruza OBJETIVO, bajando desde el valor copiado."""
    filas = [r for r in csv.DictReader(open(RAIZ / "resultados" / "barridos.csv", encoding="utf-8"))
             if r["canto"] == tipo and r["parametro"] == "factor_f0_silbido"]
    x = np.array([float(r["valor"]) for r in filas])
    l = np.array([float(r["logit_m"]) for r in filas])
    for i in range(np.searchsorted(x, 1.0) - 1, 0, -1):
        if l[i] >= OBJETIVO > l[i - 1]:
            return float(x[i - 1] + (OBJETIVO - l[i - 1]) * (x[i] - x[i - 1]) / (l[i] - l[i - 1]))
    raise ValueError(f"{tipo}: el barrido no cruza {OBJETIVO}")


def cambios(tipo, fs):
    """(nombre, par, post), todos con el silbido en el borde."""
    P = lambda **kw: v.factor_f0_tipo(v.base(tipo, **kw), ("silbido",), fs)
    c0 = v.base(tipo)
    out = [
        ("borde", P(), None),
        ("sin clusters (-40 dB)", P(), ("ganancia_clusters", -40.0)),
        ("clusters -6 dB", P(), ("ganancia_clusters", -6.0)),
        ("clusters +6 dB", P(), ("ganancia_clusters", 6.0)),
        ("sin IPU", v.sin_ipu(P()), None),
        ("sin válvula", P(**SV), None),
        ("sin tracto", P(**ST), None),
        ("una fuente (todo a la derecha)", P(**UD), None),
        ("una fuente (todo a la izquierda)", P(una_fuente="I"), None),
        ("sin ataque abrupto (envolvente simétrica)", P(envolvente_simetrica=True), None),
        ("mínimo", v.clusters_f0_constante(P(**SV, **ST, **UD)), None),
        ("clusters f0 constante", v.clusters_f0_constante(P()), None),
        ("clusters todos a la izquierda (sin alternancia)", v.clusters_un_lado(P(), "I"), None),
        ("clusters todos a la derecha", v.clusters_un_lado(P(), "D"), None),
        ("lados intercambiados", P(alternancia="invertida"), None),
    ]
    for fac in (0.5, 2.0):
        out += [
            (f"f0 clusters x{fac}", v.factor_f0_tipo(P(), ("cluster",), fac), None),
            (f"magnitud válvula x{fac}", P(magnitud_compuerta=c0.magnitud_compuerta * fac), None),
            (f"liberación x{fac}", P(tau_liberacion=c0.tau_liberacion * fac), None),
            (f"presión x{fac}", P(escala_presion=c0.escala_presion * fac), None),
            (f"c_q x{fac}", P(c_q=c0.c_q * fac), None),
            (f"b0 x{fac}", P(b0=c0.b0 * fac), None),
        ]
    return out


def main():
    tareas = []
    for t in v.CANTOS:
        fs = borde(t)
        print(t, "factor del silbido en el borde:", round(fs, 3))
        tareas += [dict(par=par, post=post, tipo=t, clave=(t, round(fs, 4), nom)) for nom, par, post in cambios(t, fs)]
    res = v.correr(tareas, etiqueta="e3")
    with open(RAIZ / "resultados" / "silbido_en_el_borde.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["canto", "factor_silbido", "variante", "logit_m", "logit_ruido_m"])
        for r in res:
            m, mr = v.media(r)
            w.writerow(list(r["clave"]) + [f"{m:.3f}", f"{mr:.3f}"])


if __name__ == "__main__":
    main()
