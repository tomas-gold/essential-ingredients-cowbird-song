"""Experimento 1: barridos de un parámetro. ¿Cuánto se puede mover cada cantidad antes de perder el tordo?

Pasos, para cada canto copiado y cada uno de los 23 parámetros:
  1. dejar todo en el valor copiado y mover solo ese parámetro, 21 valores en un rango amplio (incluye valores no
     fisiológicos);
  2. sintetizar cada valor con 4 semillas y puntuarlo;
  3. el parámetro DECIDE en un canto si el logit cae debajo de 0 sin alejarse más de un factor 2 del valor copiado
     (+-6 dB en la ganancia de los clusters; cualquier variante en la alternancia). Decide si lo hace en 3 de 5 cantos.

    python experimentos/e1_barridos.py           -> resultados/barridos.csv (y la tabla de cuáles deciden)
    python experimentos/e1_barridos.py --tabla   -> solo la tabla, desde el csv"""
import csv
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from cowbird import variantes as v   # noqa: E402

G, L = np.geomspace, np.linspace
BARRIDOS = {
    # válvula
    "fase_compuerta": L(0, 1, 21),
    "magnitud_compuerta": G(0.1, 8, 21),
    "tau_liberacion": G(1e-5, 2e-2, 21),
    "tau_cierre": G(1e-4, 3e-2, 21),
    # tensión y lados
    "factor_f0_I": G(0.4, 2.5, 21),
    "factor_f0_D": G(0.4, 2.0, 21),
    "factor_f0_clusters": G(0.4, 2.5, 21),
    "factor_f0_silbido": G(0.4, 2.0, 21),
    "tau_tension": np.r_[0, G(1e-4, 2e-2, 20)],
    "escala_solapamiento": L(0, 3, 21),
    "amp_I": G(0.05, 20, 21),
    # respiración y labios
    "escala_presion": G(0.2, 4, 21),
    "forma_presion": G(0.2, 5, 21),
    "c_q": G(5, 125, 21),
    "b0": L(0, 2, 21),
    "ruido_fuerza": G(1e-4, 1, 21),
    # tracto
    "L_traquea": G(0.01, 0.2, 21),
    "r_traquea": L(0, 0.95, 21),
    "fc_reflexion": G(500, 20000, 21),
    # partitura
    "escala_t_clusters": G(0.3, 3, 21),
    "escala_t_silbido": G(0.3, 3, 21),
    "ganancia_clusters_dB": L(-40, 20, 21),
}
CATEGORICOS = {"alternancia": ["normal", "invertida", "todo_I", "todo_D"]}
SALIDA = RAIZ / "resultados" / "barridos.csv"


def valor_copiado(nombre):
    if nombre.startswith(("factor_", "escala_")):
        return 1.0
    if nombre == "ganancia_clusters_dB":
        return 0.0
    return getattr(v.base("A"), nombre)


def se_pierde(x, l, can, lineal=False):
    """¿Cae el logit debajo de 0 dentro de [can/2, 2 can]? (en la ganancia, [-6, +6] dB). Lee también los bordes."""
    lo, hi = (can - 6, can + 6) if lineal else (can / 2, can * 2)
    m = (x >= lo) & (x <= hi)
    if lineal:
        bordes = np.interp([lo, hi], x, l)
    else:
        ok = x > 0
        bordes = np.interp(np.log([lo, hi]), np.log(x[ok]), l[ok])
    return bool((l[m] < 0).any() or (bordes < 0).any())


def tabla():
    filas = list(csv.DictReader(open(SALIDA, encoding="utf-8")))
    print(f"{'parámetro':22s} cantos donde decide")
    for nombre in list(BARRIDOS) + list(CATEGORICOS):
        k = 0
        for c in v.CANTOS:
            r = [f for f in filas if f["canto"] == c and f["parametro"] == nombre]
            if nombre in CATEGORICOS:
                k += any(float(f["logit_m"]) < 0 for f in r)
                continue
            x, l = np.array([(float(f["valor"]), float(f["logit_m"])) for f in r]).T
            can = valor_copiado(nombre)
            if can == 0 and nombre != "ganancia_clusters_dB":     # tau_tension = 0 no tiene factor 2
                continue
            k += se_pierde(x, l, can, lineal=nombre == "ganancia_clusters_dB")
        print(f"{nombre:22s} {k}/5{'   DECIDE' if k >= 3 else ''}")


def main():
    tareas = []
    for c in v.CANTOS:
        for nombre, vals in list(BARRIDOS.items()) + list(CATEGORICOS.items()):
            for x in vals:
                x = x if isinstance(x, str) else float(x)
                par, post = v.aplicar(v.base(c), nombre, x)
                tareas.append(dict(par=par, post=post, tipo=c, clave=(c, nombre, x)))
    res = v.correr(tareas, etiqueta="e1")
    with open(SALIDA, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["canto", "parametro", "valor", "logit_m", "logit_ruido_m"])
        for r in res:
            m, mr = v.media(r)
            w.writerow(list(r["clave"]) + [f"{m:.3f}", f"{mr:.3f}"])
    tabla()


if __name__ == "__main__":
    tabla() if "--tabla" in sys.argv else main()
