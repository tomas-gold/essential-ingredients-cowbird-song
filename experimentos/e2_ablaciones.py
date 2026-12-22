"""Experimento 2: ablaciones. ¿Qué pasa si un ingrediente directamente no está?

Pasos, para cada canto copiado:
  1. armar 30 variantes: sacar una pieza del modelo (válvula, tracto, una fuente, el ataque abrupto), sacar una
     parte del canto (silbido, clusters, IPU), deformar el contorno del silbido, tocar los clusters o el orden;
  2. sintetizar cada una con 4 semillas y puntuarla;
  3. un ingrediente es necesario si sin él el canto deja de ser reconocido (logit < 0).

    python experimentos/e2_ablaciones.py     -> resultados/ablaciones.csv"""
import csv
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from cowbird import variantes as v   # noqa: E402

SV, ST, UD = dict(sin_valvula=True), dict(sin_tracto=True), dict(una_fuente="D")


def ablaciones(tipo):
    """(grupo, nombre, par, post)."""
    P = lambda **kw: v.base(tipo, **kw)
    c = lambda m: v.contorno_silbido(P(), m)
    return [
        ("referencia", "copia", P(), None),
        ("modelo", "sin válvula", P(**SV), None),
        ("modelo", "una fuente (todo a la izquierda)", P(una_fuente="I"), None),
        ("modelo", "una fuente (todo a la derecha)", P(**UD), None),
        ("modelo", "sin tracto", P(**ST), None),
        ("modelo", "sin ataque abrupto (envolvente simétrica)", P(envolvente_simetrica=True), None),
        ("modelo", "sin válvula + sin tracto", P(**SV, **ST), None),
        ("modelo", "sin válvula + una fuente", P(**SV, **UD), None),
        ("modelo", "sin tracto + una fuente", P(**ST, **UD), None),
        ("modelo", "sin válvula + sin tracto + una fuente", P(**SV, **ST, **UD), None),
        ("modelo", "mínimo: sin válvula, tracto ni 2 fuentes; clusters f0 cte.",
         v.clusters_f0_constante(P(**SV, **ST, **UD)), None),
        ("partes", "sin silbido", P(), "sin_silbido"),
        ("partes", "solo silbido", P(), "solo_silbido"),
        ("partes", "solo silbido, sin válvula ni tracto", P(**SV, **ST), "solo_silbido"),
        ("partes", "solo clusters (sin IPU ni silbido)", v.sin_ipu(P()), "sin_silbido"),
        ("partes", "sin IPU", v.sin_ipu(P()), None),
        ("silbido", "sin el arranque alto", c("sin_arranque_alto"), None),
        ("silbido", "solo el arranque alto y la caída", c("solo_arranque_alto"), None),
        ("silbido", "arranque bajado a la f0 de después", c("arranque_bajado"), None),
        ("silbido", "sin la caída (dos notas)", c("sin_caida"), None),
        ("silbido", "contorno suavizado (sin saltos)", c("suavizado"), None),
        ("silbido", "rampa lineal inicio-fin", c("rampa_lineal"), None),
        ("silbido", "rampa 6.2-9 kHz", c("rampa_6_9kHz"), None),
        ("silbido", "tono constante", c("tono_constante"), None),
        ("silbido", "contorno invertido", c("invertido"), None),
        ("clusters", "clusters con f0 constante", v.clusters_f0_constante(P()), None),
        ("clusters", "clusters todos a la izquierda (sin alternancia)", v.clusters_un_lado(P(), "I"), None),
        ("clusters", "clusters todos a la derecha", v.clusters_un_lado(P(), "D"), None),
        ("clusters", "lados de los clusters intercambiados", P(alternancia="invertida"), None),
        ("orden", "orden de las notas invertido", v.partitura_invertida(P()), None),
        ("orden", "audio invertido en el tiempo", P(), "invertido"),
    ]


def main():
    tareas = [dict(par=par, post=post, tipo=t, clave=(t, g, nom))
              for t in v.CANTOS for g, nom, par, post in ablaciones(t)]
    res = v.correr(tareas, etiqueta="e2")
    with open(RAIZ / "resultados" / "ablaciones.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["canto", "grupo", "variante", "logit_m", "logit_ruido_m", "top1"])
        for r in res:
            m, mr = v.media(r)
            w.writerow(list(r["clave"]) + [f"{m:.2f}", f"{mr:.2f}", r["top1"]])


if __name__ == "__main__":
    main()
