"""Experimento 0, control: ¿BirdNET reconoce los cantos reales y sus copias?

Pasos: (1) puntuar el recorte real de cada canto; (2) sintetizar la copia con 4 semillas y puntuarla (limpia y con
fondo a SNR 20 dB). Reconocido = logit >= 0.

    python experimentos/e0_copias.py     -> resultados/copias.csv"""
import csv
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from cowbird import oyente, variantes as v   # noqa: E402


def main():
    reales = oyente.puntuar([oyente.real(c) for c in v.CANTOS])
    copias = v.correr([dict(par=v.base(c), tipo=c, clave=c) for c in v.CANTOS], etiqueta="e0")
    with open(RAIZ / "resultados" / "copias.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["canto", "logit_real", "logit_copia", "logit_copia_ruido", "top1_copia"])
        for c, re, co in zip(v.CANTOS, reales, copias):
            m, mr = v.media(co)
            w.writerow([c, f"{re['logit']:.2f}", f"{m:.2f}", f"{mr:.2f}", co["top1"]])
            print(f"{c}: real {re['logit']:.2f}   copia {m:.2f} (con ruido {mr:.2f})   {co['top1']}")


if __name__ == "__main__":
    main()
