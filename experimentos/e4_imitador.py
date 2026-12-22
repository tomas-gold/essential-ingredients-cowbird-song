"""Experimento 4: un imitador. ¿BirdNET confunde con un tordo a otra especie que copia su silbido?

Pasos:
  1. tomar una grabación de sinsonte (Mimus polyglottos, XC321902, R. E. Webster) cuyo autor anota imitaciones de
     tordo a los 3:39.5 y 4:07.5;
  2. puntuar toda la grabación en ventanas de 3 s que avanzan de a 0.5 s;
  3. ver en qué ventanas el tordo pasa el umbral (logit >= 0) y si coinciden con las imitaciones anotadas.

    python experimentos/e4_imitador.py     -> resultados/imitador.csv"""
import csv
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ))
from cowbird import oyente   # noqa: E402

PASO = 0.5


def main():
    y = oyente.cargar(next((oyente.AUDIO / "completos").glob("XC321902.*")))
    p = int(PASO * oyente.SR)
    inicios = range(0, len(y) - oyente.VENTANA, p)
    L = oyente.logits(np.stack([y[i:i + oyente.VENTANA] for i in inicios]))
    i_ater = oyente.etiquetas().index(oyente.CLASE)
    with open(RAIZ / "resultados" / "imitador.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["inicio_s", "logit_tordo", "top1"])
        for i, l in zip(inicios, L):
            w.writerow([f"{i / oyente.SR:.1f}", f"{l[i_ater]:.2f}", oyente.etiquetas()[int(l.argmax())]])
    la = L[:, i_ater]
    print(f"{(la >= 0).sum()} de {len(la)} ventanas reconocidas como tordo")
    for j in np.where(la >= 0)[0]:
        print(f"  {j * PASO:6.1f} s  logit {la[j]:.2f}  top1 {oyente.etiquetas()[int(L[j].argmax())]}")


if __name__ == "__main__":
    main()
