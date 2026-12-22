"""Paso 2 de la copia: el volumen de cada nota.

Ajusta la presión del gesto de cada nota (mu_n) para que el nivel de cada nota respecto del silbido sea el del canto
real. El silbido queda fijo en 6 (es la referencia). La fuente crece con la presión, así que en cada vuelta
mu_n *= 10^(diferencia/20), acotada a 0.4 a 6. Cuatro vueltas.

    python copiar/ajustar_presiones.py A     -> imprime la tupla PRESION_A que va en cowbird/canto.py"""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
sys.path.insert(0, str(AQUI))
from cowbird import canto                    # noqa: E402
from cowbird.oyente import SR, real, a_48k   # noqa: E402
import medir_notas as mn                     # noqa: E402


def niveles(y, cajas):
    return np.array([mn.medir(y, t0, t1, f1, f2)[3].max() for (_, _, _, t0, t1, f1, f2) in cajas])


def nota_de_caja(notas, caja, desf):
    """Índice de la nota del mismo lado que más se solapa con la caja."""
    _, _, lado, t0, t1, _, _ = caja
    sol = [max(0, min(t1 + desf, n.t + n.dur) - max(t0 + desf, n.t)) if n.lado == lado else -1 for n in notas]
    return int(np.argmax(sol))


def ajustar(tipo, vueltas=4):
    par = canto.parametros_canonicos(tipo)
    desf = canto.DESFASE[tipo]
    cajas = [c for c in mn.CAJAS if c[0] == tipo]
    ref = niveles(real(tipo), cajas)
    ref -= ref.max()
    notas = sorted(par.notas, key=lambda n: n.t)
    idx = [nota_de_caja(notas, c, desf) for c in cajas]
    fijas = {i for i, c in zip(idx, cajas) if c[1].startswith("silbido")}
    for v in range(vueltas + 1):
        y, _ = canto.sintetizar(replace(par, notas=notas))
        lv = niveles(a_48k(y)[int(desf * SR):], cajas)
        dif = ref - (lv - lv.max())
        print(f"vuelta {v}: error medio {np.mean(np.abs(dif)):.1f} dB, máximo {np.max(np.abs(dif)):.1f} dB")
        if v == vueltas:
            break
        for i in set(idx) - fijas:
            d = np.mean([dif[j] for j in range(len(cajas)) if idx[j] == i])
            notas[i] = replace(notas[i], presion=float(np.clip(notas[i].presion * 10 ** (d / 20), 0.4, 6.0)))
    print(f"PRESION_{tipo} = (" + ", ".join(f"{n.presion:.2f}" for n in notas) + ")   # en orden temporal")
    return notas


if __name__ == "__main__":
    ajustar(sys.argv[1] if len(sys.argv) > 1 else "A")
