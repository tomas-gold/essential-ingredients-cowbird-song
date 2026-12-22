"""Paso 1 de la copia: medir las notas del canto real.

Cada nota se marca a mano con una caja (t0, t1, f1, f2) sobre el espectrograma del recorte. Dentro de la caja se sigue
el pico espectral (STFT de 512 muestras, paso 0.5 ms) y la nota es el tramo a menos de 20 dB de su máximo. Salen el
inicio, la duración, la f0 (5 puntos; el silbido, cada 5 ms) y el nivel de cada nota.

    python copiar/medir_notas.py      -> copiar/notas_reales.csv y copiar/contornos_reales.csv

Con eso se escribe a mano la partitura de cowbird/canto.py (_canto_A ... _canto_E): lado, t, dur y f0 de cada
nota; el silbido con su contorno completo."""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import signal

AQUI = Path(__file__).resolve().parent
sys.path.insert(0, str(AQUI.parent))
from cowbird.oyente import SR, real   # noqa: E402

# (canto, etiqueta, lado, t0, t1, f1, f2): cajas tomadas del espectrograma de cada recorte
CAJAS = [
    # XC645459_01 (canto A)
    ("A", "c1 I", "I", 0.145, 0.185, 1500, 2100),
    ("A", "c1 I", "I", 0.195, 0.232, 850, 1250),
    ("A", "c1 D", "D", 0.205, 0.255, 2000, 2700),
    ("A", "c2 D", "D", 0.375, 0.408, 2000, 2600),
    ("A", "c2 I", "I", 0.400, 0.440, 1100, 1450),
    ("A", "c3 D", "D", 0.472, 0.508, 2600, 3200),
    ("A", "c3 I", "I", 0.495, 0.535, 1300, 1750),
    ("A", "c3 D", "D", 0.508, 0.556, 3300, 4100),
    ("A", "ipu D", "D", 0.535, 0.660, 10700, 11500),
    ("A", "c4 D", "D", 0.670, 0.708, 2600, 3100),
    ("A", "c4 I", "I", 0.692, 0.730, 1450, 1900),
    ("A", "c4 D", "D", 0.704, 0.765, 3300, 4100),
    ("A", "silbido D", "D", 0.728, 1.060, 4800, 11600),
    # XC542581_00 (canto B)
    ("B", "c1 I", "I", 0.020, 0.046, 1300, 1800),
    ("B", "c1 D", "D", 0.040, 0.070, 1900, 2400),
    ("B", "c1 I", "I", 0.050, 0.075, 900, 1250),
    ("B", "c1 D", "D", 0.070, 0.100, 2500, 3200),
    ("B", "c1 I", "I", 0.080, 0.110, 500, 850),
    ("B", "c2 D", "D", 0.215, 0.260, 2050, 2600),
    ("B", "c2 I", "I", 0.235, 0.285, 550, 1550),
    ("B", "c3 D", "D", 0.305, 0.340, 2550, 3200),
    ("B", "c3 I", "I", 0.325, 0.346, 1300, 1950),
    ("B", "c3 I", "I", 0.344, 0.375, 900, 2450),
    ("B", "ipu D", "D", 0.355, 0.460, 10000, 10900),
    ("B", "c4 D", "D", 0.485, 0.520, 2100, 2650),
    ("B", "c4 I", "I", 0.505, 0.540, 1150, 1600),
    ("B", "c4 D", "D", 0.520, 0.545, 3000, 3700),
    ("B", "c4 I", "I", 0.535, 0.630, 650, 1450),
    ("B", "silbido D", "D", 0.545, 0.660, 7500, 10600),
    ("B", "silbido D", "D", 0.655, 0.760, 7000, 8800),
    ("B", "silbido D", "D", 0.740, 0.870, 8800, 10400),
    # XC408771_01 (canto C)
    ("C", "c1 D", "D", 0.008, 0.035, 2200, 2800),
    ("C", "c1 D", "D", 0.042, 0.080, 1900, 2400),
    ("C", "c1 D", "D", 0.092, 0.118, 2600, 3200),
    ("C", "c1 I", "I", 0.112, 0.145, 1250, 1800),
    ("C", "c2 D", "D", 0.252, 0.305, 2000, 2500),
    ("C", "c2 I", "I", 0.270, 0.295, 800, 1200),
    ("C", "c3 D", "D", 0.328, 0.365, 2700, 3300),
    ("C", "c3 I", "I", 0.345, 0.375, 1000, 1400),
    ("C", "ipu D", "D", 0.375, 0.420, 10000, 11400),
    ("C", "c4 D", "D", 0.478, 0.520, 2000, 2450),
    ("C", "c4 I", "I", 0.498, 0.525, 850, 1300),
    ("C", "c4 D", "D", 0.515, 0.545, 2450, 3000),
    ("C", "c4 I", "I", 0.535, 0.560, 1050, 1400),
    ("C", "silbido D", "D", 0.552, 0.625, 3300, 4900),
    ("C", "silbido D", "D", 0.660, 0.935, 6000, 10500),
    # XC999447_03 (canto D)
    ("D", "c1 I", "I", 0.050, 0.088, 1300, 1800),
    ("D", "c1 D", "D", 0.080, 0.112, 1900, 2800),
    ("D", "c1 I", "I", 0.095, 0.118, 1050, 1450),
    ("D", "c1 I", "I", 0.105, 0.132, 600, 950),
    ("D", "c2 D", "D", 0.230, 0.272, 1900, 2600),
    ("D", "c2 I", "I", 0.258, 0.292, 950, 1350),
    ("D", "c2 D", "D", 0.308, 0.345, 2600, 3400),
    ("D", "c2 I", "I", 0.320, 0.356, 1250, 1700),
    ("D", "c2 D", "D", 0.345, 0.378, 2000, 2700),
    ("D", "ipu D", "D", 0.378, 0.445, 10700, 12000),
    ("D", "c3 D", "D", 0.508, 0.548, 1900, 2600),
    ("D", "c3 I", "I", 0.528, 0.562, 600, 1100),
    ("D", "c3 D", "D", 0.558, 0.592, 2600, 3400),
    ("D", "c3 I", "I", 0.570, 0.602, 1300, 1900),
    ("D", "silbido D", "D", 0.590, 0.722, 8800, 11800),
    ("D", "silbido D", "D", 0.722, 0.752, 6300, 8800),
    ("D", "silbido D", "D", 0.755, 0.840, 9800, 11200),
    # XC767182_02 (canto E)
    ("E", "c1 I", "I", 0.025, 0.055, 1700, 2100),
    ("E", "c1 I", "I", 0.035, 0.065, 700, 1100),
    ("E", "c1 D", "D", 0.048, 0.080, 2800, 3400),
    ("E", "c1 I", "I", 0.072, 0.095, 1250, 1700),
    ("E", "c1 I", "I", 0.088, 0.115, 450, 800),
    ("E", "c2 D", "D", 0.190, 0.220, 2000, 2500),
    ("E", "c2 I", "I", 0.212, 0.245, 900, 1350),
    ("E", "c2 I", "I", 0.232, 0.265, 400, 750),
    ("E", "c2 D", "D", 0.262, 0.295, 2750, 3400),
    ("E", "c2 I", "I", 0.282, 0.315, 1200, 1700),
    ("E", "ipu D", "D", 0.300, 0.470, 10200, 11000),
    ("E", "c3 D", "D", 0.440, 0.472, 2000, 2500),
    ("E", "c3 I", "I", 0.455, 0.485, 800, 1250),
    ("E", "c3 D", "D", 0.472, 0.505, 2800, 3600),
    ("E", "c3 I", "I", 0.490, 0.530, 1500, 1950),
    ("E", "c3 I", "I", 0.500, 0.530, 450, 800),
    ("E", "silbido D", "D", 0.555, 0.940, 6000, 9800),
]


def medir(x, t0, t1, f1, f2):
    """Sigue el pico espectral dentro de la caja. Devuelve inicio, fin, f0, nivel (dB) y tiempos de la nota."""
    f, t, Z = signal.stft(x, SR, window="hann", nperseg=512, noverlap=512 - 24, boundary=None)
    M = np.abs(Z)
    mf = (f >= f1) & (f <= f2)
    mt = (t >= t0) & (t <= t1)
    sub = M[mf][:, mt]
    a = 20 * np.log10(sub.max(0) + 1e-12)
    fk = f[mf][sub.argmax(0)]
    tt = t[mt]
    on = a > a.max() - 20
    i0, i1 = np.argmax(on), len(on) - 1 - np.argmax(on[::-1])
    return tt[i0], tt[i1], fk[i0:i1 + 1], a[i0:i1 + 1], tt[i0:i1 + 1]


def main():
    filas, cont, cache = [], [], {}
    for canto, et, lado, t0, t1, f1, f2 in CAJAS:
        x = cache.setdefault(canto, real(canto))
        ton, toff, fk, a, tt = medir(x, t0, t1, f1, f2)
        for k in range(0, len(tt), 10):           # contorno cada 5 ms
            cont.append([canto, et, f"{tt[k]:.4f}", f"{fk[k]:.0f}", f"{a[k]:.1f}"])
        suave = np.convolve(np.pad(fk, 1, mode="edge"), np.ones(3) / 3, "valid")
        q = np.interp(np.linspace(0, 1, 5), np.linspace(0, 1, len(fk)), suave)
        filas.append([canto, et, lado, f"{ton:.4f}", f"{toff - ton:.4f}"] + [f"{v:.0f}" for v in q]
                     + [f"{a.max():.1f}"])
    ref = {}
    for fl in filas:
        ref[fl[0]] = max(ref.get(fl[0], -999), float(fl[-1]))
    with open(AQUI / "notas_reales.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["canto", "nota", "lado", "t_ini_s", "dur_s", "f0_0", "f0_25", "f0_50", "f0_75", "f0_100",
                    "nivel_rel_dB"])
        for fl in filas:
            fl[-1] = f"{float(fl[-1]) - ref[fl[0]]:.1f}"
            w.writerow(fl)
    with open(AQUI / "contornos_reales.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["canto", "nota", "t_s", "f0_Hz", "nivel_dB"])
        w.writerows(cont)
    print(len(filas), "notas ->", AQUI / "notas_reales.csv")


if __name__ == "__main__":
    main()
