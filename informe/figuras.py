"""Figuras del informe. Leen resultados/ y audio/ (descargar_audio.py) y escriben informe/fig_*.pdf.

    python informe/figuras.py"""
import csv
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, NullLocator, FuncFormatter
from scipy import signal

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(RAIZ))
from cowbird import canto, modelo, oyente   # noqa: E402

TINTA, GRIS, VERDE, ROJO = "#263026", "#8a918a", "#5E7A59", "#B5523B"
IZQ, DER = "#2F6DB3", "#D9822B"                       # lado izquierdo y derecho de la siringe
OK = "#e6eee3"                                        # zona reconocida (logit >= 0)
TONOS = dict(zip("ABCDE", ["#1f2a1f", "#3f5e3a", "#6a8f5f", "#a3bf8c", "#c9a227"]))
MAPA = LinearSegmentedColormap.from_list("tinta", ["#ffffff", "#c9d4c5", "#5f7a58", "#1c241c"])
CM = 1 / 2.54
plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif", "Computer Modern Roman", "DejaVu Serif"],
                     "mathtext.fontset": "cm", "font.size": 9, "axes.edgecolor": TINTA, "axes.labelcolor": TINTA,
                     "xtick.color": TINTA, "ytick.color": TINTA, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.7, "xtick.major.width": 0.7,
                     "ytick.major.width": 0.7, "legend.frameon": False})


def leer(nombre):
    with open(RAIZ / "resultados" / nombre, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def sono(ax, y, fs=oyente.SR, t0=0.0, rango=45):
    f, t, S = signal.spectrogram(y, fs, nperseg=512, noverlap=480, window="hann")
    ax.pcolormesh(t + t0, f / 1e3, 10 * np.log10(S / S.max() + 1e-14), cmap=MAPA, vmin=-rango, vmax=0,
                  shading="auto", rasterized=True)
    ax.set_ylim(0, 12)


def guardar(fig, nombre):
    fig.savefig(AQUI / f"{nombre}.pdf")
    plt.close(fig)
    print(nombre)


# ----------------------------------------------------------------------------- 1. el canto
def fig_canto():
    """Canto real B con sus partes marcadas."""
    y = oyente.real("B")
    fig, ax = plt.subplots(figsize=(15 * CM, 5.6 * CM))
    fig.subplots_adjust(left=0.09, right=0.99, bottom=0.19, top=0.97)
    sono(ax, y)
    ax.set_xlim(0, len(y) / oyente.SR)
    ax.set_ylim(0, 13.4)
    ax.set_xlabel("tiempo (s)")
    ax.set_ylabel("frecuencia (kHz)")
    ax.set_yticks([0, 4, 8, 12])
    # (t0, t1, f0, f1, etiqueta, color): caja punteada alrededor de cada parte, etiqueta encima, en blanco
    partes = [(0.015, 0.117, 0.2, 3.8, "cluster", TINTA), (0.213, 0.285, 0.2, 3.8, "cluster", TINTA),
              (0.306, 0.362, 0.2, 3.8, "cluster", TINTA), (0.487, 0.632, 0.2, 3.8, "cluster", TINTA),
              (0.364, 0.420, 9.5, 11.3, "IPU", DER), (0.556, 0.826, 6.6, 11.3, "silbido", ROJO)]
    for a, b, f0, f1, et, col in partes:
        ax.add_patch(plt.Rectangle((a, f0), b - a, f1 - f0, fill=False, ec=col, lw=1, ls=(0, (3, 2))))
        ax.text((a + b) / 2, f1 + 0.25, et, ha="center", va="bottom", color=col, fontsize=8.5)
    guardar(fig, "fig_canto")


# ----------------------------------------------------------------------------- 2. los filtros del tracto
def fig_filtros():
    """Ganancia de la tráquea y de la boca: respuesta al impulso de las mismas funciones que usa sintetizar()."""
    par = canto.parametros_canonicos("B")
    fs = canto.FS * par.nsub
    imp = np.zeros(2 ** 16)
    imp[0] = 1.0
    nT = int(round(2 * par.L_traquea / par.c_sonido * canto.FS)) * par.nsub
    alfa = 1 - np.exp(-2 * np.pi * par.fc_reflexion / fs)
    tr = modelo.traquea(imp, nT, par.r_traquea, alfa)
    sos, _ = modelo.oec_sos(fs, **par.oec)
    bo = signal.sosfilt(sos, imp)
    f = np.fft.rfftfreq(len(imp), 1 / fs) / 1e3
    m = (f >= 0.1) & (f <= 12.5)
    db = lambda x: 20 * np.log10(np.abs(np.fft.rfft(x))[m] + 1e-20)
    g_tr, g_bo = db(tr), db(bo)
    fig, axs = plt.subplots(1, 2, figsize=(15 * CM, 4.6 * CM), sharex=True)
    fig.subplots_adjust(left=0.1, right=0.99, bottom=0.24, top=0.88, wspace=0.28)
    for a, g, tit in ((axs[0], g_tr, "(a) tráquea"), (axs[1], g_bo, "(b) boca")):
        a.plot(f[m], g - g.max(), color=TINTA, lw=1.1)
        a.set_ylim(-30, 3)
        a.set_xlim(0, 12.5)
        a.set_xticks([0, 2, 4, 6, 8, 10, 12])
        a.set_xlabel("frecuencia (kHz)")
        a.set_title(tit, fontsize=8.5, loc="left", pad=3)
    axs[0].set_ylabel("ganancia (dB)")
    guardar(fig, "fig_filtros")


# ----------------------------------------------------------------------------- 3. la partitura
def fig_partitura():
    """Partitura de B, los comandos que produce y el canto sintético."""
    par = canto.parametros_canonicos("B")
    y, s = canto.sintetizar(par)
    t = s["t"]
    ctl = canto.controles(par)
    des = canto.DESFASE["B"]
    fig, axs = plt.subplots(4, 1, figsize=(15 * CM, 12.5 * CM), sharex=True,
                            gridspec_kw=dict(height_ratios=[1.3, 0.6, 0.8, 1.3], hspace=0.38, left=0.09,
                                             right=0.985, top=0.97, bottom=0.08))
    a = axs[0]
    for n in s["notas"]:
        tt = np.linspace(n.t, n.t + n.dur, len(n.f0))
        a.plot(tt, np.array(n.f0) / 1e3, color=IZQ if n.lado == "I" else DER, lw=2.2, solid_capstyle="butt")
    a.set_ylabel("$f_0$ (kHz)")
    a.set_ylim(0, 12)
    a.set_yticks([0, 4, 8, 12])
    a.plot([], [], color=IZQ, lw=2.2, label="lado izquierdo")
    a.plot([], [], color=DER, lw=2.2, label="lado derecho")
    a.legend(loc="upper left", bbox_to_anchor=(0.1, 1.02), fontsize=8, ncol=1)
    a.set_title("(a) notas: $f_0$ y lado", fontsize=8.5, loc="left", pad=2)
    a = axs[1]
    for k, (lado, col) in enumerate((("I", IZQ), ("D", DER))):
        a.fill_between(t, k, k + 0.8, where=ctl["o_" + lado][:-1] > 0.5, color=col, lw=0, step="mid")
    a.set_yticks([0.4, 1.4], ["izq.", "der."])
    a.set_ylim(-0.1, 1.9)
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.set_title("(b) válvula abierta", fontsize=8.5, loc="left", pad=2)
    a = axs[2]
    a.plot(t, s["P"], color=TINTA, lw=1)
    a.set_ylabel(r"$\mu$")
    a.set_ylim(0, 7)
    a.set_title(r"(c) presión del saco $\mu(t)$", fontsize=8.5, loc="left", pad=2)
    a = axs[3]
    sono(a, oyente.a_48k(y))
    a.set_ylabel("frecuencia (kHz)")
    a.set_yticks([0, 4, 8, 12])
    a.set_xlabel("tiempo (s)")
    a.set_title("(d) canto sintético", fontsize=8.5, loc="left", pad=2)
    axs[0].set_xlim(des, par.dur - 0.02)
    guardar(fig, "fig_partitura")


# ----------------------------------------------------------------------------- 4. los cinco cantos
def fig_copias():
    cop = {r["canto"]: r for r in leer("copias.csv")}
    fig, axs = plt.subplots(2, 5, figsize=(16 * CM, 6.4 * CM), sharey=True,
                            gridspec_kw=dict(wspace=0.08, hspace=0.32, left=0.075, right=0.99, top=0.9,
                                             bottom=0.14))
    for j, c in enumerate("ABCDE"):
        yr = oyente.real(c)
        ys, _ = canto.sintetizar(canto.parametros_canonicos(c))
        ys = oyente.a_48k(ys)[int(canto.DESFASE[c] * oyente.SR):]
        for i, (y, l) in enumerate(((yr, cop[c]["logit_real"]), (ys, cop[c]["logit_copia"]))):
            a = axs[i, j]
            sono(a, y)
            a.set_xlim(0, 1.0)
            a.set_xticks([0, 0.5], ["0", "0.5"] if i == 1 else [])
            a.text(0.03, 0.95, rf"$\ell={float(l):.1f}$", transform=a.transAxes, ha="left", va="top", fontsize=8,
                   color=VERDE, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
            if i == 0:
                a.set_title(c, fontsize=10, color=TINTA, pad=3)
        axs[0, 0].set_yticks([0, 4, 8, 12])
    axs[0, 0].set_ylabel("real\nkHz", fontsize=8.5)
    axs[1, 0].set_ylabel("copia\nkHz", fontsize=8.5)
    fig.text(0.53, 0.02, "tiempo (s)", ha="center")
    guardar(fig, "fig_copias")


# ----------------------------------------------------------------------------- 6a. barridos
SEL = [("factor_f0_silbido", r"frecuencia del silbido ($\times$)", 1, 1, [0.5, 1, 2]),
       ("escala_t_silbido", r"duración del silbido ($\times$)", 1, 1, [0.5, 1, 2]),
       ("L_traquea", "largo de la tráquea (cm)", 100, 5, [1, 2.5, 5, 10, 20])]


def fig_barridos():
    d = leer("barridos.csv")
    fig, axs = plt.subplots(1, 3, figsize=(16 * CM, 5.4 * CM), sharey=True,
                            gridspec_kw=dict(wspace=0.12, left=0.085, right=0.99, top=0.86, bottom=0.21))
    for a, (p, tit, esc, can, tk) in zip(axs, SEL):
        a.axhspan(0, 8, color=OK, lw=0, zorder=0)
        a.axvspan(can / 2, can * 2, color="#dbe6f3", lw=0, zorder=0.5, alpha=0.8)
        a.axhline(0, color=TINTA, lw=0.7, zorder=1)
        a.axvline(can, color=TINTA, lw=0.7, ls=(0, (2, 2)), zorder=1)
        k = 0
        for c in "ABCDE":
            g = sorted((float(r["valor"]) * esc, float(r["logit_m"])) for r in d if r["canto"] == c and r["parametro"] == p)
            x, l = np.array(g).T
            a.plot(x, l, color=TONOS[c], lw=1.2, zorder=2, label=c)
            m = (x >= can / 2) & (x <= can * 2)
            k += bool((l[m] < 0).any() or (np.interp(np.log([can / 2, can * 2]), np.log(x), l) < 0).any())
        a.set_title(f"decide en {k} de 5" if k >= 3 else f"no decide ({k} de 5)", fontsize=9,
                    color=ROJO if k >= 3 else GRIS, loc="left", pad=4)
        a.set_xscale("log")
        a.xaxis.set_major_locator(FixedLocator(tk))
        a.xaxis.set_minor_locator(NullLocator())
        a.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        a.set_xlabel(tit)
        a.set_ylim(-9.5, 7)
        a.set_yticks([-8, -4, 0, 4])
    axs[0].set_ylabel(r"logit $\ell$")
    axs[2].legend(loc="lower right", fontsize=7.5, ncol=5, handlelength=1, columnspacing=0.8)
    guardar(fig, "fig_barridos")


# ----------------------------------------------------------------------------- 6b-c. ablaciones
ABL = [("copia", "copia", "borde"),
       ("sin tracto", "sin tracto", "sin tracto"),
       ("una sola fuente", "una fuente (todo a la izquierda)", "una fuente (todo a la izquierda)"),
       ("sin alternancia", "clusters todos a la izquierda (sin alternancia)",
        "clusters todos a la izquierda (sin alternancia)"),
       ("sin ataque abrupto", "sin ataque abrupto (envolvente simétrica)", "sin ataque abrupto (envolvente simétrica)"),
       ("sin válvula", "sin válvula", "sin válvula"),
       ("sin IPU", "sin IPU", "sin IPU"),
       ("sin clusters", "solo silbido", "sin clusters (-40 dB)"),
       ("silbido de tono constante", "tono constante", None),
       ("sin silbido", "sin silbido", None)]


def fig_ablaciones():
    a1, a2 = leer("ablaciones.csv"), leer("silbido_en_el_borde.csv")
    fig, axs = plt.subplots(1, 2, figsize=(15 * CM, 7 * CM), sharey=True,
                            gridspec_kw=dict(wspace=0.08, left=0.3, right=0.99, top=0.9, bottom=0.15))
    n = len(ABL)
    for j, a in enumerate(axs):
        a.axvspan(0, 9, color=OK, lw=0, zorder=0)
        a.axvline(0, color=TINTA, lw=0.7, zorder=1)
        for i, (_, v1, v2) in enumerate(ABL):
            v = v1 if j == 0 else v2
            if v is None:
                continue
            x = np.clip([float(r["logit_m"]) for r in (a1 if j == 0 else a2) if r["variante"] == v], -9.5, 8.5)
            a.scatter(x, np.full(len(x), n - 1 - i), s=22, c=[VERDE if u >= 0 else ROJO for u in x],
                      edgecolors="white", linewidths=0.6, zorder=3)
        a.set_xlim(-10, 9)
        a.set_xticks([-8, -4, 0, 4, 8])
        a.set_xlabel(r"logit $\ell$")
        a.set_title(["(a) canto completo", "(b) silbido en el borde"][j], fontsize=9, pad=5)
        a.tick_params(axis="y", length=0)
        a.spines["left"].set_visible(False)
    axs[0].set_yticks(range(n), [r[0] for r in ABL][::-1])
    guardar(fig, "fig_ablaciones")


# ----------------------------------------------------------------------------- 6d. el imitador
def fig_imitador(t0=247.55, t1=248.75):
    d = leer("imitador.csv")
    ts, l = np.array([(float(r["inicio_s"]) + 1.5, float(r["logit_tordo"])) for r in d]).T
    fig, axs = plt.subplots(1, 2, figsize=(16 * CM, 5 * CM),
                            gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.3, left=0.085, right=0.99, top=0.88,
                                             bottom=0.22))
    a = axs[0]
    a.axhspan(0, 8, color=OK, lw=0)
    a.axhline(0, color=TINTA, lw=0.7)
    a.plot(ts / 60, l, color=TINTA, lw=0.6)
    for m in (219.5, 247.5):
        a.axvline((m + 1.5) / 60, color=ROJO, lw=0.7, ls=(0, (2, 2)))
    a.text((219.5 + 1.5) / 60, 6.5, "imitaciones\nanotadas  ", color=ROJO, fontsize=7.5, ha="right", va="top")
    a.set_xlabel("tiempo en la grabación (min)")
    a.set_ylabel(r"logit del tordo $\ell$")
    a.set_ylim(-16, 7)
    a.set_xlim(0, ts.max() / 60)
    a.set_title("(a) sinsonte, XC321902", fontsize=9, loc="left", pad=4)
    a = axs[1]
    y = oyente.cargar(next((oyente.AUDIO / "completos").glob("XC321902.*")))
    sono(a, y[int(t0 * oyente.SR):int(t1 * oyente.SR)], rango=55)
    a.set_xlim(0, t1 - t0)
    a.set_yticks([0, 4, 8, 12])
    a.set_xlabel("tiempo (s)")
    a.set_ylabel("kHz")
    a.set_title(f"(b) la imitación de 4:07.5", fontsize=9, loc="left", pad=4)
    guardar(fig, "fig_imitador")


if __name__ == "__main__":
    fig_canto()
    fig_filtros()
    fig_partitura()
    fig_copias()
    fig_barridos()
    fig_ablaciones()
    fig_imitador()
