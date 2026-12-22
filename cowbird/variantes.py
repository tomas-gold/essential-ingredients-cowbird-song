"""Variantes de un canto copiado (lo que cambian los experimentos) y su evaluación con el oyente.

Cada evaluación sintetiza el canto con 4 semillas del ruido del modelo (fuerza aleatoria; ruido de presión 0.05 y
de tensión 0.3 %) y lo puntúa limpio y mezclado con fondo real a SNR 20 dB (un fondo por semilla)."""
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

os.environ.setdefault("BIRDNET_HILOS", "1")     # un hilo por proceso; los procesos van en paralelo
import numpy as np

from . import canto, oyente

SEMILLAS = (0, 1, 2, 3)
CANTOS = "ABCDE"
NPROC = int(os.environ.get("NPROC", 8))
FS = canto.FS


def base(tipo="A", **cambios):
    return canto.parametros_canonicos(tipo, **cambios)


# ------------------------------------------------------------------ cambios de la partitura
def silbido(par):
    """El silbido principal: la nota de silbido más larga."""
    return max((n for n in par.notas if n.tipo == "silbido"), key=lambda n: n.dur)


def con_notas(par, fn):
    """Aplica fn(nota) -> nota | lista | None a cada nota."""
    out = []
    for n in par.notas:
        r = fn(n)
        out += [] if r is None else (r if isinstance(r, list) else [r])
    return replace(par, notas=out)


def factor_f0_tipo(par, tipos, fac):
    """Multiplica la f0 de las notas de esos tipos ('cluster', 'ipu', 'silbido')."""
    return con_notas(par, lambda n: replace(n, f0=tuple(f * fac for f in n.f0)) if n.tipo in tipos else n)


def escala_silbido(par, s):
    """Estira el silbido en el tiempo; su pulso espiratorio se alarga lo que haga falta."""
    sb = silbido(par)
    fin = sb.t + sb.dur * s
    par = con_notas(par, lambda n: replace(n, dur=n.dur * s) if n is sb else n)
    pul = [replace(p, t1=max(p.t1, fin + 0.02)) if p.t0 <= sb.t <= p.t1 else p for p in par.pulsos]
    return replace(par, pulsos=pul, dur=max(par.dur, fin + 0.1))


def escala_clusters(par, s):
    """Estira (s > 1) o acorta todo lo anterior al silbido (notas, silencios, gestos, pulsos); el silbido se corre."""
    ts = min(n.t for n in par.notas if n.tipo == "silbido")
    t0 = min(p.t0 for p in par.pulsos)
    corr = (s - 1) * (ts - t0)
    f = lambda t: t0 + s * (t - t0) if t < ts else t + corr
    notas = [replace(n, t=f(n.t), dur=f(n.t + n.dur) - f(n.t), T_gesto=n.T_gesto * s) if n.t < ts
             else replace(n, t=n.t + corr) for n in par.notas]
    pul = [replace(p, t0=f(p.t0), t1=f(p.t1), rampa=p.rampa * s if p.t1 < ts else p.rampa) for p in par.pulsos]
    return replace(par, notas=notas, pulsos=pul, dur=par.dur + corr)


def contorno_silbido(par, modo):
    """Deformaciones del contorno de f0 del silbido."""
    sb = silbido(par)
    tt = np.linspace(sb.t, sb.t + sb.dur, len(sb.f0))
    ff = np.array(sb.f0, float)
    i_alto = int(np.argmax(ff < 0.8 * ff[0]))            # fin del arranque alto (después de la caída)
    if modo == "sin_arranque_alto":
        new = replace(sb, t=tt[i_alto], dur=tt[-1] - tt[i_alto], f0=tuple(ff[i_alto:]))
    elif modo == "solo_arranque_alto":
        j = min(len(ff) - 1, i_alto + 3)
        new = replace(sb, dur=tt[j] - tt[0], f0=tuple(ff[:j + 1]))
    elif modo == "arranque_bajado":
        f = ff.copy(); f[:i_alto] = ff[i_alto]
        new = replace(sb, f0=tuple(f))
    elif modo == "sin_caida":                             # nota alta y resto como dos notas, 10 ms de silencio
        i0 = max(1, i_alto - 3)
        n1 = replace(sb, dur=tt[i0 - 1] - tt[0], f0=tuple(ff[:i0]))
        n2 = replace(sb, t=tt[i_alto] + 0.010, dur=tt[-1] - tt[i_alto] - 0.010, f0=tuple(ff[i_alto:]),
                     presion=0.4, T_gesto=0.02, fase=0.5)
        return con_notas(par, lambda n: [n1, n2] if n is sb else n)
    elif modo == "suavizado":                             # sin saltos: media móvil de 15 nodos
        k = 15
        new = replace(sb, f0=tuple(np.convolve(np.pad(ff, k, mode="edge"), np.ones(k) / k, "same")[k:-k]))
    elif modo == "rampa_lineal":
        new = replace(sb, f0=(ff[0], ff[-1]))
    elif modo == "rampa_6_9kHz":
        new = replace(sb, f0=(6200.0, 9000.0))
    elif modo == "tono_constante":
        new = replace(sb, f0=(ff.mean(), ff.mean()))
    elif modo == "invertido":
        new = replace(sb, f0=tuple(ff[::-1]))
    else:
        raise ValueError(modo)
    return con_notas(par, lambda n: new if n is sb else n)


def clusters_f0_constante(par):
    return con_notas(par, lambda n: replace(n, f0=(np.mean(n.f0),) * 2) if n.tipo == "cluster" else n)


def clusters_un_lado(par, lado):
    """Todas las notas de cluster a un lado (sin alternancia); el silbido y la IPU quedan a la derecha."""
    return con_notas(par, lambda n: replace(n, lado=lado) if n.tipo == "cluster" else n)


def sin_ipu(par):
    return con_notas(par, lambda n: None if n.tipo == "ipu" else n)


def partitura_invertida(par):
    """Notas y pulsos en orden inverso; cada nota sigue sonando hacia adelante."""
    T = par.dur
    return replace(par, notas=[replace(n, t=T - n.t - n.dur) for n in par.notas],
                   pulsos=[replace(p, t0=T - p.t1, t1=T - p.t0) for p in par.pulsos])


# ------------------------------------------------------------------ cambios sobre el audio
def post_audio(y, s, post):
    """'sin_silbido', 'solo_silbido', 'invertido' o ('ganancia_clusters', dB): todo lo anterior al silbido."""
    if post is None:
        return y
    ts = min(n.t for n in s["notas"] if n.tipo == "silbido") - 0.002
    w = 0.5 * (1 + np.tanh((np.arange(len(y)) / FS - ts) / 0.0015))     # 0 antes del silbido, 1 después
    aI, aD = s["audio_I"], s["audio_D"]
    if post == "sin_silbido":
        return (aI + aD * (1 - w)).astype(np.float32)
    if post == "solo_silbido":
        return (aD * w).astype(np.float32)
    if post == "invertido":
        return y[::-1].copy()
    if isinstance(post, tuple) and post[0] == "ganancia_clusters":
        return (y * (10 ** (post[1] / 20) * (1 - w) + w)).astype(np.float32)
    raise ValueError(post)


# ------------------------------------------------------------------ parámetros de barrido
DE_PARTITURA = {
    "factor_f0_clusters": lambda p, v: factor_f0_tipo(p, ("cluster",), v),
    "factor_f0_silbido": lambda p, v: factor_f0_tipo(p, ("silbido",), v),
    "escala_t_silbido": escala_silbido,
    "escala_t_clusters": escala_clusters,
}


def aplicar(par, nombre, valor):
    """(par, post) con el parámetro 'nombre' en 'valor': de la partitura, del audio o un campo de Parametros."""
    if nombre == "ganancia_clusters_dB":
        return par, ("ganancia_clusters", float(valor))
    if nombre in DE_PARTITURA:
        return DE_PARTITURA[nombre](par, valor), None
    return replace(par, **{nombre: valor}), None


# ------------------------------------------------------------------ evaluación
def evaluar(tarea):
    """tarea: dict(par, post=None, tipo='A', clave=...). Devuelve logits limpios y con ruido, uno por semilla."""
    par, post = tarea["par"], tarea.get("post")
    des = int(canto.DESFASE.get(tarea.get("tipo", "A"), 0) * oyente.SR)
    audios = []
    for s in tarea.get("semillas", SEMILLAS):
        y, ser = canto.sintetizar(replace(par, semilla=s, ruido_presion=0.05, ruido_tension=0.003))
        y = post_audio(y, ser, post)
        if not np.all(np.isfinite(y)):
            y = np.zeros_like(y)
        audios.append(oyente.a_48k(y)[des:])
    r = oyente.puntuar(audios + [oyente.con_ruido(a, 20, k) for k, a in enumerate(audios)])
    n = len(audios)
    return dict(clave=tarea.get("clave"), logit=[x["logit"] for x in r[:n]],
                logit_ruido=[x["logit"] for x in r[n:]], rank=r[0]["rank"], top1=r[0]["top1"])


def correr(tareas, nproc=NPROC, etiqueta=""):
    """evaluar() sobre todas las tareas, en paralelo, en orden."""
    with ProcessPoolExecutor(nproc) as ex:
        res = []
        for i, r in enumerate(ex.map(evaluar, tareas, chunksize=1)):
            res.append(r)
            if (i + 1) % max(1, len(tareas) // 10) == 0:
                print(f"{etiqueta} {i + 1}/{len(tareas)}", flush=True)
    return res


def media(r):
    """Logit medio limpio y con ruido."""
    return float(np.mean(r["logit"])), float(np.mean(r["logit_ruido"]))


if __name__ == "__main__":
    # chequeo: la copia de A se reconoce (logit ~4) y las variantes se construyen
    r = evaluar(dict(par=base("A"), semillas=(0, 1)))
    print(r)
    assert np.mean(r["logit"]) > 2.5
    for m in ("sin_arranque_alto", "solo_arranque_alto", "arranque_bajado", "sin_caida", "suavizado",
              "rampa_lineal", "rampa_6_9kHz", "tono_constante", "invertido"):
        canto.controles(contorno_silbido(base("B"), m))
    for f in (clusters_f0_constante, sin_ipu, partitura_invertida, lambda p: escala_silbido(p, 1.5),
              lambda p: escala_clusters(p, 0.7), lambda p: clusters_un_lado(p, "I")):
        canto.controles(f(base("B")))
    print("ok")
