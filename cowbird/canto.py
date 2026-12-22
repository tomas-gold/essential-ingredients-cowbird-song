"""Un canto = lista de notas + pulsos respiratorios + parámetros globales.  sintetizar(par) -> (audio, series).

Parámetros de barrido (un número cada uno, en Parametros):
  (1) fase_compuerta      fracción del gesto de presión de la nota en la que abre la válvula (0.5 = máximo de presión)
  (2) magnitud_compuerta  delta_max = magnitud * k * sqrt(MU_REF); la válvula cerrada contiene la presión
                          mientras mu < (2 magnitud)^2 (por debajo de ~1.2 pierde con la presión del canto)
  (3) tau_liberacion      tiempo (s) de la caída sigmoide de delta al abrir (velocidad de liberación);
                          el momento de la liberación respecto del gesto lo fija fase_compuerta
  (4) factor_f0_I/D       multiplica la f0 de todas las notas de ese lado (tensión labial)
  (5) alternancia         'normal' | 'invertida' | 'todo_I' | 'todo_D';  escala_solapamiento escala el
                          desfase de cada nota derecha respecto de la izquierda previa del cluster
  (6) escala_presion, forma_presion  amplitud de todos los gestos y exponente de su forma (1 = coseno alzado)
Ablaciones: sin_valvula, una_fuente ('I'/'D'), sin_tracto, envolvente_simetrica.
Cantos copiados: parametros_canonicos(tipo_canto) con 'A' a 'E', cada uno copiado de un canto real de xeno-canto
(tiempos y f0 medidos con copiar/medir_notas.py; presiones de copiar/ajustar_presiones.py).
"""
from dataclasses import dataclass, field, replace
import numpy as np
from scipy import signal
from scipy.special import expit

from . import modelo

FS = 44100
MU_REF = 4.0                       # presión de referencia para escalar delta (adim.)


@dataclass
class Nota:
    lado: str                      # 'I' o 'D'
    t: float                       # apertura de la válvula (s)
    dur: float                     # tiempo abierta (s)
    f0: tuple                      # f0 objetivo (Hz): (f_ini, f_fin) o más puntos, repartidos en la nota
    tipo: str = "cluster"          # 'cluster' | 'ipu' | 'silbido'
    presion: float = 2.5           # amplitud del gesto propio de la nota (mu que daría con válvula cerrada)
    T_gesto: float = 0.10          # duración del gesto de compresión de la nota (s)
    fase: float = None             # None = usar par.fase_compuerta; el silbido usa 0 (sin cierre previo)


@dataclass
class Pulso:                       # pulso espiratorio de base (un cluster o el silbido)
    t0: float
    t1: float
    presion: float = 2.0           # mu sostenida con una válvula abierta
    rampa: float = 0.02


@dataclass
class Parametros:
    notas: list
    pulsos: list
    dur: float = 1.15
    # escalas temporales de los labios: f0 ~ gamma sqrt(k)/2pi  (labios izquierdos más grandes, más lentos)
    gamma_I: float = 2 * np.pi * 50.0
    gamma_D: float = 2 * np.pi * 100.0
    b0: float = 0.2                # disipación viscosa lineal de los labios (umbral de fonación mu > b0)
    a_f0: float = 1.55             # corrección por relajación: f0 = gamma sqrt(k)/2pi / sqrt(1 + a_f0/k) (calibrada)
    # saco aéreo
    kappa: float = 200.0           # P0 / p_ref  (p_ref = 0.5 kPa)
    c_q: float = 25.0              # constante de vaciado por la válvula (1/s)
    A_max: float = 1.0
    A_insp: float = 4.0            # apertura de cada lado en las minirrespiraciones (inspiración)
    ancho_apertura: float = 0.0    # w > 0: apertura softplus(x/w) rectificada; 0: lineal en x (Goller 2025)
    # compuerta
    fase_compuerta: float = 0.42
    magnitud_compuerta: float = 2.0    # labio cerrado en x* = -4, la amplitud del ciclo con mu ~ 4
    tau_liberacion: float = 0.05e-3    # liberación rápida frente al período
    tau_cierre: float = 3e-3
    tau_tension: float = 1e-3      # la tensión k no salta: se suaviza con una ventana de Hann de 2 tau
    # tensión y alternancia
    factor_f0_I: float = 1.0
    factor_f0_D: float = 1.0
    alternancia: str = "normal"
    escala_solapamiento: float = 1.0
    # respiración
    escala_presion: float = 1.0
    forma_presion: float = 1.0
    # tracto
    L_traquea: float = 0.050
    r_traquea: float = 0.65
    c_sonido: float = 343.0
    fc_reflexion: float = 4000.0   # corte (Hz) del pasa-bajos de la reflexión en la glotis (0 = reflexión plana)
    oec: dict = field(default_factory=lambda: dict(Ch=1.5e-8 / 350, Lg=20.0, Lb=1e3, Rb=1e5, Rh=3e5))
    amp_I: float = 1.0             # ganancia de la fuente izquierda relativa a la derecha
    # numérico
    nsub: int = 20
    ruido_presion: float = 0.0     # desvío de un ruido blanco sumado a mu en los labios
    ruido_fuerza: float = 0.02     # desvío de una fuerza aleatoria sobre los labios (siembra la Hopf)
    ruido_tension: float = 0.0     # desvío relativo de k
    semilla: int = 0
    # ablaciones
    sin_valvula: bool = False
    una_fuente: str = None
    sin_tracto: bool = False
    envolvente_simetrica: bool = False


def _notas_efectivas(par):
    """Aplica alternancia, solapamiento y factores de f0 a la lista de notas."""
    swap = {"I": "D", "D": "I"}
    out, ultima_I = [], None
    for n in sorted(par.notas, key=lambda n: n.t):
        n = replace(n)
        if n.tipo == "cluster":
            if n.lado == "I":
                ultima_I = n.t
            elif ultima_I is not None:
                n.t = ultima_I + par.escala_solapamiento * (n.t - ultima_I)
        lado = n.lado
        if par.alternancia == "invertida":
            lado = swap[lado] if n.tipo == "cluster" else lado
        elif par.alternancia in ("todo_I", "todo_D"):
            lado = par.alternancia[-1]
        if par.una_fuente:
            lado = par.una_fuente
        fac = par.factor_f0_I if n.lado == "I" else par.factor_f0_D   # la tensión sigue a la nota
        n.f0 = tuple(f * fac for f in n.f0)
        n.lado = lado
        out.append(n)
    return out


def k_de_f0(f0, gamma, a):
    """Inversa de f0 = gamma sqrt(k)/2pi / sqrt(1 + a/k):  k^2 - F k - F a = 0,  F = (2 pi f0/gamma)^2."""
    F = (2 * np.pi * np.asarray(f0) / gamma) ** 2
    return 0.5 * (F + np.sqrt(F * F + 4 * F * a))


def f0_de_k(k, gamma, a):
    return gamma * np.sqrt(k) / (2 * np.pi) / np.sqrt(1 + a / np.asarray(k))


def _bump(t, t0, T, forma):
    z = np.clip((t - t0) / T, 0.0, 1.0)
    return (0.5 * (1 - np.cos(2 * np.pi * z))) ** forma


def controles(par):
    """Series de control a fs: k, delta, A y o por lado, compresión u y du/dt."""
    n = int(par.dur * FS) + 1
    t = np.arange(n) / FS
    k = {"I": np.full(n, np.nan), "D": np.full(n, np.nan)}
    gate = {"I": np.ones(n), "D": np.ones(n)}          # 1 = cerrada, 0 = abierta
    habil = {"I": np.zeros(n), "D": np.zeros(n)}       # solo para la ablación sin válvula
    u = np.zeros(n)
    notas = _notas_efectivas(par)
    gam = {"I": par.gamma_I, "D": par.gamma_D}
    pul = sorted(par.pulsos, key=lambda p: p.t0)
    for p in pul:
        # pulso espiratorio: compresión a ritmo constante r = c_q sqrt(2 mu_p)/kappa, que sostiene mu_p con una
        # válvula abierta y hace subir la presión linealmente con las dos cerradas; al final se relaja (inspira)
        ven = (0.5 * (1 + np.tanh((t - p.t0 - p.rampa / 2) / (p.rampa / 4))) *
               0.5 * (1 - np.tanh((t - p.t1 + p.rampa / 2) / (p.rampa / 4))))
        r = par.c_q * np.sqrt(2 * p.presion * par.escala_presion) / par.kappa
        acum = np.cumsum(ven ** par.forma_presion) / FS * r
        suelta = 0.5 * (1 - np.tanh((t - p.t1 - p.rampa / 2) / (p.rampa / 4)))
        u += acum * suelta
    for nt in notas:
        s = nt.lado
        fase = nt.fase if nt.fase is not None else par.fase_compuerta
        t_g = nt.t - fase * nt.T_gesto
        b = _bump(t, t_g, nt.T_gesto, par.forma_presion)
        u += par.escala_presion * nt.presion / par.kappa * b
        # f0 -> k invirtiendo la relación calibrada f0 = gamma sqrt(k)/2pi / sqrt(1 + a/k)
        t_k = t_g if par.sin_valvula else nt.t     # desde cuándo esta nota fija la tensión de su lado
        m = (t >= t_k - 0.003) & (t <= nt.t + nt.dur + 0.003)
        fq = np.interp(t[m], np.linspace(nt.t, nt.t + nt.dur, len(nt.f0)), nt.f0)
        k[s][m] = k_de_f0(fq, gam[s], par.a_f0)
        cierra = expit(-(t - nt.t - nt.dur) / par.tau_cierre)
        gate[s] = np.minimum(gate[s], 1 - expit((t - nt.t) / par.tau_liberacion) * cierra)
        # sin válvula: la presión que siente el labio sube con la forma del gesto (desde t_g hasta su máximo)
        sube = np.where(t < t_g + nt.T_gesto / 2, b, 1.0) * (t >= t_g)
        habil[s] = np.maximum(habil[s], sube * cierra)
    mini = np.zeros(n, bool)       # minirrespiraciones: las dos válvulas abren (sin delta) y el saco se rellena
    for a, b in zip(pul[:-1], pul[1:]):
        mini |= (t > a.t1) & (t < b.t0)
    if pul:
        mini |= t > pul[-1].t1     # inspiración final
    w = np.hanning(int(0.008 * FS))
    ms = np.convolve(mini.astype(float), w / w.sum(), mode="same")   # ventana suave (8 ms)
    out = {}
    for s in "ID":
        idx = np.where(~np.isnan(k[s]))[0]   # entre notas se mantiene la tensión (interpolada)
        kk = np.interp(np.arange(n), idx, k[s][idx]) if len(idx) else np.ones(n)
        if par.tau_tension > 0:
            # los músculos siríngeos (superrápidos) cambian la tensión en ~1 ms, no de una muestra a otra
            w = np.hanning(max(3, int(2 * par.tau_tension * FS)))
            kk = np.convolve(np.pad(kk, len(w), mode="edge"), w / w.sum(), "same")[len(w):-len(w)]
        out["k_" + s] = kk
        if par.sin_valvula:
            # sin cierre activo: la vía aérea nunca se cierra (el lado que no canta queda abducido, abierto y sin
            # oscilar), así que no se acumula presión en silencio; cada lado fona cuando su gesto lo habilita,
            # y lo que siente el labio sube suave con la forma del gesto
            out["delta_" + s] = np.zeros(n)
            out["A_" + s] = np.maximum(par.A_max, par.A_insp * ms)
            out["o_" + s] = habil[s] * (1 - ms)
        else:
            # en la inspiración los labios se abducen (delta < 0, abiertos) y no hay fonación (o = 0)
            dmax = par.magnitud_compuerta * kk * np.sqrt(MU_REF)
            out["delta_" + s] = dmax * (gate[s] * (1 - ms) - ms)
            out["A_" + s] = par.A_insp * ms + par.A_max * (1 - gate[s]) * (1 - ms)
            out["o_" + s] = (1 - gate[s]) * (1 - ms)
    out["u"] = u
    out["du"] = np.gradient(u, 1 / FS)
    out["t"] = t
    out["notas"] = notas
    return out


def _tracto(q, par, fs_int):
    # retardo de ida y vuelta cuantizado a la grilla de audio (igual para todo nsub; error <= 11 us)
    nT = int(round(2 * par.L_traquea / par.c_sonido * FS)) * par.nsub
    alfa = 1 - np.exp(-2 * np.pi * par.fc_reflexion / fs_int) if par.fc_reflexion else 1.0
    pt = modelo.traquea(q, nT, par.r_traquea, alfa)
    sos, _ = modelo.oec_sos(fs_int, **par.oec)
    return signal.sosfilt(sos, pt)


def sintetizar(par):
    """Devuelve (audio float32 a 44.1 kHz normalizado a -1 dBFS pico, dict de series internas)."""
    c = controles(par)
    rng = np.random.default_rng(par.semilla)
    n = len(c["t"])
    eta = par.ruido_presion * rng.standard_normal(n)
    xi = par.ruido_fuerza * rng.standard_normal(n)
    kI, kD = c["k_I"], c["k_D"]
    if par.ruido_tension:
        kI = kI * (1 + par.ruido_tension * rng.standard_normal(n))
        kD = kD * (1 + par.ruido_tension * rng.standard_normal(n))
    qI, qD, xI, xD, mu = modelo.integrar_rk4(
        kI, kD, c["delta_I"], c["delta_D"], c["A_I"], c["A_D"], c["u"], c["du"], c["o_I"], c["o_D"], eta, xi,
        float(FS), par.nsub, par.gamma_I, par.gamma_D, par.kappa, par.c_q, par.ancho_apertura, par.b0)
    qI = par.amp_I * qI
    if par.envolvente_simetrica:
        qI, qD = _simetrizar(qI, c["notas"], "I", par), _simetrizar(qD, c["notas"], "D", par)
    fs_int = FS * par.nsub
    hp = signal.butter(2, 150, "hp", fs=FS, output="sos")
    lados = {}
    for s, q in (("I", qI), ("D", qD)):    # el tracto es lineal: cada lado se filtra por separado y se suma
        y = q if par.sin_tracto else _tracto(q, par, fs_int)
        y = signal.resample_poly(y, 1, par.nsub)[: n - 1]       # decimación con antialias
        lados[s] = signal.sosfiltfilt(hp, y)
    y = lados["I"] + lados["D"]
    g = 10 ** (-1 / 20) / (np.max(np.abs(y)) + 1e-30)
    series = dict(t=c["t"][:-1], x_I=xI, x_D=xD, P=mu, delta_I=c["delta_I"][:-1], delta_D=c["delta_D"][:-1],
                  A_I=c["A_I"][:-1], A_D=c["A_D"][:-1], k_I=c["k_I"][:-1], k_D=c["k_D"][:-1], u=c["u"][:-1],
                  audio_I=g * lados["I"], audio_D=g * lados["D"], notas=c["notas"])
    return (g * y).astype(np.float32), series


def _simetrizar(q, notas, lado, par):
    """Ablación: en cada nota de cluster reemplaza la envolvente por una ventana de Hann de igual energía."""
    fs_int = FS * par.nsub
    q = q.copy()
    env = np.abs(signal.hilbert(q))
    env = signal.sosfiltfilt(signal.butter(2, 300, fs=fs_int, output="sos"), env)
    for nt in notas:
        if nt.lado != lado or nt.tipo != "cluster":
            continue
        a, b = int(nt.t * fs_int), int((nt.t + nt.dur) * fs_int)
        seg, e = q[a:b], np.maximum(env[a:b], 0.05 * env[a:b].max() + 1e-30)
        portadora = seg / e
        w = np.hanning(b - a)
        nuevo = portadora * w
        q[a:b] = nuevo * np.sqrt(np.sum(seg ** 2) / (np.sum(nuevo ** 2) + 1e-30))
    return q


def contorno(puntos, paso=0.002):
    """Nodos de f0 cada 'paso' s a partir de quiebres (t, f) absolutos: devuelve (t_ini, dur, f0) para Nota."""
    t, f = np.array(puntos, float).T
    tt = np.arange(t[0], t[-1] + 1e-9, paso)
    return float(t[0]), float(t[-1] - t[0]), tuple(np.round(np.interp(tt, t, f)))


def _nota_contorno(lado, puntos, **kw):
    t0, dur, f0 = contorno(puntos)
    return Nota(lado, t0, dur, f0, **kw)


def _con_presiones(notas, presiones):
    """Amplitud del gesto de presión de cada nota (orden temporal), ajustada para que el nivel de cada nota
    respecto del silbido sea el del real (copiar/ajustar_presiones.py)."""
    notas = sorted(notas, key=lambda n: n.t)
    return [replace(n, presion=p) for n, p in zip(notas, presiones)]


def _notas_D_cortas(notas):
    # notas derechas del cluster: más cortas, con gesto de presión más corto
    return [replace(n, T_gesto=0.06) if (n.tipo == "cluster" and n.lado == "D") else n for n in notas]


def parametros_canonicos(tipo_canto="A", **cambios):
    """Canto copiado: 'A' (XC645459, recorte 01), 'B' (XC542581, 00), 'C' (XC408771, 01), 'D' (XC999447, 03)
    o 'E' (XC767182, 02). Tiempos y f0 medidos en el real con copiar/medir_notas.py."""
    par = {"A": _canto_A, "B": _canto_B, "C": _canto_C, "D": _canto_D, "E": _canto_E}[tipo_canto]()
    return replace(par, **cambios)


PRESION_A = (0.40, 0.40, 4.07, 2.03, 1.77, 3.06, 0.80, 1.38, 6.00, 4.51, 0.40, 2.50, 6.00)


def _canto_A():
    """XC645459_01: 4 clusters, IPU de 11 kHz y silbido que arranca en 11 kHz, cae a 5.4 kHz, queda en 6.4 kHz
    y sube con saltos a 7.5, 8.9, 7.6 y 9 kHz."""
    N = Nota
    notas = [
        N("I", 0.145, 0.040, (1790, 1740, 1780, 1700), presion=1.5),
        N("I", 0.199, 0.031, (1000, 1030, 1060, 1100), presion=1.5),
        N("D", 0.215, 0.034, (2400, 2350, 2200, 2150, 2160)),
        N("D", 0.384, 0.024, (2230, 2230, 2200, 2420)),
        N("I", 0.401, 0.037, (1280, 1230, 1220, 1235, 1235), presion=2.0),
        N("D", 0.483, 0.023, (2820, 2850, 2900, 2950, 2990)),
        N("I", 0.501, 0.026, (1450, 1520, 1540, 1540, 1560)),
        N("D", 0.516, 0.021, (3670, 3720, 3640, 3660, 3750)),   # la cola débil hasta 0.552 es reverberación
        N("D", 0.542, 0.060, (11200, 11250, 11050, 10970, 10970, 11060), tipo="ipu", presion=4.0),
        N("D", 0.678, 0.022, (2870, 2860, 2810, 2820, 2830)),
        N("I", 0.697, 0.032, (1670, 1650, 1640, 1650, 1650)),
        N("D", 0.709, 0.024, (3670, 3730, 3750, 3750, 3700)),
        # silbido: nota de 11 kHz, caída en ~4 ms a 5.4 kHz (bajada de tensión), gancho a 7 kHz, meseta de
        # 6.4 kHz y subida con saltos
        _nota_contorno("D", [(0.738, 10900), (0.745, 11060), (0.760, 10950), (0.778, 10400), (0.7825, 10200),
                             (0.7865, 5450), (0.797, 5550), (0.8035, 7000), (0.810, 6800), (0.818, 6500),
                             (0.830, 6450), (0.855, 6340), (0.875, 6440), (0.890, 6530), (0.903, 6750),
                             (0.918, 7030), (0.927, 7480), (0.942, 7410), (0.946, 8150), (0.952, 8900),
                             (0.957, 8650), (0.962, 8160), (0.967, 7600), (0.979, 7590), (0.986, 7950),
                             (0.995, 8000), (1.001, 8150), (1.007, 9000), (1.040, 9050)],
                       tipo="silbido", presion=6.0, T_gesto=0.20, fase=0.2),
    ]
    pulsos = [Pulso(0.100, 0.270, 0.6), Pulso(0.340, 0.615, 0.7), Pulso(0.655, 1.060, 5.0, rampa=0.03)]
    notas = _con_presiones(notas, PRESION_A)
    return Parametros(notas=_notas_D_cortas(notas), pulsos=pulsos, dur=1.15)


# B y C: tiempos del recorte real + DESFASE (el recorte empieza 24 y 13 ms antes de la primera nota, y el saco
# necesita ~50 ms de presión previa). Para comparar con el real se descartan los primeros DESFASE s del sintético.
DESFASE = {"A": 0.0, "B": 0.08, "C": 0.08, "D": 0.08, "E": 0.08}


PRESION_B = (0.40, 0.40, 0.40, 1.34, 0.40, 0.80, 0.40, 1.63, 0.40, 0.40, 4.47, 0.40, 0.40, 0.40, 0.40, 6.00)


def _canto_B():
    """XC542581_00: 4 clusters, IPU de 10.4 kHz y silbido que baja de 10.2 a 7.7 kHz, sube a 8.3 y termina
    en 10 kHz."""
    N = Nota
    notas = [
        N("I", 0.104, 0.022, (1560, 1580, 1600, 1600, 1650)),
        N("D", 0.128, 0.018, (1970, 2030, 2150, 2100, 1970)),
        N("I", 0.137, 0.018, (1030, 1030, 1080, 1120, 1120)),
        N("D", 0.155, 0.022, (2810, 2810, 2920, 2810, 2900)),
        N("I", 0.161, 0.029, (700, 650, 620, 600, 580)),
        N("D", 0.301, 0.036, (2310, 2340, 2340, 2340, 2340)),
        N("I", 0.322, 0.036, (1550, 1250, 1230, 900, 600)),
        N("D", 0.394, 0.022, (2720, 2900, 2900, 2900, 2650)),
        N("I", 0.412, 0.014, (1500, 1500, 1550, 1650, 1600)),
        N("I", 0.427, 0.025, (2300, 1900, 1400, 1050, 980)),   # barrido que se solapa con la IPU: izquierdo
        N("D", 0.448, 0.046, (10380, 10500, 10500, 10400, 10400), tipo="ipu", presion=4.0),
        N("D", 0.574, 0.026, (2340, 2340, 2360, 2500, 2340)),
        N("I", 0.595, 0.022, (1400, 1310, 1400, 1400, 1310)),
        N("D", 0.609, 0.015, (3220, 3380, 3380, 3380, 3280)),
        N("I", 0.615, 0.092, (760, 1000, 1240, 1290, 1300, 1300, 1300, 1310, 1280, 1220)),
        _nota_contorno("D", [(0.640, 10220), (0.655, 10125), (0.665, 10030), (0.675, 9900), (0.680, 9650),
                             (0.685, 9375), (0.690, 8720), (0.695, 8340), (0.700, 8060), (0.705, 7875),
                             (0.710, 7780), (0.720, 7690), (0.735, 7780), (0.739, 7030), (0.745, 8250),
                             (0.755, 8340), (0.760, 7780), (0.765, 7590), (0.775, 7406), (0.790, 7312),
                             (0.800, 7400), (0.810, 7590), (0.815, 7780), (0.820, 8060), (0.828, 8900),
                             (0.835, 9190), (0.843, 9100), (0.848, 10030), (0.900, 10030)],
                       tipo="silbido", presion=6.0, T_gesto=0.20, fase=0.2),
    ]
    pulsos = [Pulso(0.060, 0.200, 0.6), Pulso(0.260, 0.362, 0.7), Pulso(0.375, 0.505, 0.8),
              Pulso(0.545, 0.920, 5.0, rampa=0.03)]
    notas = _con_presiones(notas, PRESION_B)
    return Parametros(notas=_notas_D_cortas(notas), pulsos=pulsos, dur=0.96)


PRESION_C = (0.40, 0.40, 0.40, 0.40, 0.52, 1.13, 2.53, 0.40, 1.69, 1.48, 0.40, 5.41, 0.40, 2.50, 6.00)


def _canto_C():
    """XC408771_01: 4 clusters, IPU de 11 kHz, nota de 4.3 a 3.5 kHz y silbido en 6.3 a 6.8 kHz con dos saltos
    a 10 kHz."""
    N = Nota
    notas = [
        N("D", 0.093, 0.022, (2380, 2530, 2530, 2340, 2340)),
        N("D", 0.127, 0.032, (2160, 2160, 2160, 2160, 2160)),
        N("D", 0.180, 0.014, (2780, 2900, 2900, 2940, 3000)),
        N("I", 0.200, 0.025, (1410, 1500, 1500, 1550, 1500)),
        N("D", 0.337, 0.039, (2250, 2250, 2160, 2250, 2250)),
        N("I", 0.350, 0.025, (950, 1000, 1050, 1000, 950)),
        N("D", 0.415, 0.030, (3000, 2910, 2910, 2970, 2910)),
        N("I", 0.425, 0.030, (1030, 1120, 1160, 1090, 1030)),
        N("D", 0.463, 0.036, (10880, 11090, 11060, 10730, 10970), tipo="ipu", presion=4.0),
        N("D", 0.564, 0.036, (2160, 2250, 2250, 2160, 2250)),
        N("I", 0.578, 0.027, (1100, 1150, 1120, 1120, 1120)),
        N("D", 0.604, 0.017, (2720, 2720, 2580, 2530, 2590)),
        N("I", 0.616, 0.024, (1310, 1220, 1130, 1220, 1220)),
        _nota_contorno("D", [(0.637, 4310), (0.642, 4590), (0.647, 4400), (0.652, 4030), (0.657, 3660),
                             (0.662, 3560), (0.667, 3470), (0.698, 3470)], tipo="silbido", presion=2.5,
                       T_gesto=0.10, fase=0.3),
        _nota_contorno("D", [(0.740, 6000), (0.745, 6280), (0.775, 6280), (0.785, 6470), (0.795, 6560),
                             (0.805, 6750), (0.815, 6750), (0.820, 6660), (0.825, 8440), (0.830, 9190),
                             (0.835, 10120), (0.840, 10030), (0.845, 8900), (0.850, 6750), (0.855, 6840),
                             (0.895, 6840), (0.900, 6940), (0.905, 8900), (0.910, 10030), (0.915, 10220),
                             (0.920, 10120), (0.925, 9840), (0.930, 6750), (1.010, 6650)],
                       tipo="silbido", presion=6.0, T_gesto=0.20, fase=0.2),
    ]
    pulsos = [Pulso(0.030, 0.230, 0.6), Pulso(0.290, 0.381, 0.7), Pulso(0.396, 0.505, 0.8),
              Pulso(0.530, 0.705, 0.8), Pulso(0.725, 1.020, 5.0, rampa=0.03)]
    notas = _con_presiones(notas, PRESION_C)
    return Parametros(notas=_notas_D_cortas(notas), pulsos=pulsos, dur=1.03)


# D y E: mismo método que B y C (cajas en copiar/medir_notas.py, silbido cada 5 ms).
PRESION_D = (0.40, 0.59, 0.62, 0.73, 0.73, 0.65, 0.72, 0.40, 2.68, 2.15, 0.40, 3.86, 1.92, 0.41, 6.00)

def _canto_D():
    """XC999447_03: 3 clusters, IPU de 11.4 kHz y silbido que baja de 11.3 a 9 kHz, cae a 7.5 y sube a 10.6 kHz."""
    N = Nota
    notas = [
        N("I", 0.135, 0.033, (1500, 1500, 1594, 1594, 1594)),
        N("D", 0.170, 0.022, (2438, 2250, 2156, 2156, 2156)),
        N("I", 0.179, 0.018, (1312, 1219, 1219, 1219, 1219)),
        N("I", 0.185, 0.026, (719, 750, 750, 750, 656)),
        N("D", 0.316, 0.035, (2344, 2250, 2156, 2156, 2250)),
        N("I", 0.342, 0.025, (1125, 1125, 1125, 1086, 1031)),
        N("D", 0.394, 0.019, (2812, 2906, 2812, 2812, 2812)),
        N("I", 0.410, 0.021, (1469, 1406, 1406, 1500, 1500)),
        N("D", 0.430, 0.015, (2344, 2344, 2250, 2250, 2438)),
        N("D", 0.466, 0.057, (10969, 11438, 11516, 11133, 11438), tipo="ipu", presion=4.0),
        N("D", 0.595, 0.026, (2156, 2156, 2156, 2156, 2250)),
        N("I", 0.608, 0.034, (688, 680, 938, 695, 844)),
        N("D", 0.644, 0.018, (2844, 3000, 3000, 3000, 2906)),
        N("I", 0.660, 0.021, (1594, 1594, 1594, 1594, 1594)),
        _nota_contorno("D", [(0.685, 11438), (0.690, 11344), (0.695, 11156), (0.700, 10875), (0.705, 10594), (0.710, 10594), (0.715, 10312), (0.720, 10219), (0.725, 10031), (0.730, 9938), (0.735, 9750), (0.740, 9656), (0.745, 9562), (0.750, 9469), (0.755, 9375), (0.760, 9281), (0.765, 9188), (0.770, 9094), (0.775, 9094), (0.780, 9000), (0.785, 9000), (0.790, 9000), (0.809, 8062), (0.814, 8344), (0.819, 8531), (0.824, 8344), (0.829, 8344), (0.837, 9844), (0.842, 10219), (0.847, 10594), (0.852, 10594), (0.857, 10500), (0.862, 10594), (0.867, 10688), (0.872, 10781), (0.877, 10688), (0.882, 10594), (0.887, 10594)],
                       tipo="silbido", presion=6.0, T_gesto=0.20, fase=0.2),
    ]
    pulsos = [Pulso(0.090, 0.222, 0.8), Pulso(0.271, 0.532, 0.8), Pulso(0.550, 0.897, 5.0, rampa=0.03)]
    notas = _con_presiones(notas, PRESION_D)
    return Parametros(notas=_notas_D_cortas(notas), pulsos=pulsos, dur=0.95)


PRESION_E = (0.40, 3.50, 6.00, 0.40, 6.00, 0.40, 2.16, 2.16, 3.76, 0.40, 6.00, 0.40, 2.85, 3.55, 0.40, 2.50, 6.00)

def _canto_E():
    """XC767182_02: 3 clusters, IPU larga de 10.5 kHz y silbido que baja de 9 a 6.5 kHz y sube a 9.3 kHz."""
    N = Nota
    notas = [
        N("I", 0.105, 0.026, (1875, 1875, 1875, 1875, 1969)),
        N("I", 0.116, 0.020, (844, 844, 844, 844, 844)),
        N("D", 0.132, 0.025, (3094, 3000, 3000, 2906, 3000)),
        N("I", 0.152, 0.022, (1344, 1406, 1500, 1461, 1406)),
        N("I", 0.168, 0.026, (469, 750, 562, 562, 469)),
        N("D", 0.273, 0.026, (2156, 2250, 2156, 2156, 2219)),
        N("I", 0.298, 0.025, (1125, 1125, 1125, 1141, 938)),
        N("I", 0.312, 0.033, (469, 750, 562, 508, 469)),
        N("D", 0.350, 0.025, (3094, 3000, 3000, 3094, 3000)),
        N("I", 0.364, 0.029, (1219, 1406, 1406, 1312, 1312)),
        N("D", 0.385, 0.106, (10219, 10688, 10594, 10594, 10594), tipo="ipu", presion=4.0),
        N("D", 0.520, 0.032, (2250, 2250, 2156, 2156, 2344)),
        N("I", 0.544, 0.018, (969, 945, 844, 844, 844)),
        N("D", 0.560, 0.025, (3375, 3281, 3094, 3094, 3188)),
        N("I", 0.582, 0.028, (1625, 1625, 1781, 1562, 1781)),
        N("I", 0.597, 0.013, (562, 523, 750, 750, 656)),
        _nota_contorno("D", [(0.641, 7688), (0.646, 8812), (0.651, 8906), (0.656, 8812), (0.661, 7969), (0.666, 7781), (0.671, 7781), (0.676, 7781), (0.681, 7688), (0.686, 7688), (0.691, 7688), (0.696, 7688), (0.701, 7688), (0.706, 7500), (0.711, 7688), (0.716, 7500), (0.721, 7688), (0.726, 7219), (0.731, 7219), (0.736, 7312), (0.741, 7125), (0.746, 6844), (0.751, 6938), (0.756, 7031), (0.761, 6844), (0.766, 6562), (0.771, 6562), (0.776, 6656), (0.781, 6750), (0.786, 6469), (0.791, 6562), (0.796, 6469), (0.801, 6562), (0.806, 6469), (0.811, 6469), (0.816, 6656), (0.821, 7500), (0.826, 7500), (0.831, 7500), (0.836, 7500), (0.841, 7594), (0.846, 7781), (0.851, 7875), (0.856, 8062), (0.861, 8156), (0.866, 8156), (0.871, 8250), (0.876, 8344), (0.881, 8438), (0.886, 8531), (0.891, 8531), (0.896, 8625), (0.901, 8625), (0.906, 8250), (0.911, 8531), (0.916, 8250), (0.921, 8250), (0.926, 8719), (0.931, 9094), (0.936, 9375), (0.941, 9188), (0.946, 9094), (0.951, 9188), (0.956, 9375)],
                       tipo="silbido", presion=6.0, T_gesto=0.20, fase=0.2),
    ]
    pulsos = [Pulso(0.060, 0.205, 0.8), Pulso(0.228, 0.966, 5.0, rampa=0.03)]
    notas = _con_presiones(notas, PRESION_E)
    return Parametros(notas=_notas_D_cortas(notas), pulsos=pulsos, dur=1.03)
