"""Dinámica del modelo de producción del canto del tordo (Goller, Cooper & Mindlin 2025, ec. 1-7).

Variables de estado (todas adimensionales, ver MODELO.md):
    x_s, y_s  labios del lado s (s = I izquierda, D derecha); dx/dt = gamma_s y
    mu        presión del saco relativa a la externa, mu = (P_ins - P0)/p_ref (saco común a los dos lados)

Controles (muestreados a fs, interpolados linealmente dentro de cada muestra):
    k_s      tensión labial
    delta_s  fuerza de compuerta (cierre activo)
    Ah_s     apertura media de válvula, en [0, Amax] (flujo)
    o_s      fracción de la presión que impulsa los labios del lado s (= Ah_s/Amax salvo en la ablación sin válvula)
    u        compresión del saco, V = V0 (1 - u);  du = du/dt

Salida de la integración: fuente sonora por lado, q_s = v * dA_s/dt, a la tasa de integración
(fs * nsub), y las series lentas a fs.
"""
import numpy as np
from numba import njit
from scipy import signal


@njit(cache=True, fastmath=False)
def _deriv(x1, y1, x2, y2, mu, k1, k2, d1, d2, a1, a2, u, du, o1, o2, eta, xi, g1, g2, kap, cq, b0):
    # labios: Van der Pol forzado (ec. 6-7), escalado en el tiempo con gamma
    # disipación lineal: negativa inducida por el flujo de ese lado (o = A/Amax) y positiva viscosa b0
    m1 = mu * o1 - b0 + eta
    m2 = mu * o2 - b0 + eta
    dx1 = g1 * y1
    dy1 = g1 * (-k1 * x1 - x1 * x1 * y1 + m1 * y1 - d1 + xi)   # xi: fuerza aleatoria (turbulencia)
    dx2 = g2 * y2
    dy2 = g2 * (-k2 * x2 - x2 * x2 * y2 + m2 * y2 - d2 + xi)
    # saco aéreo (ec. 3-4): gas ideal + Bernoulli; raíz regularizada cerca de mu = 0
    flujo = mu * np.sqrt(2.0 / (abs(mu) + 1e-6))     # ~ sig(mu) sqrt(2|mu|)
    vrel = 1.0 - u
    dmu = (kap + mu) * du / vrel - cq * (a1 + a2) * flujo / vrel
    return dx1, dy1, dx2, dy2, dmu


@njit(cache=True)
def _sigm(z):
    return 1.0 / (1.0 + np.exp(-z))


@njit(cache=True)
def integrar_rk4(k1, k2, d1, d2, a1, a2, u, du, o1, o2, eta, xi, fs, nsub, g1, g2, kap, cq, w, b0):
    """RK4 de paso fijo h = 1/(fs nsub). Controles lineales entre muestras.

    Devuelve (fuente_I, fuente_D) a fs*nsub y (x_I, x_D, mu) a fs.
    Fuente q_s = sqrt(2 max(mu,0)) * dA_s/dt con A_s = w * softplus(x_s / w)  =>  dA/dt = sigm(x/w) * dx/dt.
    """
    n = k1.shape[0] - 1
    h = 1.0 / (fs * nsub)
    q1 = np.zeros(n * nsub)
    q2 = np.zeros(n * nsub)
    X1 = np.zeros(n)
    X2 = np.zeros(n)
    MU = np.zeros(n)
    # semilla chica: x = 0 es punto fijo exacto cuando delta = 0
    x1, y1, x2, y2, mu = -d1[0] / k1[0] + 1e-3, 0.0, -d2[0] / k2[0] + 1e-3, 0.0, 0.0
    c = np.empty((3, 10))  # controles en t, t+h/2, t+h
    for i in range(n):
        X1[i] = x1
        X2[i] = x2
        MU[i] = mu
        e = eta[i]
        z = xi[i]
        for j in range(nsub):
            # fuente en el instante (i nsub + j) h, antes del paso
            v = np.sqrt(2.0 * max(mu, 0.0))
            s1 = _sigm(x1 / w) if w > 0 else 1.0               # w <= 0: apertura lineal en x
            s2 = _sigm(x2 / w) if w > 0 else 1.0
            q1[i * nsub + j] = v * s1 * g1 * y1   # v dA/dt, con dx/dt = gamma y  [1/s]
            q2[i * nsub + j] = v * s2 * g2 * y2
            for r in range(3):
                f = (j + 0.5 * r) / nsub
                c[r, 0] = k1[i] + f * (k1[i + 1] - k1[i])
                c[r, 1] = k2[i] + f * (k2[i + 1] - k2[i])
                c[r, 2] = d1[i] + f * (d1[i + 1] - d1[i])
                c[r, 3] = d2[i] + f * (d2[i + 1] - d2[i])
                c[r, 4] = a1[i] + f * (a1[i + 1] - a1[i])
                c[r, 5] = a2[i] + f * (a2[i + 1] - a2[i])
                c[r, 6] = u[i] + f * (u[i + 1] - u[i])
                c[r, 7] = du[i] + f * (du[i + 1] - du[i])
                c[r, 8] = o1[i] + f * (o1[i + 1] - o1[i])
                c[r, 9] = o2[i] + f * (o2[i + 1] - o2[i])
            p = c[0]
            r1 = _deriv(x1, y1, x2, y2, mu, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], e, z, g1, g2, kap, cq, b0)
            p = c[1]
            r2 = _deriv(x1 + 0.5 * h * r1[0], y1 + 0.5 * h * r1[1], x2 + 0.5 * h * r1[2], y2 + 0.5 * h * r1[3],
                        mu + 0.5 * h * r1[4], p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], e, z, g1, g2, kap, cq, b0)
            r3 = _deriv(x1 + 0.5 * h * r2[0], y1 + 0.5 * h * r2[1], x2 + 0.5 * h * r2[2], y2 + 0.5 * h * r2[3],
                        mu + 0.5 * h * r2[4], p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], e, z, g1, g2, kap, cq, b0)
            p = c[2]
            r4 = _deriv(x1 + h * r3[0], y1 + h * r3[1], x2 + h * r3[2], y2 + h * r3[3],
                        mu + h * r3[4], p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], e, z, g1, g2, kap, cq, b0)
            x1 += h / 6 * (r1[0] + 2 * r2[0] + 2 * r3[0] + r4[0])
            y1 += h / 6 * (r1[1] + 2 * r2[1] + 2 * r3[1] + r4[1])
            x2 += h / 6 * (r1[2] + 2 * r2[2] + 2 * r3[2] + r4[2])
            y2 += h / 6 * (r1[3] + 2 * r2[3] + 2 * r3[3] + r4[3])
            mu += h / 6 * (r1[4] + 2 * r2[4] + 2 * r3[4] + r4[4])
    return q1, q2, X1, X2, MU


@njit(cache=True)
def traquea(s, nT, r, alfa):
    """Tubo cerrado-abierto con una reflexión: P_i[n] = s[n] - r LP(P_i)[n-nT];  salida (1-r) P_i[n - nT/2].

    LP es un pasa-bajos de un polo (coeficiente alfa) sobre la onda reflejada: en el extremo abierto las
    frecuencias altas se irradian más y se reflejan menos (alfa = 1 recupera la reflexión plana de Perl 2011)."""
    n = s.shape[0]
    pi = np.zeros(n)
    out = np.zeros(n)
    m = nT // 2
    lp = 0.0
    for i in range(n):
        if i >= nT:
            lp += alfa * (pi[i - nT] - lp)
        pi[i] = s[i] - r * lp
        out[i] = (1.0 - r) * pi[i - m] if i >= m else 0.0
    return out


def oec_sos(fs, Ch, Lg, Lb, Rb, Rh):
    """OEC + glotis + pico (Perl et al. 2011) como filtro lineal. Salida: presión radiada ~ Lb di3/dt.

    Circuito: P_t -> Lg (glotis, inertancia) -> nodo; del nodo a tierra, la rama OEC (Rh + 1/(s Ch))
    en paralelo con la rama pico (Lb s + Rb). Con Zp = Zc || Zb e i3 = Vn/Zb:
        H(s) = Rb Zp / ((Lg s + Zp) Zb) = Rb (1 + Rh Ch s) / (Lg s D(s) + (1 + Rh Ch s) Zb),
        D(s) = (1 + Rh Ch s) + Ch s Zb.
    Es el mismo sistema que las 3 EDO de Perl 2011 (test_modelo.py lo compara). Perl toma Rb i3 como salida;
    acá se usa la presión radiada, proporcional a la derivada del caudal en el pico (monopolo):
        H_rad(s) = Lb s i3/P_t = Lb s (1 + Rh Ch s) / (Lg s D(s) + (1 + Rh Ch s) Zb).
    """
    P = np.polynomial.polynomial
    zc_num, zc_den = [1.0, Rh * Ch], [0.0, Ch]          # Zc = (1 + Rh Ch s)/(Ch s)
    zb = [Rb, Lb]                                         # Zb = Rb + Lb s
    # Zp = Zc Zb / (Zc + Zb) = zc_num*zb / (zc_num + zc_den*zb)
    zp_num = P.polymul(zc_num, zb)
    zp_den = P.polyadd(zc_num, P.polymul(zc_den, zb))
    # i3/P_t = zc_num / (Lg s zp_den + zp_num)   (zb se cancela);  salida Lb s i3
    num = P.polymul(zc_num, [0.0, Lb])
    den = P.polyadd(P.polymul([0.0, Lg], zp_den), zp_num)
    b, a = num[::-1], den[::-1]
    z, p, k = signal.tf2zpk(b, a)
    zd, pd, kd = signal.bilinear_zpk(z, p, k, fs)
    return signal.zpk2sos(zd, pd, kd), (b, a)
