# Guía para asistentes de IA (y para quien los use)

Este archivo es para que un asistente de IA (Codex, Claude Code, Copilot, etc.) entienda el repositorio sin
tener que adivinar. Una persona también lo puede leer de corrido: es el mapa completo del trabajo.

El informe que resume todo es `informe/informe_ingredientes_esenciales_tordo.pdf`, y su fuente es
`informe/informe.tex`. Cada paso del informe cita el archivo de este repositorio que lo hace.

## La pregunta

¿Qué ingredientes de un canto sintético de tordo (*Molothrus ater*) hacen falta para que BirdNET, un
clasificador entrenado con grabaciones reales, lo reconozca como tordo? El método tiene tres pasos:

1. copiar cinco cantos reales (A a E) con un modelo físico de la siringe;
2. sacar o mover ingredientes de a uno;
3. ver cuándo deja de ser reconocido.

## Mapa del repositorio

| ruta | qué hace |
|---|---|
| `cowbird/modelo.py` | las ecuaciones: labios, saco aéreo, fuente (integrador RK4 con numba), tráquea y boca (filtro de Perl 2011) |
| `cowbird/canto.py` | la partitura (`Nota`, `Pulso`, `Parametros`), los comandos (`controles`), `sintetizar` y las copias A a E (`parametros_canonicos`) |
| `cowbird/oyente.py` | BirdNET como oyente: `puntuar(audios)` devuelve el logit de *M. ater*; `con_ruido` mezcla fondo real a SNR 20 dB |
| `cowbird/variantes.py` | todo lo que cambian los experimentos (ablaciones, deformaciones del silbido…) y `evaluar` / `correr` |
| `descargar_audio.py` | baja de xeno-canto las grabaciones y corta los cinco cantos reales en `audio/recortes/A.wav … E.wav` |
| `copiar/medir_notas.py` | paso 1 de la copia: tiempo, duración y f0 de cada nota del canto real |
| `copiar/ajustar_presiones.py` | paso 2 de la copia: el volumen de cada nota (imprime la tupla `PRESION_X`) |
| `experimentos/e0_copias.py` | control: ¿se reconocen los reales y sus copias? |
| `experimentos/e1_barridos.py` | 23 parámetros × 21 valores: ¿cuánto se puede mover cada uno? |
| `experimentos/e2_ablaciones.py` | 30 variantes: ¿qué pasa si un ingrediente no está? |
| `experimentos/e3_silbido_en_el_borde.py` | las ablaciones con el silbido apenas reconocido |
| `experimentos/e4_imitador.py` | un sinsonte que imita al tordo: ¿BirdNET lo confunde? |
| `resultados/*.csv` | lo que escribe cada experimento (ver abajo) |
| `informe/figuras.py` | todas las figuras del informe (`informe/fig_*.pdf`) |
| `informe/informe.tex` | el informe (LaTeX) |
| `modelo/` | acá van los archivos de BirdNET (no versionados; ver `modelo/LEEME.md`) |
| `audio/` | lo llena `descargar_audio.py` (no versionado) |

## Puesta en marcha

Hace falta Python 3.11. Las versiones exactas están en `requirements.txt`.

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt     # Linux/Mac: .venv/bin/pip
```

Además hacen falta dos cosas que no se versionan por licencia:

1. **BirdNET GLOBAL 6K V2.4.** Copiar `BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite` y
   `BirdNET_GLOBAL_6K_V2.4_Labels.txt` a `modelo/`. Vienen con BirdNET-Analyzer, y los sha256 están en
   `modelo/LEEME.md`.
2. **Los audios de xeno-canto.** Hace falta una key gratuita de la API v3 (cuenta en xeno-canto.org). Con ella:
   `XC_API_KEY=<key> python descargar_audio.py`. Baja 9 grabaciones a `audio/completos/` y corta los cinco
   cantos en `audio/recortes/`. Los recortes salen bit a bit iguales a los usados en el trabajo, porque los
   índices de muestra están fijos en `CANTOS`.

Todos los comandos se corren desde la raíz del repositorio.

## Comprobar que todo anda

```
python -m cowbird.variantes          # ~1 min la primera vez (numba compila). Imprime logits ~3.7 e "ok"
python experimentos/e0_copias.py     # ~1 min. Debe reproducir resultados/copias.csv
```

Valores esperados de `e0` (logit de *M. ater*; reconocido si es ≥ 0):

| canto | real | copia | copia con ruido de fondo |
|---|---|---|---|
| A | 4.78 | 3.70 | 2.20 |
| B | 6.11 | 2.52 | 2.45 |
| C | 6.62 | 3.53 | 0.34 |
| D | 4.38 | 3.12 | 1.39 |
| E | 5.37 | 4.23 | 4.12 |

Si estos números salen iguales, la cadena modelo → audio → BirdNET está bien armada.

## Reproducir los experimentos

| comando | tiempo aprox. (8 procesos) | escribe |
|---|---|---|
| `python experimentos/e0_copias.py` | 1 min | `resultados/copias.csv` |
| `python experimentos/e1_barridos.py` | varias horas (2330 cantos × 4 semillas) | `resultados/barridos.csv` y la tabla de cuáles deciden |
| `python experimentos/e1_barridos.py --tabla` | segundos | solo la tabla, leyendo el csv |
| `python experimentos/e2_ablaciones.py` | decenas de minutos | `resultados/ablaciones.csv` |
| `python experimentos/e3_silbido_en_el_borde.py` | decenas de minutos; necesita `barridos.csv` | `resultados/silbido_en_el_borde.csv` |
| `python experimentos/e4_imitador.py` | 1 min | `resultados/imitador.csv` |
| `python informe/figuras.py` | 1 min | `informe/fig_*.pdf` |

Variables de entorno:

- `NPROC`: procesos en paralelo, 8 por defecto. Bajarlo si falta memoria.
- `BIRDNET_HILOS`: hilos de BirdNET por proceso. `variantes.py` lo fija en 1.

Para compilar el informe hacen falta las figuras ya generadas:

```
cd informe && pdflatex -jobname=informe_ingredientes_esenciales_tordo informe.tex   # dos veces
```

## Columnas de los resultados

- `copias.csv`: `canto, logit_real, logit_copia, logit_copia_ruido, top1_copia`.
- `barridos.csv`: `canto, parametro, valor, logit_m, logit_ruido_m`. Los nombres de `parametro` son las claves
  de `BARRIDOS` en `e1_barridos.py`.
- `ablaciones.csv`: `canto, grupo, variante, logit_m, logit_ruido_m, top1`. La fila `copia` es el canto
  canónico.
- `silbido_en_el_borde.csv`: `canto, factor_silbido, variante, logit_m, logit_ruido_m`. La fila `borde` es el
  canto con el silbido en el borde, sin otros cambios.
- `imitador.csv`: `inicio_s, logit_tordo, top1`, una fila por ventana de 3 s.

`logit_m` es la media sobre 4 semillas del ruido del modelo; `logit_ruido_m`, lo mismo sobre fondo real a
SNR 20 dB.

## Criterios (los mismos que el informe)

- **Reconocido:** logit ≥ 0.
- **Un parámetro decide** (`e1`): el logit cae debajo de 0 sin alejarse más de un factor 2 del valor canónico
  (±6 dB en la ganancia de los clusters). Decide si pasa en al menos 3 de los 5 cantos. Está implementado en
  `se_pierde` de `e1_barridos.py`.
- **Silbido en el borde** (`e3`): el factor de f0 del silbido donde el barrido da logit 0.5, interpolado en
  `barridos.csv`. Un cambio decide en el borde si baja el logit más de 1 en al menos 3 de los 5 cantos.

## Nombres en el código y en el informe

| informe | código | dónde |
|---|---|---|
| η (compresión del saco) | `u`; η̇ es `du` | `canto.controles` |
| β | `kappa` | `Parametros` |
| ζ (ruido de presión) | `eta` en `modelo.integrar_rk4` (¡no es la compresión!) | `ruido_presion` en `Parametros` |
| ξ (ruido de fuerza) | `xi`; desvío `ruido_fuerza` | |
| k_s, δ_s, A_s, o_s | `k_I/k_D`, `delta_I/D`, `A_I/D`, `o_I/D` | salida de `canto.controles` |
| μ (presión del saco) | `P` en las series de `sintetizar` | |
| D, μ_ref | `magnitud_compuerta`, `MU_REF` | |
| τ_lib, τ_cie, τ_tens | `tau_liberacion`, `tau_cierre`, `tau_tension` | |
| a_f | `a_f0` | `k_de_f0`, `f0_de_k` |
| t_n, d_n, f_n(t), s_n | `Nota.t`, `Nota.dur`, `Nota.f0`, `Nota.lado` | |
| μ_n, T_n, φ_n | `Nota.presion`, `Nota.T_gesto`, `Nota.fase` (si es None, `fase_compuerta`) | |
| t_0^p, t_1^p, μ_p | `Pulso.t0`, `Pulso.t1`, `Pulso.presion` | |
| L, r, f_c | `L_traquea`, `r_traquea`, `fc_reflexion` | |
| boca (L_g, L_b, R_b, R_h, C_h) | `oec` | `modelo.oec_sos` |
| lado izquierdo / derecho | `"I"` / `"D"` | |
| valores canónicos | `canto.parametros_canonicos("A")` … `("E")` | |

## Tareas típicas

**Sintetizar y escuchar un canto**

```python
import soundfile as sf
from cowbird import canto
y, s = canto.sintetizar(canto.parametros_canonicos("B"))    # audio a 44.1 kHz y series internas
sf.write("B.wav", y, canto.FS)
```

**Puntuar un audio cualquiera con BirdNET**

```python
from cowbird import oyente
y = oyente.cargar("algo.wav")          # mono a 48 kHz; hasta 3 s (puntuar lo centra en la ventana)
print(oyente.puntuar([y])[0])          # logit, confianza, puesto del tordo, especie más probable
```

**Probar una variante nueva**

Se arma un `Parametros` modificado y se lo pasa a `variantes.evaluar`, que sintetiza con las 4 semillas y
puntúa limpio y con ruido:

```python
from dataclasses import replace
from cowbird import variantes as v
par = replace(v.base("C"), r_traquea=0.3)             # un campo de Parametros
r = v.evaluar(dict(par=par, tipo="C"))
print(v.media(r))                                     # (logit medio limpio, con ruido)
```

Para cambiar la partitura (notas, pulsos) conviene mirar las funciones de `variantes.py`, como
`factor_f0_tipo`, `contorno_silbido` o `sin_ipu`. Para cambiar el audio ya sintetizado está `post_audio`.

**Copiar un canto nuevo**

1. Agregar su grabación a `CANTOS` en `descargar_audio.py`.
2. Marcar sus notas con cajas en `CAJAS` de `copiar/medir_notas.py` y correrlo.
3. Escribir `_canto_X` en `cowbird/canto.py` copiando el formato de `_canto_B`.
   - Lado: menos de 2 kHz izquierdo, de 2 a 4 kHz derecho; IPU y silbido, derechos.
   - Pulsos a mano sobre el espectrograma; μ_p entre 0.6 y 0.8 en los clusters y 5 en el silbido.
4. Correr `python copiar/ajustar_presiones.py X` y pegar la tupla que imprime en `PRESION_X`.
5. Agregar `"X"` a `parametros_canonicos`, a `DESFASE` y a `CANTOS` en `variantes.py`.

## Cosas que conviene saber

- Los recortes reales empiezan unos ms antes de la primera nota. El sintético de B a E arranca 80 ms antes
  (`DESFASE`), porque el saco necesita presión previa. Para comparar con el real se descartan esos 80 ms.
- `sintetizar` normaliza el audio a −1 dBFS de pico. BirdNET ve siempre un canto centrado en una ventana de 3 s
  con fundidos de 5 ms (`oyente.centrar`).
- El modelo integra a 44.1 kHz × 20 subpasos. Cambiar `nsub` cambia el resultado.
- Los resultados de `e1`, `e2` y `e3` se calcularon con el mismo código antes de separarlo en este repositorio.
  `e0` se volvió a correr acá y sus filas coinciden exactamente con las filas canónicas de esos CSV.
- Los audios de xeno-canto tienen licencias CC BY-NC-SA o BY-NC-ND de sus autores, y BirdNET, CC BY-NC-SA 4.0.
  No se suben al repositorio.
