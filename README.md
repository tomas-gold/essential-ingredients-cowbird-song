# Essential ingredients of cowbird song

Código para sintetizar cantos del tordo de cabeza marrón (*Molothrus ater*) con un modelo físico de la siringe,
copiar cantos reales y medir con BirdNET qué ingredientes del canto hacen falta para que suene a tordo.

T. Gold y G. B. Mindlin, Laboratorio de Sistemas Dinámicos, FCEN-UBA.

## Qué hay

| carpeta / archivo | qué es |
|---|---|
| `cowbird/modelo.py` | el integrador: labios (van der Pol con válvula), saco aéreo, tráquea y boca |
| `cowbird/canto.py` | un canto = notas + pulsos respiratorios; `sintetizar(par)`; las partituras de los cantos A a E |
| `cowbird/oyente.py` | BirdNET como oyente: logit de *M. ater*; fondo real para la prueba con ruido |
| `cowbird/variantes.py` | los cambios que hacen los experimentos y la evaluación (4 semillas, limpio y con ruido) |
| `descargar_audio.py` | baja de xeno-canto las grabaciones y corta los cinco cantos que se copian |
| `copiar/` | cómo se copia un canto: `medir_notas.py` (tiempos y f0) y `ajustar_presiones.py` (volumen de cada nota) |
| `experimentos/` | `e0_copias`, `e1_barridos`, `e2_ablaciones`, `e3_silbido_en_el_borde`, `e4_imitador` |
| `resultados/` | los CSV que salen de cada experimento |

## Instalar

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt      # en Linux/Mac: .venv/bin/pip
```

Además hacen falta:
1. **El modelo de BirdNET** en `modelo/` (ver `modelo/LEEME.md`).
2. **Los audios**: `XC_API_KEY=<key de xeno-canto> python descargar_audio.py`. No se versionan; son de sus autores
   (licencias CC de xeno-canto).

## Sintetizar un canto

```python
import soundfile as sf
from cowbird import canto

par = canto.parametros_canonicos("B")                 # la copia del canto B
y, series = canto.sintetizar(par)                      # audio a 44.1 kHz y series internas (x, P, delta, ...)
sf.write("B.wav", y, canto.FS)

y2, _ = canto.sintetizar(canto.parametros_canonicos("B", sin_valvula=True))   # una ablación
```

## Copiar un canto

1. Marcar cada nota con una caja (tiempo y banda de frecuencia) en `copiar/medir_notas.py` y correrlo: da inicio,
   duración y f0 de cada nota.
2. Escribir la partitura en `cowbird/canto.py`: lado de cada nota (menos de 2 kHz izquierdo, de 2 a 4 kHz derecho;
   IPU y silbido derechos), tiempos, f0 y pulsos espiratorios.
3. `python copiar/ajustar_presiones.py B` ajusta el volumen de cada nota; la tupla que imprime va en `PRESION_B`.

## Reproducir los experimentos

```
python experimentos/e0_copias.py                # control: reales y copias        (~1 min)
python experimentos/e1_barridos.py              # 23 parámetros x 21 valores      (horas)
python experimentos/e2_ablaciones.py            # 30 ablaciones
python experimentos/e3_silbido_en_el_borde.py   # usa resultados/barridos.csv
python experimentos/e4_imitador.py              # sinsonte que imita al tordo
```

`NPROC` fija cuántos procesos corren en paralelo (8 por defecto). `python -m cowbird.variantes` es un chequeo rápido.
