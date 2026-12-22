# Essential ingredients of cowbird song

¿Qué ingredientes de un canto sintético de tordo de cabeza marrón (*Molothrus ater*) hacen falta para que
BirdNET lo reconozca como tordo? Para responderlo se copian cinco cantos reales con un modelo físico de la
siringe y se sacan o mueven ingredientes de a uno.

T. Gold y G. B. Mindlin, Laboratorio de Sistemas Dinámicos, FCEN-UBA.

- **El informe:** [`informe/informe_ingredientes_esenciales_tordo.pdf`](informe/informe_ingredientes_esenciales_tordo.pdf)
  (7 páginas; fuente en `informe/informe.tex`).
- **La guía completa del repositorio:** [`AGENTS.md`](AGENTS.md). Está pensada para leerla con un asistente de IA
  (Codex, Claude Code, etc.), pero se lee bien de corrido. Trae el mapa de archivos, la puesta en marcha, los
  valores esperados para comprobar que todo anda, cómo reproducir cada experimento y la equivalencia entre los
  nombres del informe y los del código.

## Resultado en una línea

Para BirdNET, un tordo es un silbido con su contorno de frecuencias real, con presión para sostenerlo y
precedido por otras notas. El resto de la física del modelo no cambia el reconocimiento. Un sinsonte que copia
el silbido ya pasa por tordo.

## Arranque rápido

```
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt          # Linux/Mac: .venv/bin/pip
# copiar los dos archivos de BirdNET V2.4 a modelo/ (ver modelo/LEEME.md)
XC_API_KEY=<key de xeno-canto> python descargar_audio.py
python experimentos/e0_copias.py                       # control: reales y copias, ~1 min
```

```python
from cowbird import canto
y, series = canto.sintetizar(canto.parametros_canonicos("B"))   # la copia del canto B, a 44.1 kHz
```

## Qué hay

| carpeta | qué es |
|---|---|
| `cowbird/` | el modelo (`modelo.py`), la partitura y la síntesis (`canto.py`), BirdNET (`oyente.py`), las variantes (`variantes.py`) |
| `copiar/` | cómo se copia un canto real: medir las notas y ajustar el volumen |
| `experimentos/` | `e0` control, `e1` barridos, `e2` ablaciones, `e3` silbido en el borde, `e4` imitador |
| `resultados/` | los CSV de cada experimento |
| `informe/` | el informe, su fuente y `figuras.py` |

Los audios de xeno-canto y los archivos de BirdNET no se versionan, por sus licencias. `descargar_audio.py` y
`modelo/LEEME.md` explican cómo conseguirlos.
