"""El oyente: BirdNET GLOBAL 6K V2.4 (FP32, 6522 clases), sin filtro geográfico.

Reproduce el preprocesado de birdnet_analyzer 2.4.0: mono, 48 kHz (librosa, kaiser_fast), ventanas de 3 s.
La medida es el logit de la clase "Molothrus ater_Brown-headed Cowbird"; reconocido = logit >= 0 (confianza 0.5).
Un canto sintético (~1 s) va centrado en una ventana de 3 s, con rampas de 5 ms en los bordes.

    from cowbird import oyente
    oyente.puntuar([audio_48k, ...])   # -> lista de dicts: logit, conf, rank, top1

Los tres archivos del modelo van en modelo/ (ver README)."""
import os
from pathlib import Path

import numpy as np
from scipy import signal

RAIZ = Path(__file__).resolve().parents[1]
MODELO = RAIZ / "modelo"
AUDIO = RAIZ / "audio"                  # lo llena descargar_audio.py
SR = 48000
VENTANA = 3 * SR
CLASE = "Molothrus ater_Brown-headed Cowbird"

_interp = None
_etiquetas = None


def etiquetas():
    global _etiquetas
    if _etiquetas is None:
        with open(MODELO / "BirdNET_GLOBAL_6K_V2.4_Labels.txt", encoding="utf-8") as f:
            _etiquetas = [l.strip() for l in f if l.strip()]
    return _etiquetas


def _interprete():
    global _interp
    if _interp is None:
        from ai_edge_litert.interpreter import Interpreter
        _interp = Interpreter(model_path=str(MODELO / "BirdNET_GLOBAL_6K_V2.4_Model_FP32.tflite"),
                              num_threads=int(os.environ.get("BIRDNET_HILOS", os.cpu_count())))
        _interp.allocate_tensors()
    return _interp


def logits(ventanas, lote=64):
    """(n, 144000) float32 -> (n, 6522) logits crudos."""
    it = _interprete()
    i_in, i_out = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    out, forma = [], None
    for k in range(0, len(ventanas), lote):
        x = np.ascontiguousarray(ventanas[k:k + lote], dtype=np.float32)
        if forma != x.shape:
            it.resize_tensor_input(i_in, x.shape)
            it.allocate_tensors()
            forma = x.shape
        it.set_tensor(i_in, x)
        it.invoke()
        out.append(it.get_tensor(i_out).copy())
    return np.concatenate(out)


def fade(y, ms=5):
    """Rampa coseno de 5 ms en los bordes."""
    y = np.array(y, np.float32)
    n = int(ms * 1e-3 * SR)
    w = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    y[:n] *= w
    y[-n:] *= w[::-1]
    return y


def centrar(y):
    """Un canto de menos de 3 s, centrado en una ventana de 3 s (lo que sobra, ceros)."""
    v = np.zeros(VENTANA, np.float32)
    y = y[:VENTANA]
    i = (VENTANA - len(y)) // 2
    v[i:i + len(y)] = y
    return v


def puntuar(audios):
    """Lista de arrays a 48 kHz (de hasta 3 s) -> lista de dict(logit, conf, rank, top1)."""
    L = logits(np.stack([centrar(fade(a)) for a in audios]))
    i = etiquetas().index(CLASE)
    out = []
    for l in L:
        out.append(dict(logit=float(l[i]), conf=float(1 / (1 + np.exp(-l[i]))),
                        rank=int((l > l[i]).sum()) + 1, top1=etiquetas()[int(l.argmax())]))
    return out


def a_48k(y, fs=44100):
    """El modelo de canto sintetiza a 44.1 kHz; BirdNET quiere 48 kHz."""
    return signal.resample_poly(y, 160, 147).astype(np.float32) if fs == 44100 else np.asarray(y, np.float32)


def cargar(ruta):
    """Como birdnet_analyzer: mono, 48 kHz, kaiser_fast."""
    import librosa
    y, _ = librosa.load(str(ruta), sr=SR, mono=True, res_type="kaiser_fast")
    return y.astype(np.float32)


def real(canto):
    """Recorte del canto real que copia el sintético 'A' a 'E' (audio/recortes/, de descargar_audio.py)."""
    import soundfile as sf
    y, fs = sf.read(AUDIO / "recortes" / f"{canto}.wav", dtype="float32")
    assert fs == SR
    return y


# ------------------------------------------------------------------ fondo real para la prueba con ruido
FONDOS = ("XC645459", "XC309998", "XC542581", "XC550246", "XC408771", "XC192083")
_fondos = None


def _banda(y, f1=1000, f2=12000):
    return signal.sosfiltfilt(signal.butter(4, [f1, f2], "band", fs=SR, output="sos"), y)


def fondos():
    """En cada una de 6 grabaciones de tordo, los 3 s con menos energía en 1-12 kHz."""
    global _fondos
    if _fondos is None:
        _fondos = []
        for xc in FONDOS:
            x = cargar(next((AUDIO / "completos").glob(f"{xc}.*")))
            e = np.convolve(_banda(x) ** 2, np.ones(SR // 10), "valid")[:: SR // 20]
            i = int(np.argmin(np.convolve(e, np.ones(60), "valid"))) * (SR // 20)
            _fondos.append(x[i:i + VENTANA].astype(np.float32))
    return _fondos


def con_ruido(y, snr_db=20, k=0):
    """El canto centrado sobre el fondo k, a la SNR dada (potencias en la banda de 1 a 12 kHz)."""
    r = fondos()[k % len(FONDOS)]
    g = np.sqrt(np.mean(_banda(y) ** 2) / np.mean(_banda(r) ** 2) / 10 ** (snr_db / 10))
    out = g * r.copy()
    i = (len(r) - len(y)) // 2
    out[i:i + len(y)] += fade(y)
    return out
