"""Baja de xeno-canto las grabaciones que usa el trabajo y corta los cinco cantos que se copian.

    XC_API_KEY=<tu key de xeno-canto>  python descargar_audio.py

Deja en audio/completos/ las grabaciones completas (los 5 cantos, los fondos de la prueba con ruido y el sinsonte)
y en audio/recortes/A.wav ... E.wav los cantos copiados (48 kHz). Los audios no se versionan: sus licencias
(CC BY-NC-SA / BY-NC-ND) son de sus autores; ver CANTOS más abajo y el README."""
import os
import sys
import time

import requests
import soundfile as sf

from cowbird import oyente

API = "https://xeno-canto.org/api/3/recordings"

# canto -> (grabación, primera y última muestra del recorte a 48 kHz, autor). El recorte sale de una detección
# del canto por energía (banda de 1 a 12 kHz, 12 dB sobre el piso, 50 ms de margen) sobre la grabación completa.
CANTOS = {
    "A": ("XC645459", 482399, 550080, "Bobby Wilcox"),        # 10.05 a 11.46 s
    "B": ("XC542581", 89280, 131520, "Bobby Wilcox"),         # 1.86 a 2.74 s
    "C": ("XC408771", 360480, 405600, "Frank Lambert"),       # 7.51 a 8.45 s
    "D": ("XC999447", 1257600, 1299360, "Scott Crabtree"),    # 26.20 a 27.07 s
    "E": ("XC767182", 432000, 477600, "Richard E. Webster"),  # 9.00 a 9.95 s
}
OTRAS = list(oyente.FONDOS) + ["XC321902"]          # fondos para la prueba con ruido y el sinsonte imitador


def bajar(xc, key, carpeta):
    hechos = list(carpeta.glob(f"{xc}.*"))
    if hechos:
        return hechos[0]
    r = requests.get(API, params={"query": f"nr:{xc[2:]}", "key": key}, timeout=60)
    r.raise_for_status()
    rec = r.json()["recordings"][0]
    ext = os.path.splitext(rec["file-name"])[1].lower() or ".mp3"
    ruta = carpeta / f"{xc}{ext}"
    a = requests.get(rec["file"], timeout=300)
    a.raise_for_status()
    ruta.write_bytes(a.content)
    print(f"{xc}: {rec['gen']} {rec['sp']}, {rec['rec']}, {rec['lic']}")
    time.sleep(1)
    return ruta


def main():
    key = os.environ.get("XC_API_KEY")
    if not key:
        sys.exit("Falta la variable de entorno XC_API_KEY (la key de tu cuenta de xeno-canto)")
    completos, recortes = oyente.AUDIO / "completos", oyente.AUDIO / "recortes"
    completos.mkdir(parents=True, exist_ok=True)
    recortes.mkdir(parents=True, exist_ok=True)
    for xc in dict.fromkeys([c[0] for c in CANTOS.values()] + OTRAS):
        bajar(xc, key, completos)
    for canto, (xc, i0, i1, _) in CANTOS.items():
        y = oyente.cargar(next(completos.glob(f"{xc}.*")))
        sf.write(recortes / f"{canto}.wav", y[i0:i1], oyente.SR)
    print("listo:", oyente.AUDIO)


if __name__ == "__main__":
    main()
