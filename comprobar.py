"""Comprueba tu trabajo antes de subirlo: `trabajo.toml`, el modelo y cuánto acierta con TUS fotos de
`validacion/`, que no se usan para entrenar.

    uv run comprobar.py

La nota la ponen las fotos del profesor, no estas: aquí ves si vas bien, no tu nota.
"""

import hashlib
import sys
from pathlib import Path

from PIL import Image

from contenedor import Modelo, TrabajoMalEscrito, fotos_de, medir, revisar_modelo, revisar_trabajo, texto_de_trabajo

AQUI = Path(__file__).parent
GRANDE = 2 * 1024 * 1024


def huella(ruta: Path) -> str:
    return hashlib.sha256(ruta.read_bytes()).hexdigest()


def tiene_gps(ruta: Path) -> bool:
    try:
        with Image.open(ruta) as imagen:
            return 34853 in imagen.getexif()  # GPSInfo: dónde se hizo la foto
    except OSError:
        return False


def comprobar(raiz: Path) -> int:
    fallos = 0
    try:
        trabajo, errores, avisos = revisar_trabajo(texto_de_trabajo(raiz / "trabajo.toml"))
    except TrabajoMalEscrito as error:
        trabajo, errores, avisos = None, [str(error)], []
    print("trabajo.toml")
    for e in errores:
        print(f"  ✗ {e}")
    for a in avisos:
        print(f"  ! {a}")
    if trabajo is None:
        return 1
    fallos += len(avisos)
    if not avisos:
        print("  ✓ se entiende, y el profesor puede hacer tus fotos con su móvil")
    print(f"  Contenedores: {', '.join(trabajo.contenedores)} · tu nota llega como mucho a {trabajo.tope}")
    print(f"  El profesor te medirá con sus juegos de fotos: {', '.join(trabajo.juegos())}")

    print("\nTus fotos")
    entrenamiento = {c: fotos_de(raiz / "fotos" / c) for c in trabajo.contenedores}
    validacion = {c: fotos_de(raiz / "validacion" / c) for c in trabajo.contenedores}
    for c in trabajo.contenedores:
        print(f"  {c:9} {len(entrenamiento[c]):4} para entrenar · {len(validacion[c]):4} para validar")
    todas = [f for g in (entrenamiento, validacion) for fotos in g.values() for f in fotos]
    repetidas = {huella(f) for f in sum(entrenamiento.values(), [])} & {huella(f) for f in sum(validacion.values(), [])}
    if repetidas:
        fallos += 1
        print(f"  ✗ {len(repetidas)} fotos están a la vez en fotos/ y en validacion/: así la validación no mide nada")
    grandes = [f for f in todas if f.stat().st_size > GRANDE]
    con_gps = [f for f in todas if tiene_gps(f)]
    if grandes or con_gps:
        fallos += 1
        print(f"  ! {len(grandes)} fotos de más de 2 MB y {len(con_gps)} que guardan dónde se hicieron: uv run reducir.py")

    print("\nModelo")
    problemas = revisar_modelo(raiz / "modelo" / "modelo.onnx")
    for p in problemas:
        print(f"  ✗ {p}")
    if problemas:
        return 1
    modelo = Modelo(raiz / "modelo" / "modelo.onnx")
    print("  ✓ modelo.onnx se acepta")
    aciertos, total, confusion = medir(modelo, validacion, trabajo.contenedores)
    if total == 0:
        print("  Sin fotos en validacion/<contenedor>/ no se puede saber cuánto acierta.")
        return 1
    print(f"\nCon tus {total} fotos de validación acierta {aciertos} ({aciertos / total:.0%})")
    print("  " + " " * 10 + "dice →  " + " ".join(f"{d[:8]:>8}" for d in trabajo.contenedores))
    for real, fila in confusion.items():
        print(f"  {real:>10} " + " " * 8 + " ".join(f"{fila[d]:>8}" for d in trabajo.contenedores))
    print(f"\nSi el profesor sacara lo mismo, tu primera nota sería {trabajo.tope * aciertos / total:.1f} de {trabajo.tope}.")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")  # una consola de Windows sin UTF-8 no rompe por un ✓
    sys.exit(comprobar(AQUI))
