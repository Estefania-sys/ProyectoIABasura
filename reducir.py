"""Deja tus fotos de `fotos/` y `validacion/` listas para subir: como mucho 640 puntos de lado y sin los datos
que guarda el móvil (dónde y cuándo se hizo). Las cambia en su sitio.

    uv run reducir.py
"""

from pathlib import Path

from PIL import Image, ImageOps

from contenedor import CONTENEDORES, fotos_de

AQUI = Path(__file__).parent
MAXIMO = 640

if __name__ == "__main__":
    cambiadas = 0
    for carpeta in ("fotos", "validacion"):
        for c in CONTENEDORES:
            for foto in fotos_de(AQUI / carpeta / c):
                with Image.open(foto) as original:
                    imagen = ImageOps.exif_transpose(original).convert("RGB")
                imagen.thumbnail((MAXIMO, MAXIMO))
                destino = foto.with_suffix(".jpg")
                imagen.save(destino, "JPEG", quality=88)  # sin exif: se guarda solo la imagen
                if destino != foto:
                    foto.unlink()
                cambiadas += 1
    print(f"{cambiadas} fotos reducidas y sin datos del móvil.")
