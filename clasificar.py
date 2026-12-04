"""¿A qué contenedor va esto? Dile una foto o una carpeta de fotos y te dice el contenedor de cada una.

    uv run clasificar.py ruta\\a\\una\\foto.jpg
    uv run clasificar.py ruta\\a\\una\\carpeta

Es lo mismo que hace la corrección del aula con las fotos del profesor.
"""

import sys
from pathlib import Path

from contenedor import Modelo, fotos_de, leer_trabajo

AQUI = Path(__file__).parent

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    trabajo = leer_trabajo(AQUI / "trabajo.toml")
    modelo = Modelo(AQUI / "modelo" / "modelo.onnx")
    ruta = Path(sys.argv[1])
    for foto in fotos_de(ruta) if ruta.is_dir() else [ruta]:
        print(f"{foto.name}: {modelo.contenedor(foto, trabajo.contenedores)}")
