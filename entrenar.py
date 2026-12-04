"""Un punto de partida: entrena un modelo sencillo con `fotos/` y lo guarda en `modelo/modelo.onnx`.

Mira solo los colores de la foto en una rejilla de 8 x 8 y aprende con regresión logística. Acierta poco: está
para que veas el recorrido entero funcionando. Lo que cambies o pongas en su lugar (otra forma de mirar la
foto, otro algoritmo, una red neuronal tuya, aumentos de datos...) es tu trabajo, y tu IA te puede ayudar. Lo
entrenas tú, desde cero y con tus fotos: nada de redes ni pesos entrenados por otros. Lo único fijo es lo que pide `contenedor.py`: un ONNX con la foto preparada de entrada y cinco números
de salida, uno por contenedor, en el orden de CONTENEDORES.

    uv run entrenar.py
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from sklearn.linear_model import LogisticRegression

from contenedor import CONTENEDORES, LADO, fotos_de, leer_trabajo, preparar

AQUI = Path(__file__).parent
REJILLA = 8  # la foto se mira como 8 x 8 cuadros de color
CUADRO = LADO // REJILLA


def mirar(x: np.ndarray) -> np.ndarray:
    """El color medio de cada cuadro: lo mismo que hace el AveragePool del modelo."""
    n = x.shape[0]
    return x.reshape(n, 3, REJILLA, CUADRO, REJILLA, CUADRO).mean(axis=(3, 5)).reshape(n, -1)


def leer_fotos(carpeta: Path, contenedores: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    x, y = [], []
    for c in contenedores:
        for foto in fotos_de(carpeta / c):
            x.append(preparar(foto)[0])
            y.append(CONTENEDORES.index(c))
    if not x:
        raise SystemExit(f"No hay fotos en {carpeta.name}/<contenedor>/")
    return np.stack(x), np.array(y)


def a_onnx(media: np.ndarray, desviacion: np.ndarray, pesos: np.ndarray, sesgos: np.ndarray) -> onnx.ModelProto:
    """Escribe el modelo como una cadena de operaciones de ONNX: mirar, normalizar y puntuar."""
    numeros = [
        numpy_helper.from_array(media.astype(np.float32), "media"),
        numpy_helper.from_array(desviacion.astype(np.float32), "desviacion"),
        numpy_helper.from_array(pesos.astype(np.float32), "pesos"),
        numpy_helper.from_array(sesgos.astype(np.float32), "sesgos"),
    ]
    pasos = [
        helper.make_node("AveragePool", ["foto"], ["cuadros"], kernel_shape=[CUADRO, CUADRO], strides=[CUADRO, CUADRO]),
        helper.make_node("Flatten", ["cuadros"], ["colores"]),
        helper.make_node("Sub", ["colores", "media"], ["centrados"]),
        helper.make_node("Div", ["centrados", "desviacion"], ["normalizados"]),
        helper.make_node("Gemm", ["normalizados", "pesos", "sesgos"], ["puntuaciones"], transB=1),
    ]
    grafo = helper.make_graph(
        pasos,
        "a-que-contenedor-va-esto",
        [helper.make_tensor_value_info("foto", TensorProto.FLOAT, ["n", 3, LADO, LADO])],
        [helper.make_tensor_value_info("puntuaciones", TensorProto.FLOAT, ["n", len(CONTENEDORES)])],
        numeros,
    )
    modelo = helper.make_model(grafo, opset_imports=[helper.make_opsetid("", 17)])
    modelo.ir_version = 8
    onnx.checker.check_model(modelo)
    return modelo


def entrenar(raiz: Path) -> Path:
    trabajo = leer_trabajo(raiz / "trabajo.toml")
    x, y = leer_fotos(raiz / "fotos", trabajo.contenedores)
    colores = mirar(x)
    media, desviacion = colores.mean(axis=0), colores.std(axis=0) + 1e-6
    regresion = LogisticRegression(max_iter=2000, C=1.0).fit((colores - media) / desviacion, y)
    # Cinco salidas siempre: los contenedores que no reconoces se quedan sin puntos.
    pesos = np.zeros((len(CONTENEDORES), colores.shape[1]))
    sesgos = np.full(len(CONTENEDORES), -1e4)
    for fila, clase in enumerate(regresion.classes_):
        pesos[clase] = regresion.coef_[fila] if len(regresion.classes_) > 2 else (fila * 2 - 1) * regresion.coef_[0]
        sesgos[clase] = regresion.intercept_[fila] if len(regresion.classes_) > 2 else (fila * 2 - 1) * regresion.intercept_[0]
    destino = raiz / "modelo" / "modelo.onnx"
    destino.parent.mkdir(exist_ok=True)
    onnx.save(a_onnx(media, desviacion, pesos, sesgos), str(destino))
    print(f"Entrenado con {len(y)} fotos: " + ", ".join(f"{c} {int((y == CONTENEDORES.index(c)).sum())}" for c in trabajo.contenedores))
    print(f"Guardado en {destino.relative_to(raiz).as_posix()}. Ahora: uv run comprobar.py")
    return destino


if __name__ == "__main__":
    entrenar(AQUI)
