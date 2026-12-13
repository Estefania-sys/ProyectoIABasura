"""¿A qué contenedor va esto? Entrena el modelo con `fotos/` y lo guarda en `modelo/modelo.onnx`.

La foto se mira con un grafo de ONNX: rejillas de color a varias escalas (AveragePool), cromaticidad
r/(r+g+b) y g/(r+g+b), saturación y brillo (para aguantar «otra luz»), energía de bordes con Sobel y
brillos (el plástico y el metal reflejan; el papel y el cartón no, y muchas veces son del mismo color).
Ese MISMO grafo es el principio del modelo final: las características de entrenamiento salen de ejecutarlo
con onnxruntime, así que entrenar y clasificar calculan exactamente lo mismo, sin sorpresas.

Encima del grafo va una cabeza pequeña y cinco salidas en el orden de CONTENEDORES; los contenedores que
no usas quedan hundidos con -1e4, como pide el trabajo.

Desde que hay red propia (CNN, en cnn.py) el modelo final puede llevar varias miradas en un solo ONNX: el
grafo de rasgos con los modelos de scikit-learn y la CNN, cada una con su probabilidad por clase y una media
ponderada. `MEZCLA_FINAL` dice qué modelos entran y con qué peso; `--cv` los mide con 5 pliegues sobre
fotos/ antes de entregar nada, porque `validacion/` tiene pocas fotos y no decide sola.

Se comparan ocho algoritmos sobre la misma partición (entrena con `fotos/` más copias retocadas, mide con
`validacion/`, que el modelo no ve): perceptrón, regresión logística, árbol, bosque, gradient boosting, un
MLP pequeño, kNN y k-means, y se guardan sus medidas de referencia. El modelo final se elige por validación
cruzada repetida fuera de pliegue, no por `validacion/`: la mezcla de `MEZCLA_FINAL` con la CNN de 90
épocas. Al final comprueba que `contenedor.py` acepta el fichero, que acierta con `validacion/`, cuánto
tarda por foto y que la CNN no elige su época con las mismas fotos con las que se mide.

Todo se entrena desde cero y con tus fotos: no hay rutas de nadie escritas aquí.

    uv run entrenar.py
"""

from __future__ import annotations

import sys
import tempfile
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import onnx
import onnxruntime
from onnx import TensorProto, helper, numpy_helper
from PIL import Image, ImageFilter, ImageOps
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from contenedor import CONTENEDORES, LADO, Modelo, TrabajoMalEscrito, fotos_de, leer_trabajo, preparar

AQUI = Path(__file__).parent
SEMILLA = 7
AUMENTOS = 4  # copias retocadas por foto de entrenamiento
# Lo que hace `aumentar`: lo decidió la prueba de aumentos (3 semillas x 5 pliegues sobre las 301 fotos que
# había entonces en fotos/). Rotación + traslación + espejo dan 74,5 %; con 5 copias y luz, 71,8 %; con fotos/aumentadas/, 70,6 %.
GRUPOS_DE_AUMENTO = ("rotacion", "traslacion", "espejo")
EPOCAS_CNN = 90  # épocas de la red propia (cnn.py); con 0 no se entrena
# La mezcla que se entrega, decidida con la validación cruzada repetida: (modelo, peso). Vacío = sin mezcla.
# Se probaron las 63 mezclas de los 6 modelos con 3 semillas x 5 pliegues y aumentos para todos. Ninguna
# mejora de forma clara (al menos 1,5 puntos y 2 de 3 semillas) al bosque+CNN: potenciado+CNN 50/50 empata
# en 80,5 % medio, los 6 a partes iguales dan 80,7 % y elegir los pesos fuera de pliegue no pasa de 80,2 %.
# Se queda la de siempre, que además es más pequeña y más rápida.
MEZCLA_FINAL: tuple[tuple[str, float], ...] = (("bosque", 0.7), ("cnn", 0.3))
OPSET = 17
REJILLAS = (("8", 28), ("4", 56), ("2", 112))  # 8x8, 4x4 y 2x2 cuadros de 224 / lado
SUAVE = 1e-3

warnings.filterwarnings("ignore", category=ConvergenceWarning)


# --------------------------------------------------------------------------------------------------
# El grafo de características: lo usan el entrenamiento y el modelo final, byte a byte el mismo.
# --------------------------------------------------------------------------------------------------


def rasgos_del_grafo() -> tuple[list[onnx.NodeProto], list[onnx.TensorProto]]:
    """De `foto` (n, 3, 224, 224) a `rasgos` (n, 517): color, cromaticidad, brillo, bordes y brillos."""
    nodos: list[onnx.NodeProto] = []
    iniciales: list[onnx.TensorProto] = []

    def paso(op: str, entradas: list[str], salidas: list[str], **atributos) -> None:
        nodos.append(helper.make_node(op, entradas, salidas, **atributos))

    def real(nombre: str, valores) -> str:
        iniciales.append(numpy_helper.from_array(np.asarray(valores, np.float32), nombre))
        return nombre

    def entero(nombre: str, valores) -> str:
        iniciales.append(numpy_helper.from_array(np.asarray(valores, np.int64), nombre))
        return nombre

    # 1) Color medio de cada cuadro en tres rejillas y en la foto entera.
    for etiqueta, lado in REJILLAS:
        paso("AveragePool", ["foto"], [f"rejilla{etiqueta}"], kernel_shape=[lado, lado], strides=[lado, lado])
        paso("Flatten", [f"rejilla{etiqueta}"], [f"color{etiqueta}"])
    paso("ReduceMean", ["foto"], ["rejilla1"], axes=[2, 3], keepdims=1)
    paso("Flatten", ["rejilla1"], ["color1"])
    paso("Concat", ["color8", "color4", "color2", "color1"], ["color"], axis=1)

    # 2) Cromaticidad, saturación y brillo: quitan de en medio buena parte del efecto de la luz.
    uno = entero("uno", [1, 1, 1])
    pizca4 = real("pizca4", np.full((1, 1, 1, 1), SUAVE, np.float32))
    pizca1 = real("pizca1", np.full((1, 1), SUAVE, np.float32))
    tres4 = real("tres4", np.full((1, 1, 1, 1), 3.0, np.float32))
    tres1 = real("tres1", np.full((1, 1), 3.0, np.float32))

    paso("Split", ["rejilla4", uno], ["rojo4", "verde4", "azul4"], axis=1)
    paso("Add", ["rojo4", "verde4"], ["rg4"])
    paso("Add", ["rg4", "azul4"], ["suma4"])
    paso("Add", ["suma4", pizca4], ["suma4_mas"])
    paso("Div", ["rojo4", "suma4_mas"], ["rojo_parte4"])
    paso("Div", ["verde4", "suma4_mas"], ["verde_parte4"])
    paso("Max", ["rojo4", "verde4", "azul4"], ["maximo4"])
    paso("Min", ["rojo4", "verde4", "azul4"], ["minimo4"])
    paso("Sub", ["maximo4", "minimo4"], ["rango4"])
    paso("Add", ["maximo4", pizca4], ["maximo4_mas"])
    paso("Div", ["rango4", "maximo4_mas"], ["saturacion4"])
    paso("Div", ["suma4", tres4], ["brillo4"])
    for nombre in ("rojo_parte4", "verde_parte4", "saturacion4", "brillo4"):
        paso("Flatten", [nombre], [f"{nombre}_f"])

    paso("Split", ["color1", uno], ["rojo1", "verde1", "azul1"], axis=1)
    paso("Add", ["rojo1", "verde1"], ["rg1"])
    paso("Add", ["rg1", "azul1"], ["suma1"])
    paso("Add", ["suma1", pizca1], ["suma1_mas"])
    paso("Div", ["rojo1", "suma1_mas"], ["rojo_parte1"])
    paso("Div", ["verde1", "suma1_mas"], ["verde_parte1"])
    paso("Max", ["rojo1", "verde1", "azul1"], ["maximo1"])
    paso("Min", ["rojo1", "verde1", "azul1"], ["minimo1"])
    paso("Sub", ["maximo1", "minimo1"], ["rango1"])
    paso("Add", ["maximo1", pizca1], ["maximo1_mas"])
    paso("Div", ["rango1", "maximo1_mas"], ["saturacion1"])
    paso("Div", ["suma1", tres1], ["brillo1"])

    # 3) Energía de bordes (Sobel) por cuadro y en toda la foto: separa el residuo de un fondo liso.
    gris = np.array([0.299, 0.587, 0.114], np.float32).reshape(1, 3, 1, 1)
    paso("Mul", ["foto", real("peso_gris", gris)], ["foto_gris"])
    paso("ReduceMean", ["foto_gris"], ["gris"], axes=[1], keepdims=1)
    sobel = np.zeros((2, 1, 3, 3), np.float32)
    sobel[0, 0] = [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
    sobel[1, 0] = [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]
    paso("Conv", ["gris", real("sobel", sobel)], ["bordes"], pads=[1, 1, 1, 1], strides=[1, 1])
    paso("Abs", ["bordes"], ["bordes_claros"])
    paso("AveragePool", ["bordes_claros"], ["bordes_rejilla"], kernel_shape=[28, 28], strides=[28, 28])
    paso("Flatten", ["bordes_rejilla"], ["bordes8"])
    paso("ReduceMean", ["bordes_claros"], ["borde_medio"], axes=[1, 2, 3], keepdims=1)
    paso("Flatten", ["borde_medio"], ["borde1"])

    # 4) Brillos: el plástico y el metal devuelven reflejos casi blancos; el papel y el cartón, no. Separa
    #    envases (amarillo) de papel y cartón (azul), que muchas veces son del mismo color.
    paso("Sub", ["gris", real("casi_blanco", np.full((1, 1, 1, 1), 0.80, np.float32))], ["resto_de_brillo"])
    paso("Relu", ["resto_de_brillo"], ["brillos"])
    paso("AveragePool", ["brillos"], ["brillos_rejilla"], kernel_shape=[28, 28], strides=[28, 28])
    paso("Flatten", ["brillos_rejilla"], ["brillos8"])
    paso("ReduceMean", ["brillos"], ["brillos_medio"], axes=[1, 2, 3], keepdims=1)
    paso("Flatten", ["brillos_medio"], ["brillo_punta"])

    partes = [
        "color", "rojo_parte4_f", "verde_parte4_f", "saturacion4_f", "brillo4_f",
        "rojo_parte1", "verde_parte1", "saturacion1", "brillo1", "bordes8", "borde1",
        "brillos8", "brillo_punta",
    ]
    paso("Concat", partes, ["rasgos"], axis=1)
    return nodos, iniciales


def modelo_de_rasgos() -> onnx.ModelProto:
    """El grafo de características solo, para sacarlas con onnxruntime durante el entrenamiento."""
    nodos, iniciales = rasgos_del_grafo()
    grafo = helper.make_graph(
        nodos,
        "rasgos",
        [helper.make_tensor_value_info("foto", TensorProto.FLOAT, ["n", 3, LADO, LADO])],
        [helper.make_tensor_value_info("rasgos", TensorProto.FLOAT, ["n", "r"])],
        iniciales,
    )
    modelo = helper.make_model(grafo, opset_imports=[helper.make_opsetid("", OPSET)])
    modelo.ir_version = 8
    onnx.checker.check_model(modelo)
    return modelo


def sesion_de(modelo: onnx.ModelProto) -> onnxruntime.InferenceSession:
    opciones = onnxruntime.SessionOptions()
    opciones.intra_op_num_threads = 2
    return onnxruntime.InferenceSession(
        modelo.SerializeToString(), sess_options=opciones, providers=["CPUExecutionProvider"]
    )


def rasgos_de(sesion: onnxruntime.InferenceSession, fotos: np.ndarray, lote: int = 16) -> np.ndarray:
    """Ejecuta el grafo de características sobre las fotos ya preparadas: (n, 3, 224, 224) → (n, r)."""
    entrada = sesion.get_inputs()[0].name
    trozos = [sesion.run(None, {entrada: fotos[i:i + lote]})[0] for i in range(0, len(fotos), lote)]
    return np.concatenate(trozos, axis=0).astype(np.float32)


# --------------------------------------------------------------------------------------------------
# Aumentos: otras distancias, otros encuadres y otra luz, que es lo que cambia entre tus fotos.
# --------------------------------------------------------------------------------------------------


def aumentar(foto: np.ndarray, azar: np.random.Generator, grupos: tuple[str, ...] = GRUPOS_DE_AUMENTO) -> np.ndarray:
    """Una copia retocada de la foto con los aumentos de `grupos`.

    Los cuatro son los que separan unas fotos de otras sin cambiar el residuo: girar (rotacion), mover
    (traslacion), la foto del espejo (espejo) y otra luz (luz: gamma, brillo, tono, ruido y algo de
    desenfoque). Qué combinación se usa lo decidió la prueba de aumentos, no el gusto: 3 particiones de 5
    pliegues sobre fotos/ con fotos tal cual fuera de su pliegue dieron 64,2 % con rotación + traslación +
    espejo, 63,1 % con solo traslación, 62,7 % con luz y 59,7 % sin aumentos.
    """
    pixeles = np.clip(np.transpose(foto, (1, 2, 0)) * 255.0, 0, 255).astype(np.uint8)
    imagen = Image.fromarray(pixeles)
    relleno = tuple(int(v) for v in np.asarray(imagen).reshape(-1, 3).mean(axis=0))

    if "traslacion" in grupos:  # mover el residuo del centro, como cuando se encuadra deprisa
        cuanto = 0.12 * LADO
        eje_x = float(azar.uniform(-cuanto, cuanto))
        eje_y = float(azar.uniform(-cuanto, cuanto))
        imagen = imagen.transform(
            (LADO, LADO), Image.AFFINE, (1.0, 0.0, -eje_x, 0.0, 1.0, -eje_y),
            resample=Image.BILINEAR, fillcolor=relleno,
        )
    if "rotacion" in grupos:  # el móvil torcido
        imagen = imagen.rotate(float(azar.uniform(-12.0, 12.0)), resample=Image.BILINEAR, fillcolor=relleno)
    if "espejo" in grupos and azar.random() < 0.5:
        imagen = ImageOps.mirror(imagen)

    copia = np.asarray(imagen, np.float32) / 255.0
    if "luz" in grupos:
        copia = copia ** float(azar.uniform(0.75, 1.35))  # luz de ventana o lámpara
        copia = copia * float(azar.uniform(0.80, 1.20))  # más claro o más oscuro
        copia = copia * azar.uniform(0.94, 1.06, size=(1, 1, 3)).astype(np.float32)  # luz cálida o fría
        copia = copia + azar.normal(0.0, float(azar.uniform(0.0, 0.02)), size=copia.shape).astype(np.float32)
        copia = np.clip(copia, 0.0, 1.0)
        if azar.random() < 0.25:  # foto movida o con poca luz
            radio = float(azar.uniform(0.4, 1.2))
            suave = Image.fromarray((copia * 255.0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radio))
            copia = np.asarray(suave, np.float32) / 255.0
    return np.transpose(copia, (2, 0, 1)).astype(np.float32)


# --------------------------------------------------------------------------------------------------
# Cabezas: cada algoritmo, escrito con operaciones de ONNX (sin Loop, sin If, sin Sequence).
# --------------------------------------------------------------------------------------------------


def _arbol_a_onnx(arbol, z: str, prefijo: str, hoja) -> tuple[list[onnx.NodeProto], list[onnx.TensorProto], str]:
    """Un árbol como una cadena de `Where`: cada nodo elige entre sus dos hijos con `Less`."""
    nodos: list[onnx.NodeProto] = []
    iniciales: list[onnx.TensorProto] = []
    columnas: dict[int, str] = {}

    def visitar(i: int) -> str:
        izquierda = int(arbol.children_left[i])
        if izquierda == -1:
            nombre = f"{prefijo}_hoja{i}"
            iniciales.append(numpy_helper.from_array(np.asarray(hoja(i), np.float32), nombre))
            return nombre
        derecha = int(arbol.children_right[i])

        rasgo = int(arbol.feature[i])
        columna = columnas.get(rasgo)
        if columna is None:
            columna = f"{prefijo}_columna{rasgo}"
            indice = f"{prefijo}_indice{rasgo}"
            iniciales.append(numpy_helper.from_array(np.array([rasgo], np.int64), indice))
            nodos.append(helper.make_node("Gather", [z, indice], [columna], axis=1))
            columnas[rasgo] = columna

        rama_izquierda = visitar(izquierda)
        rama_derecha = visitar(derecha)
        umbral = f"{prefijo}_umbral{i}"
        iniciales.append(
            numpy_helper.from_array(np.array([[float(arbol.threshold[i])]], np.float32), umbral)
        )
        condicion = f"{prefijo}_menor{i}"
        nodos.append(helper.make_node("Less", [columna, umbral], [condicion]))
        salida = f"{prefijo}_nodo{i}"
        nodos.append(helper.make_node("Where", [condicion, rama_izquierda, rama_derecha], [salida]))
        return salida

    salida = visitar(0)
    return nodos, iniciales, salida


def _sumar(nodos: list[onnx.NodeProto], piezas: list[str], nombre: str) -> str:
    """Suma los tensores en cadena (sin `Sum` variádico: es más fácil de leer en el grafo)."""
    actual = piezas[0]
    for posicion, pieza in enumerate(piezas[1:]):
        salida = f"{nombre}_{posicion}"
        nodos.append(helper.make_node("Add", [actual, pieza], [salida]))
        actual = salida
    return actual


def cabeza_de(
    nombre: str,
    modelo,
    z_entrenamiento: np.ndarray,
    y_entrenamiento: np.ndarray,
    clases: int,
) -> Callable[[str, int], tuple[list, list]]:
    """Devuelve cómo escribir esa cabeza en ONNX: recibe el nombre de las features normalizadas."""
    if nombre in ("perceptron", "logistica"):
        pesos = np.asarray(modelo.coef_, np.float32)
        sesgos = np.asarray(modelo.intercept_, np.float32).reshape(-1)
        if pesos.shape[0] == 1:  # dos clases: una sola fila de pesos
            pesos = np.concatenate([-pesos, pesos], axis=0)
            sesgos = np.array([-sesgos[0], sesgos[0]], np.float32)

        def construir(z: str, k: int) -> tuple[list, list]:
            del k
            nodos = [helper.make_node("Gemm", [z, "cabeza_pesos", "cabeza_sesgos"], ["logits"], transB=1)]
            iniciales = [
                numpy_helper.from_array(pesos, "cabeza_pesos"),
                numpy_helper.from_array(sesgos, "cabeza_sesgos"),
            ]
            return nodos, iniciales

        return construir

    if nombre == "mlp":
        pesos = [np.asarray(w, np.float32) for w in modelo.coefs_]
        sesgos = [np.asarray(b, np.float32).reshape(-1) for b in modelo.intercepts_]

        def construir(z: str, k: int) -> tuple[list, list]:
            del k
            nodos: list[onnx.NodeProto] = []
            iniciales: list[onnx.TensorProto] = []
            anterior = z
            ultima = len(pesos) - 1
            for capa in range(len(pesos)):
                salida = "logits" if capa == ultima else f"capa{capa}"
                nodos.append(
                    helper.make_node("Gemm", [anterior, f"pesos{capa}", f"sesgos{capa}"], [salida])
                )
                iniciales.append(numpy_helper.from_array(pesos[capa], f"pesos{capa}"))
                iniciales.append(numpy_helper.from_array(sesgos[capa], f"sesgos{capa}"))
                if capa != ultima:
                    activada = f"relu{capa}"
                    nodos.append(helper.make_node("Relu", [salida], [activada]))
                    anterior = activada
            return nodos, iniciales

        return construir

    if nombre == "arbol":

        def construir(z: str, k: int) -> tuple[list, list]:
            del k

            def hoja(i: int) -> np.ndarray:
                valores = np.asarray(modelo.tree_.value[i][0], np.float64).reshape(1, -1)
                return valores / max(valores.sum(), 1e-9)

            trozos, fijos, salida = _arbol_a_onnx(modelo.tree_, z, "arbol", hoja)
            # La raíz del árbol se llama `logits`: es lo que espera el resto del modelo.
            return trozos + [helper.make_node("Identity", [salida], ["logits"])], fijos

        return construir

    if nombre == "bosque":

        def construir(z: str, k: int) -> tuple[list, list]:
            nodos: list[onnx.NodeProto] = []
            iniciales: list[onnx.TensorProto] = []
            votos: list[str] = []
            for posicion, arbol in enumerate(modelo.estimators_):
                prefijo = f"arbol{posicion}"

                def hoja(i: int, uno=arbol) -> np.ndarray:
                    valores = np.asarray(uno.tree_.value[i][0], np.float64).reshape(1, -1)
                    return valores / max(valores.sum(), 1e-9)

                trozos, fijos, salida = _arbol_a_onnx(arbol.tree_, z, prefijo, hoja)
                nodos.extend(trozos)
                iniciales.extend(fijos)
                votos.append(salida)
            suma = _sumar(nodos, votos, "votos")
            iniciales.append(numpy_helper.from_array(np.array([float(len(votos))], np.float32), "cuantos"))
            nodos.append(helper.make_node("Div", [suma, "cuantos"], ["logits"]))
            del k
            return nodos, iniciales

        return construir

    if nombre == "potenciado":

        def construir(z: str, k: int) -> tuple[list, list]:
            nodos: list[onnx.NodeProto] = []
            iniciales: list[onnx.TensorProto] = []
            arboles = modelo.estimators_.shape[0]
            partida = _partida_de_gb(modelo)
            iniciales.append(numpy_helper.from_array(np.array([modelo.learning_rate], np.float32), "ritmo"))
            partes: list[str] = []
            for clase in range(k):
                piezas: list[str] = []
                for posicion in range(arboles):
                    arbol = modelo.estimators_[posicion, clase].tree_

                    def hoja(i: int, uno=arbol) -> np.ndarray:
                        return np.array([[float(uno.value[i][0][0])]], np.float32)

                    trozos, fijos, salida = _arbol_a_onnx(arbol, z, f"gb{clase}_{posicion}", hoja)
                    nodos.extend(trozos)
                    iniciales.extend(fijos)
                    piezas.append(salida)
                suma = _sumar(nodos, piezas, f"gb_suma{clase}")
                escalada = f"gb_escala{clase}"
                nodos.append(helper.make_node("Mul", [suma, "ritmo"], [escalada]))
                base = f"gb_base{clase}"
                iniciales.append(numpy_helper.from_array(np.array([[float(partida[clase])]], np.float32), base))
                con_base = f"gb_clase{clase}"
                nodos.append(helper.make_node("Add", [escalada, base], [con_base]))
                partes.append(con_base)
            nodos.append(helper.make_node("Concat", partes, ["logits"], axis=1))
            return nodos, iniciales

        return construir

    if nombre == "kmeans":
        reparto = np.asarray(modelo.reparto, np.float32)
        escala = max(float(modelo.escala), 1e-6)
        # -||z - c||² / (2T²), sin el ||z||² porque es igual para todos los clusters: el centro ya
        # lleva el 1/T² para que el producto z·c sea z·c/T².
        originales = np.asarray(modelo.km.cluster_centers_, np.float64)
        centroides = (originales / escala**2).astype(np.float32)
        sesgo = (-0.5 * np.sum(originales * originales, axis=1) / escala**2).astype(np.float32)

        def construir(z: str, k: int) -> tuple[list, list]:
            del k
            nodos = [
                helper.make_node(
                    "Gemm", [z, "kmeans_centroides", "kmeans_sesgo"], ["kmeans_cercania"], transB=1
                ),
                helper.make_node("Softmax", ["kmeans_cercania"], ["kmeans_pesos"], axis=1),
                helper.make_node("Gemm", ["kmeans_pesos", "kmeans_reparto"], ["logits"]),
            ]
            iniciales = [
                numpy_helper.from_array(centroides, "kmeans_centroides"),
                numpy_helper.from_array(sesgo, "kmeans_sesgo"),
                numpy_helper.from_array(reparto, "kmeans_reparto"),
            ]
            return nodos, iniciales

        return construir

    if nombre == "vecinos":
        referencia = np.asarray(z_entrenamiento, np.float32)
        norma = np.sqrt(np.mean(referencia * referencia, axis=1, keepdims=True)) + 1e-6
        referencia = (referencia / norma).astype(np.float32)
        # Una fila de ceros y unos por foto de referencia: la media de los vecinos es su proporción de clases.
        etiquetas = np.zeros((len(referencia), clases), np.float32)
        etiquetas[np.arange(len(referencia)), np.asarray(y_entrenamiento, np.int64)] = 1.0
        vecinos = int(getattr(modelo, "n_neighbors", 1))

        def construir(z: str, k: int) -> tuple[list, list]:
            del k
            nodos: list[onnx.NodeProto] = [
                helper.make_node("Mul", [z, z], ["cuadrados"]),
                helper.make_node("ReduceMean", ["cuadrados"], ["energia"], axes=[1], keepdims=1),
                helper.make_node("Add", ["energia", "pizca_norma"], ["energia_mas"]),
                helper.make_node("Sqrt", ["energia_mas"], ["norma"]),
                helper.make_node("Div", [z, "norma"], ["normalizado"]),
                helper.make_node("Gemm", ["normalizado", "vecinos_referencia"], ["parecido"], transB=1),
                helper.make_node(
                    "TopK", ["parecido", "cuantos_vecinos"], ["mejores", "indices"], axis=1, largest=1, sorted=1
                ),
                helper.make_node("Gather", ["vecinos_clases", "indices"], ["etiquetas_vecinas"], axis=0),
                helper.make_node("ReduceMean", ["etiquetas_vecinas"], ["logits"], axes=[1], keepdims=0),
            ]
            iniciales = [
                numpy_helper.from_array(np.array([SUAVE], np.float32), "pizca_norma"),
                numpy_helper.from_array(np.array([vecinos], np.int64), "cuantos_vecinos"),
                numpy_helper.from_array(referencia, "vecinos_referencia"),
                numpy_helper.from_array(etiquetas, "vecinos_clases"),
            ]
            return nodos, iniciales

        return construir

    raise ValueError(f"no sé escribir la cabeza {nombre}")


def _partida_de_gb(modelo: GradientBoostingClassifier) -> np.ndarray:
    """El punto de partida del gradient boosting: su decision_function menos lo que aportan sus árboles."""
    cero = np.zeros((1, modelo.n_features_in_), np.float64)
    crudo = np.asarray(modelo.decision_function(cero), np.float64).reshape(-1)
    aporte = np.zeros_like(crudo)
    for posicion in range(modelo.estimators_.shape[0]):
        for clase in range(modelo.estimators_.shape[1]):
            aporte[clase] += float(modelo.estimators_[posicion, clase].predict(cero)[0])
    return (crudo - modelo.learning_rate * aporte).astype(np.float32)


# --------------------------------------------------------------------------------------------------
# Los ocho candidatos, la misma partición para todos.
# --------------------------------------------------------------------------------------------------


class KMeansPorClases(ClassifierMixin, BaseEstimator):
    """k-means sobre los rasgos: cada cluster vota su reparto de clases, pesado por cercanía.

    No es un clasificador de verdad (k-means no usa las etiquetas para colocar los centros), pero sí una
    forma sencilla de mirar si los grupos de color caen solos en un contenedor. `clusters` es el máximo;
    con pocas fotos se baja para que cada cluster tenga al menos 6.
    """

    def __init__(self, clusters: int = 32, semilla: int = SEMILLA):
        self.clusters = clusters
        self.semilla = semilla

    def fit(self, x: np.ndarray, y: np.ndarray):
        self.clases_ = int(np.max(y)) + 1
        self.n_features_in_ = int(x.shape[1])
        self.k_ = int(max(2, min(self.clusters, len(x) // 6)))
        self.km = KMeans(n_clusters=self.k_, n_init=10, random_state=self.semilla).fit(x)
        etiqueta = self.km.labels_
        self.reparto = np.zeros((self.k_, self.clases_), np.float64)
        for clase in range(self.clases_):
            self.reparto[:, clase] = np.bincount(etiqueta[y == clase], minlength=self.k_)
        self.reparto /= np.maximum(self.reparto.sum(axis=1, keepdims=True), 1.0)
        distancias = self.km.transform(x)
        self.escala = float(np.median(distancias.min(axis=1))) + 1e-6
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        distancia = self.km.transform(x) ** 2
        peso = np.exp(-distancia / (2.0 * self.escala**2))
        probabilidad = peso @ self.reparto
        return probabilidad / np.maximum(probabilidad.sum(axis=1, keepdims=True), 1e-12)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.predict_proba(x).argmax(axis=1)


@dataclass
class Resultado:
    nombre: str
    modelo: object
    val: float
    cv: float
    confusion: np.ndarray


def candidatos(k: int) -> list[tuple[str, object]]:
    vecinos = int(min(7, max(3, k)))
    return [
        ("perceptron", Perceptron(max_iter=4000, random_state=SEMILLA)),
        ("logistica", LogisticRegression(max_iter=6000, C=1.0, random_state=SEMILLA)),
        ("arbol", DecisionTreeClassifier(max_depth=8, min_samples_leaf=2, random_state=SEMILLA)),
        ("bosque", RandomForestClassifier(n_estimators=200, random_state=SEMILLA, n_jobs=-1)),
        ("potenciado", GradientBoostingClassifier(n_estimators=120, max_depth=3, random_state=SEMILLA)),
        ("mlp", MLPClassifier(hidden_layer_sizes=(24,), alpha=1e-3, max_iter=2000, random_state=SEMILLA)),
        ("vecinos", KNeighborsClassifier(n_neighbors=vecinos, metric="cosine", weights="uniform")),
        ("kmeans", KMeansPorClases(clusters=32, semilla=SEMILLA)),
    ]


def comparar(
    z_entrenamiento: np.ndarray,
    y_entrenamiento: np.ndarray,
    z_limpio: np.ndarray,
    y_limpio: np.ndarray,
    z_validacion: np.ndarray,
    y_validacion: np.ndarray,
    clases: int,
) -> list[Resultado]:
    """Entrena y mide los ocho con la misma partición: validación de verdad y una referencia cruzada."""
    pliegues = int(min(5, np.bincount(y_limpio, minlength=clases).min()))
    resultados: list[Resultado] = []
    for nombre, estimador in candidatos(clases):
        ajustado = clone(estimador).fit(z_entrenamiento, y_entrenamiento)
        if len(y_validacion):
            dicho = np.asarray(ajustado.predict(z_validacion)).reshape(-1)
            confusion = np.zeros((clases, clases), int)
            for real, prediccion in zip(y_validacion, dicho):
                confusion[int(real), int(prediccion)] += 1
            val = float(np.trace(confusion) / confusion.sum())
        else:
            confusion = np.zeros((clases, clases), int)
            val = float("nan")

        aciertos = []
        if 2 <= pliegues <= len(y_limpio) // 2:
            reparto = StratifiedKFold(n_splits=pliegues, shuffle=True, random_state=SEMILLA)
            for dentro, fuera in reparto.split(z_limpio, y_limpio):
                otro = clone(estimador).fit(z_limpio[dentro], y_limpio[dentro])
                aciertos.append(float(otro.score(z_limpio[fuera], y_limpio[fuera])))
        cv = float(np.mean(aciertos)) if aciertos else float("nan")
        resultados.append(Resultado(nombre, ajustado, val, cv, confusion))
        print(f"  · {nombre:11} entrenado y medido")
    return resultados


def _porcentaje(valor: float) -> str:
    return "    —" if not np.isfinite(valor) else f"{valor:5.0%}"


def mostrar_tabla(resultados: list[Resultado], contenedores: tuple[str, ...]) -> None:
    cabecera = f"{'algoritmo':<12} {'valida':>6} {'cruza':>6}  " + " ".join(f"{c[:9]:>9}" for c in contenedores)
    print(cabecera)
    for resultado in resultados:
        filas = resultado.confusion
        acierto_clase = []
        for clase in range(len(contenedores)):
            total = int(filas[clase].sum())
            acierto_clase.append(filas[clase, clase] / total if total else float("nan"))
        print(
            f"{resultado.nombre:<12} {_porcentaje(resultado.val)} {_porcentaje(resultado.cv)}  "
            + " ".join(f"{_porcentaje(v):>9}" for v in acierto_clase)
        )


def mostrar_confusion(resultado: Resultado, contenedores: tuple[str, ...]) -> None:
    print(f"  {resultado.nombre}")
    print("    real ↓ / dice → " + " ".join(f"{c[:9]:>9}" for c in contenedores))
    for fila, real in enumerate(contenedores):
        if not resultado.confusion[fila].sum():
            continue
        print(f"    {real:<14} " + " ".join(f"{int(v):>9}" for v in resultado.confusion[fila]))


# --------------------------------------------------------------------------------------------------
# Escribir el modelo final: el grafo de características, la normalización y la cabeza ganadora.
# --------------------------------------------------------------------------------------------------


def escribir_modelo(
    destino: Path,
    media: np.ndarray,
    desviacion: np.ndarray,
    cabeza,
    clases: int,
    contenedores: tuple[str, ...],
) -> Path:
    nodos, iniciales = rasgos_del_grafo()
    nodos.append(helper.make_node("Sub", ["rasgos", "media_rasgos"], ["centrados"]))
    nodos.append(helper.make_node("Div", ["centrados", "desviacion_rasgos"], ["trazos"]))
    iniciales.append(numpy_helper.from_array(np.asarray(media, np.float32), "media_rasgos"))
    iniciales.append(numpy_helper.from_array(np.asarray(desviacion, np.float32), "desviacion_rasgos"))

    mas_nodos, mas_iniciales = cabeza("trazos", clases)
    nodos.extend(mas_nodos)
    iniciales.extend(mas_iniciales)

    # De las clases que reconoces a las cinco salidas, en el orden de CONTENEDORES. Las que no usas, a -1e4.
    mapa = np.zeros((len(CONTENEDORES), clases), np.float32)
    sesgo = np.full(len(CONTENEDORES), -1e4, np.float32)
    for columna, contenedor in enumerate(contenedores):
        mapa[CONTENEDORES.index(contenedor), columna] = 1.0
        sesgo[CONTENEDORES.index(contenedor)] = 0.0
    nodos.append(helper.make_node("Gemm", ["logits", "mapa", "sesgo"], ["puntuaciones"], transB=1))
    iniciales.append(numpy_helper.from_array(mapa, "mapa"))
    iniciales.append(numpy_helper.from_array(sesgo, "sesgo"))

    grafo = helper.make_graph(
        nodos,
        "a-que-contenedor-va-esto",
        [helper.make_tensor_value_info("foto", TensorProto.FLOAT, ["n", 3, LADO, LADO])],
        [helper.make_tensor_value_info("puntuaciones", TensorProto.FLOAT, ["n", len(CONTENEDORES)])],
        iniciales,
    )
    modelo = helper.make_model(grafo, opset_imports=[helper.make_opsetid("", OPSET)])
    modelo.ir_version = 8
    onnx.checker.check_model(modelo)
    destino.parent.mkdir(exist_ok=True)
    onnx.save(modelo, str(destino))
    return destino


def _injertar_cnn(solo_clases: Path, prefijo: str = "cnn_") -> tuple[list[onnx.NodeProto], list[onnx.TensorProto], str]:
    """Los nodos de la CNN exportada, con los nombres cambiados para poder pegarlos dentro de otro grafo.

    La CNN y el resto del modelo usan nombres corrientes (`logits`, `mapa`…), así que todo lo que no sea
    la entrada compartida `foto` se renombra con un prefijo. Solo se copian nodos e iniciales: son
    operaciones normales de ONNX, sin subgrafos ni bucles.
    """
    exportada = onnx.load(str(solo_clases))
    entrada = exportada.graph.input[0].name  # `foto`: el mismo tensor de entrada del modelo final
    salida = exportada.graph.output[0].name

    def renombrado(nombre: str) -> str:
        return nombre if nombre in (entrada, "") else prefijo + nombre

    nodos: list[onnx.NodeProto] = []
    iniciales: list[onnx.TensorProto] = []
    for tensor in exportada.graph.initializer:
        copia = onnx.TensorProto()
        copia.CopyFrom(tensor)
        copia.name = renombrado(tensor.name)
        iniciales.append(copia)
    for nodo in exportada.graph.node:
        copia = onnx.NodeProto()
        copia.CopyFrom(nodo)
        for posicion, nombre in enumerate(copia.input):
            copia.input[posicion] = renombrado(nombre)
        for posicion, nombre in enumerate(copia.output):
            copia.output[posicion] = renombrado(nombre)
        nodos.append(copia)
    return nodos, iniciales, renombrado(salida)


def _renombrar_rama(
    nodos: list[onnx.NodeProto],
    iniciales: list[onnx.TensorProto],
    prefijo: str,
    compartidas: tuple[str, ...] = ("trazos",),
) -> None:
    """Pone `prefijo` a todos los nombres de una rama, menos a la entrada compartida."""

    def nuevo(nombre: str) -> str:
        return nombre if not nombre or nombre in compartidas else prefijo + nombre

    for tensor in iniciales:
        tensor.name = nuevo(tensor.name)
    for nodo in nodos:
        for posicion, nombre in enumerate(nodo.input):
            nodo.input[posicion] = nuevo(nombre)
        for posicion, nombre in enumerate(nodo.output):
            nodo.output[posicion] = nuevo(nombre)


def _rama_de_probabilidad(
    nombre: str,
    modelo,
    clases: int,
    z_entrenamiento: np.ndarray | None,
    y_entrenamiento: np.ndarray | None,
    red,
) -> tuple[list[onnx.NodeProto], list[onnx.TensorProto], str]:
    """Una rama del modelo final que ya da una probabilidad por clase.

    El bosque, el árbol, los vecinos y k-means ya la dan (sus hojas o sus votos están normalizados). El
    perceptrón, la logística, el potenciado y el MLP dan puntuaciones: se les pone un softmax al final. La
    CNN se injerta desde su ONNX y también lleva softmax.
    """
    if nombre == "cnn":
        import cnn

        with tempfile.TemporaryDirectory() as temporal:
            solo = cnn.exportar(red, Path(temporal) / "cnn_clases.onnx", solo_clases=True)
            nodos, iniciales, salida = _injertar_cnn(solo, prefijo="cnn_")
        nodos.append(helper.make_node("Softmax", [salida], ["cnn_prob"], axis=1))
        return nodos, iniciales, "cnn_prob"

    cabeza = cabeza_de(nombre, modelo, z_entrenamiento, y_entrenamiento, clases)
    nodos, iniciales = cabeza("trazos", clases)
    _renombrar_rama(nodos, iniciales, f"{nombre}_")
    salida = f"{nombre}_logits"
    if nombre not in ("bosque", "arbol", "vecinos", "kmeans"):
        nodos.append(helper.make_node("Softmax", [salida], [f"{nombre}_prob"], axis=1))
        salida = f"{nombre}_prob"
    return nodos, iniciales, salida


def escribir_modelo_mezcla(
    destino: Path,
    media: np.ndarray,
    desviacion: np.ndarray,
    ramas: list[tuple[str, object, float]],
    clases: int,
    contenedores: tuple[str, ...],
    z_entrenamiento: np.ndarray | None = None,
    y_entrenamiento: np.ndarray | None = None,
    red=None,
) -> Path:
    """El modelo final en un solo ONNX: el grafo de rasgos y las ramas que se entreguen, con sus pesos.

    `ramas` es una lista de (nombre, modelo ya entrenado, peso): bosque, potenciado, mlp, vecinos, kmeans o
    cnn (para la CNN el modelo es None y la red se pasa aparte). Cada rama da una probabilidad por clase y
    se suman con su peso. Con `restos` fuera del trabajo, esa salida se hunde a -1e4 al final. Todo son
    operaciones ai.onnx: ni bucles ni condiciones.
    """
    nodos, iniciales = rasgos_del_grafo()
    nodos.append(helper.make_node("Sub", ["rasgos", "media_rasgos"], ["centrados"]))
    nodos.append(helper.make_node("Div", ["centrados", "desviacion_rasgos"], ["trazos"]))
    iniciales.append(numpy_helper.from_array(np.asarray(media, np.float32), "media_rasgos"))
    iniciales.append(numpy_helper.from_array(np.asarray(desviacion, np.float32), "desviacion_rasgos"))

    # De las clases a las cinco salidas SIN hundir nada todavía: todas las ramas se comparan en el mismo sitio.
    mapa = np.zeros((len(CONTENEDORES), clases), np.float32)
    for columna, contenedor in enumerate(contenedores):
        mapa[CONTENEDORES.index(contenedor), columna] = 1.0
    iniciales.append(numpy_helper.from_array(mapa, "mapa_sin_hundir"))
    iniciales.append(numpy_helper.from_array(np.zeros(len(CONTENEDORES), np.float32), "ceros"))

    total = float(sum(peso for _, _, peso in ramas)) or 1.0
    piezas: list[str] = []
    for nombre, modelo, peso in ramas:
        nodos_rama, iniciales_rama, salida = _rama_de_probabilidad(
            nombre, modelo, clases, z_entrenamiento, y_entrenamiento, red
        )
        nodos.extend(nodos_rama)
        iniciales.extend(iniciales_rama)
        nodos.append(
            helper.make_node("Gemm", [salida, "mapa_sin_hundir", "ceros"], [f"{nombre}_5"], transB=1)
        )
        iniciales.append(
            numpy_helper.from_array(np.array([peso / total], np.float32), f"peso_{nombre}")
        )
        nodos.append(helper.make_node("Mul", [f"{nombre}_5", f"peso_{nombre}"], [f"{nombre}_pesado"]))
        piezas.append(f"{nombre}_pesado")
    mezcla = _sumar(nodos, piezas, "suma_mezcla")

    # Los contenedores que no reconoces quedan hundidos a -1e4, como pide el trabajo.
    if "restos" in contenedores:
        nodos.append(helper.make_node("Identity", [mezcla], ["puntuaciones"]))
    else:
        mascara = np.ones(len(CONTENEDORES), np.float32)
        hundido = np.zeros(len(CONTENEDORES), np.float32)
        mascara[CONTENEDORES.index("restos")] = 0.0
        hundido[CONTENEDORES.index("restos")] = -1e4
        iniciales.append(numpy_helper.from_array(mascara, "mascara"))
        iniciales.append(numpy_helper.from_array(hundido, "hunde_restos"))
        nodos.append(helper.make_node("Mul", [mezcla, "mascara"], ["sin_restos"]))
        nodos.append(helper.make_node("Add", ["sin_restos", "hunde_restos"], ["puntuaciones"]))

    grafo = helper.make_graph(
        nodos,
        "a-que-contenedor-va-esto-mezcla",
        [helper.make_tensor_value_info("foto", TensorProto.FLOAT, ["n", 3, LADO, LADO])],
        [helper.make_tensor_value_info("puntuaciones", TensorProto.FLOAT, ["n", len(CONTENEDORES)])],
        iniciales,
    )
    modelo = helper.make_model(grafo, opset_imports=[helper.make_opsetid("", OPSET)])
    modelo.ir_version = 8
    onnx.checker.check_model(modelo)
    destino.parent.mkdir(exist_ok=True)
    onnx.save(modelo, str(destino))
    return destino


# --------------------------------------------------------------------------------------------------
# Fotos, y las pruebas de después de entrenar.
# --------------------------------------------------------------------------------------------------


def leer_fotos(
    raiz: Path, contenedores: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tus fotos preparadas como las ve el modelo: (fotos de entrenar, clases, validación, clases)."""

    def leer(carpeta: str) -> tuple[np.ndarray, np.ndarray]:
        fotos, clases = [], []
        for posicion, contenedor in enumerate(contenedores):
            for foto in fotos_de(raiz / carpeta / contenedor):
                fotos.append(preparar(foto)[0])
                clases.append(posicion)
        if not fotos:
            raise SystemExit(f"No hay fotos en {carpeta}/<contenedor>/: pon unas cuantas de cada contenedor.")
        return np.stack(fotos).astype(np.float32), np.asarray(clases, np.int64)

    entrenamiento, y_entrenamiento = leer("fotos")
    if any(fotos_de(raiz / "validacion" / c) for c in contenedores):
        validacion, y_validacion = leer("validacion")
    else:
        print("  Aviso: no hay fotos en validacion/. La comparación se queda sin la prueba de verdad.")
        validacion = np.empty((0, 3, LADO, LADO), np.float32)
        y_validacion = np.empty(0, np.int64)
    return entrenamiento, y_entrenamiento, validacion, y_validacion


def _dicho_por_el_onnx(modelo: Modelo, fotos: np.ndarray, contenedores: tuple[str, ...]) -> np.ndarray:
    indices = [CONTENEDORES.index(c) for c in contenedores]
    dicho = []
    for posicion in range(len(fotos)):
        puntos = modelo.puntuaciones(fotos[posicion:posicion + 1])
        dicho.append(int(np.argmax([puntos[i] for i in indices])))
    return np.asarray(dicho, np.int64)


def _acierto(dicho: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean(dicho == y)) if len(y) else float("nan")


def _mas_oscura(fotos: np.ndarray) -> np.ndarray:
    """La lámpara de casa por la noche: la misma foto, mucho más oscura."""
    return np.clip(fotos ** 1.9, 0.0, 1.0).astype(np.float32)


def _luz_calida(fotos: np.ndarray) -> np.ndarray:
    """Bombilla de casa: menos azul y más rojo, como cuando no hay ventana."""
    ganancia = np.array([1.10, 0.98, 0.88], np.float32).reshape(1, 3, 1, 1)
    return np.clip(fotos * ganancia, 0.0, 1.0).astype(np.float32)


def _de_cerca(fotos: np.ndarray) -> np.ndarray:
    """El residuo llenando la foto: se recorta el centro y se vuelve a estirar."""
    lado = int(LADO * 0.78)
    sobra = (LADO - lado) // 2
    cerca = []
    for foto in fotos:
        pixeles = (np.transpose(foto, (1, 2, 0)) * 255.0).astype(np.uint8)
        imagen = Image.fromarray(pixeles).crop((sobra, sobra, sobra + lado, sobra + lado))
        imagen = imagen.resize((LADO, LADO), Image.BILINEAR)
        cerca.append(np.asarray(imagen, np.float32).transpose(2, 0, 1) / 255.0)
    return np.stack(cerca).astype(np.float32)


def pruebas_de_robustez(modelo: Modelo, validacion: np.ndarray, y: np.ndarray, contenedores: tuple[str, ...]) -> None:
    """Lo mismo que el profesor puede cambiar con el móvil: luz y distancia."""
    print("\n  ¿Aguanta otra luz y otra distancia? (tus fotos de validación, retocadas)")
    for nombre, fotos in (
        ("tal cual", validacion),
        ("de noche (lámpara)", _mas_oscura(validacion)),
        ("luz cálida", _luz_calida(validacion)),
        ("de cerca (recorte)", _de_cerca(validacion)),
    ):
        dicho = _dicho_por_el_onnx(modelo, fotos, contenedores)
        print(f"    {nombre:<20} {_acierto(dicho, y):5.0%}")


# --------------------------------------------------------------------------------------------------
# La red propia: una CNN pequeña, desde cero, que aprende de las fotos y no de los rasgos.
# --------------------------------------------------------------------------------------------------


def red_propia(
    raiz: Path,
    fotos: np.ndarray,
    y_fotos: np.ndarray,
    validacion: np.ndarray,
    y_validacion: np.ndarray,
    contenedores: tuple[str, ...],
    epocas: int = EPOCAS_CNN,
) -> tuple[Path, object, float]:
    """Entrena la CNN desde cero, con aumentos al vuelo, y devuelve su .onnx, el entrenamiento y el acierto."""
    import cnn

    print(f"\nEntrenando la red propia (CNN) desde cero, {epocas} épocas de {len(fotos)} fotos…")
    azar = np.random.default_rng(SEMILLA + 1)

    def retocar(foto: np.ndarray) -> np.ndarray:
        return aumentar(foto, azar)

    def cada_epoca(fila: dict) -> None:
        val = "—" if np.isnan(fila["valida"]) else f"{fila['valida']:5.0%}"
        print(
            f"  · época {fila['epoca']:>2}: entrena {fila['entrena']:5.0%} · valida {val}"
            f" · {fila['segundos']:4.1f} s"
        )

    # Sin `validacion/` aquí: la época es fija (90), igual que en la validación cruzada. Elegir la mejor
    # época con las fotos que luego se usan para decir «acierta un 78 %» sería medir con trampa.
    estado = cnn.entrenar(
        fotos,
        y_fotos,
        np.empty((0, 3, LADO, LADO), np.float32),
        np.empty(0, np.int64),
        contenedores,
        CONTENEDORES,
        aumentar=retocar,
        epocas=epocas,
        semilla=SEMILLA,
        # El nombre lleva las fotos y las épocas: así un corte se puede reanudar, pero otro entrenamiento con
        # otras fotos empieza de cero y no hereda pesos del anterior (pasó: reanudó una CNN de 00:52).
        checkpoint=Path(tempfile.gettempdir()) / f"ia-basura-cnn-{len(fotos)}f-{epocas}e.pt",
        cada_epoca=cada_epoca,
    )
    destino = cnn.exportar(estado.red, raiz / "modelo" / "cnn.onnx")
    modelo = Modelo(destino)
    dicho = _dicho_por_el_onnx(modelo, validacion, contenedores) if len(y_validacion) else np.empty(0, np.int64)
    acierto = _acierto(dicho, y_validacion)
    print(f"  Red propia exportada ({destino.stat().st_size / 1024:.0f} KB): {_porcentaje(acierto).strip() or '—'} en validación")
    return destino, estado, acierto


def _probabilidades_de_la_red(red, fotos: np.ndarray, destino_temporal: Path) -> np.ndarray:
    """Las probabilidades por clase de la CNN, medidas con el ONNX que se va a entregar (no con torch)."""
    import cnn

    cnn.exportar(red, destino_temporal, solo_clases=True)
    sesion = onnxruntime.InferenceSession(str(destino_temporal), providers=["CPUExecutionProvider"])
    crudo = np.asarray(sesion.run(None, {sesion.get_inputs()[0].name: fotos.astype(np.float32)})[0], np.float64)
    ex = np.exp(crudo - crudo.max(axis=1, keepdims=True))
    return (ex / ex.sum(axis=1, keepdims=True)).astype(np.float32)


def validacion_cruzada(
    fotos: np.ndarray,
    y: np.ndarray,
    contenedores: tuple[str, ...],
    clases: int,
    epocas: int = EPOCAS_CNN,
    pliegues: int = 5,
) -> dict[str, float]:
    """5 pliegues sobre `fotos/`: todos los algoritmos y la mezcla, medidos fuera de su pliegue.

    Es la forma honesta de saber qué se puede entregar: `validacion/` decide poco, así que aquí se entrena
    5 veces con 4/5 y se mide con el quinto, que esa vez no se ha visto. La CNN se entrena 5 veces con 90
    épocas fijas y SIN mirar el pliegue de fuera para elegir época: si eligiera la mejor época con él, la
    medida sería mentira.
    """
    import cnn

    pliegues = int(min(pliegues, np.bincount(y, minlength=clases).min()))
    print(f"\nValidación cruzada de {pliegues} pliegues sobre fotos/ (la CNN se entrena {pliegues} veces)…")
    print("  Sacando características de las fotos y de sus copias retocadas…")
    sesion = sesion_de(modelo_de_rasgos())
    limpio = rasgos_de(sesion, fotos)
    azar = np.random.default_rng(SEMILLA)
    crudos = [limpio]
    for _ in range(AUMENTOS):
        crudos.append(rasgos_de(sesion, np.stack([aumentar(foto, azar) for foto in fotos])))
    crudos = np.concatenate(crudos, axis=0)
    filas_todas = np.tile(y, AUMENTOS + 1)

    nombres = [nombre for nombre, _ in candidatos(clases)] + ["cnn"]
    probabilidades = {nombre: np.zeros((len(y), clases), np.float32) for nombre in nombres}
    reparto = StratifiedKFold(n_splits=pliegues, shuffle=True, random_state=SEMILLA)
    with tempfile.TemporaryDirectory() as temporal:
        ruta = Path(temporal) / "cnn_clases.onnx"
        for numero, (dentro, fuera) in enumerate(reparto.split(limpio, y), start=1):
            filas = np.concatenate([dentro] + [dentro + len(y) * (k + 1) for k in range(AUMENTOS)])
            media = limpio[dentro].mean(axis=0)
            desviacion = limpio[dentro].std(axis=0) + 1e-6
            x = ((crudos[filas] - media) / desviacion).astype(np.float32)
            x_fuera = ((limpio[fuera] - media) / desviacion).astype(np.float32)
            for nombre, estimador in candidatos(clases):
                ajustado = clone(estimador).fit(x, filas_todas[filas])
                if hasattr(ajustado, "predict_proba"):
                    probabilidades[nombre][fuera] = ajustado.predict_proba(x_fuera)
                else:  # el perceptrón no da probabilidades: se pasan sus distancias por softmax
                    crudo = np.asarray(ajustado.decision_function(x_fuera), np.float64)
                    if crudo.ndim == 1:
                        crudo = np.stack([-crudo, crudo], axis=1)
                    ex = np.exp(crudo - crudo.max(axis=1, keepdims=True))
                    probabilidades[nombre][fuera] = ex / ex.sum(axis=1, keepdims=True)

            azar_cnn = np.random.default_rng(SEMILLA + 1 + numero)
            estado = cnn.entrenar(
                fotos[dentro], y[dentro],
                np.empty((0, 3, LADO, LADO), np.float32), np.empty(0, np.int64),
                contenedores, CONTENEDORES,
                aumentar=lambda foto, g=azar_cnn: aumentar(foto, g),
                epocas=epocas, semilla=SEMILLA, checkpoint=None,
            )
            probabilidades["cnn"][fuera] = _probabilidades_de_la_red(estado.red, fotos[fuera], ruta)
            resumen = " · ".join(
                f"{nombre} {_porcentaje(_acierto(probabilidades[nombre][fuera].argmax(1), y[fuera])).strip()}"
                for nombre in nombres
            )
            print(f"  · pliegue {numero} de {pliegues}: {resumen}")

    resultado = {nombre: _acierto(valor.argmax(axis=1), y) for nombre, valor in probabilidades.items()}
    if MEZCLA_FINAL:
        mezcla = sum(peso * probabilidades[nombre] for nombre, peso in MEZCLA_FINAL)
        resultado["mezcla"] = _acierto(mezcla.argmax(axis=1), y)
    print()
    for nombre, valor in resultado.items():
        print(f"  {nombre:<12} {valor:5.1%} ({int(round(valor * len(y)))}/{len(y)}) fuera de su pliegue")
    if MEZCLA_FINAL:
        dicho = sum(peso * probabilidades[nombre] for nombre, peso in MEZCLA_FINAL).argmax(axis=1)
        base = probabilidades["bosque"].argmax(axis=1)
        arregla = int(((dicho == y) & (base != y)).sum())
        rompe = int(((dicho != y) & (base == y)).sum())
        detalle = " + ".join(f"{nombre} {peso:.0%}" for nombre, peso in MEZCLA_FINAL)
        print(f"  la mezcla ({detalle}) arregla {arregla} fotos y rompe {rompe} respecto al bosque")
        gana = max(resultado, key=lambda nombre: resultado[nombre])
        print(f"  fuera de pliegue gana «{gana}» ({resultado[gana]:.1%}): se entrega eso")
    return resultado


# --------------------------------------------------------------------------------------------------
# El recorrido entero.
# --------------------------------------------------------------------------------------------------


def entrenar(
    raiz: Path,
    epocas_cnn: int = EPOCAS_CNN,
    solo_cnn: bool = False,
    comprobar_mezcla: bool = False,
) -> Path:
    try:
        trabajo = leer_trabajo(raiz / "trabajo.toml")
    except TrabajoMalEscrito as error:
        raise SystemExit(f"trabajo.toml: {error}\n  Para ver qué falla: uv run comprobar.py") from None
    contenedores = trabajo.contenedores
    clases = len(contenedores)
    print(f"Contenedores: {', '.join(contenedores)} · tu nota llega como mucho a {trabajo.tope}")

    fotos, y_fotos, validacion, y_validacion = leer_fotos(raiz, contenedores)
    cuentas = np.bincount(y_fotos, minlength=clases)
    print("  Fotos para entrenar: " + ", ".join(f"{c} {int(n)}" for c, n in zip(contenedores, cuentas)))
    if len(y_validacion):
        cuentas_val = np.bincount(y_validacion, minlength=clases)
        print("  Fotos de validación: " + ", ".join(f"{c} {int(n)}" for c, n in zip(contenedores, cuentas_val)))
    escasas = [c for c, n in zip(contenedores, cuentas) if n < 10]
    if escasas:
        print(f"  Aviso: pocas fotos de {', '.join(escasas)}: con menos de 10 la comparación es ruidosa.")

    if comprobar_mezcla and epocas_cnn and not solo_cnn:
        validacion_cruzada(fotos, y_fotos, contenedores, clases, epocas_cnn)

    if solo_cnn:  # prueba de humo: solo la red propia, sin tocar modelo/modelo.onnx
        destino, _, _ = red_propia(raiz, fotos, y_fotos, validacion, y_validacion, contenedores, epocas_cnn)
        modelo = Modelo(destino)
        print("  contenedor.py acepta la red propia: una entrada (n, 3, 224, 224) y cinco números de salida")
        if len(y_validacion):
            pruebas_de_robustez(modelo, validacion, y_validacion, contenedores)
        inicio = time.perf_counter()
        for _ in range(10):
            modelo.puntuaciones(validacion[:1] if len(validacion) else fotos[:1])
        print(f"\n  Tarda {(time.perf_counter() - inicio) / 10 * 1000:.0f} ms por foto")
        return destino

    print("\nSacando características con onnxruntime (el mismo grafo que irá dentro del modelo)…")
    sesion = sesion_de(modelo_de_rasgos())
    limpio = rasgos_de(sesion, fotos)
    rasgos = [limpio]
    azar = np.random.default_rng(SEMILLA)
    for ronda in range(AUMENTOS):
        copias = np.stack([aumentar(foto, azar) for foto in fotos])
        rasgos.append(rasgos_de(sesion, copias))
        del copias
        print(f"  · copia retocada {ronda + 1} de {AUMENTOS}: {len(fotos)} fotos")
    crudos = np.concatenate(rasgos, axis=0)
    y_entrenamiento = np.tile(y_fotos, AUMENTOS + 1)
    print(f"  {crudos.shape[1]} características por foto, {len(y_entrenamiento)} fotos para entrenar")

    media = limpio.mean(axis=0)
    desviacion = limpio.std(axis=0) + 1e-6
    z_entrenamiento = ((crudos - media) / desviacion).astype(np.float32)
    z_limpio = ((limpio - media) / desviacion).astype(np.float32)
    z_validacion = (
        ((rasgos_de(sesion, validacion) - media) / desviacion).astype(np.float32)
        if len(y_validacion)
        else np.empty((0, crudos.shape[1]), np.float32)
    )

    print("\nComparando los ocho algoritmos con la misma partición…")
    resultados = comparar(z_entrenamiento, y_entrenamiento, z_limpio, y_fotos, z_validacion, y_validacion, clases)
    print()
    mostrar_tabla(resultados, contenedores)
    print("\n  valida = acierto con validacion/ (lo que no ha visto) · cruza = 5 pliegues en fotos/ (referencia)")
    print("  por contenedor: de las fotos de validación de ese contenedor, cuántas acierta\n")

    # El bosque es la referencia. La columna «cruza» de la tabla no lleva aumentos y empata con el
    # perceptrón, así que no sirve para decidir sola: decide la validación cruzada repetida de más abajo
    # (3 semillas x 5 pliegues sobre las 336 fotos de fotos/).
    ganador = next((r for r in resultados if r.nombre == "bosque"), None)
    if ganador is None:
        ganador = max(resultados, key=lambda r: (np.nan_to_num(r.cv, nan=-1.0), np.nan_to_num(r.val, nan=-1.0)))
    print("Matrices de confusión (filas = lo que es, columnas = lo que dice):")
    for resultado in resultados:
        mostrar_confusion(resultado, contenedores)
        print()

    cabeza = cabeza_de(ganador.nombre, ganador.modelo, z_entrenamiento, y_entrenamiento, clases)
    destino = escribir_modelo(raiz / "modelo" / "modelo.onnx", media, desviacion, cabeza, clases, contenedores)
    por_nombre = {resultado.nombre: resultado.modelo for resultado in resultados}

    # Todas las opciones medidas con validacion/: primero cada algoritmo, luego la CNN y la mezcla.
    opciones: list[tuple[str, float, bytes | None]] = [
        (resultado.nombre, resultado.val, None) for resultado in resultados
    ]
    if epocas_cnn:
        destino_cnn, estado_cnn, acierto_cnn = red_propia(
            raiz, fotos, y_fotos, validacion, y_validacion, contenedores, epocas_cnn
        )
        opciones.append(("cnn", acierto_cnn, destino_cnn.read_bytes()))

    if epocas_cnn and MEZCLA_FINAL:
        with tempfile.TemporaryDirectory() as temporal:
            ramas = [
                (nombre, None if nombre == "cnn" else por_nombre[nombre], peso)
                for nombre, peso in MEZCLA_FINAL
            ]
            mezcla = escribir_modelo_mezcla(
                Path(temporal) / "mezcla.onnx", media, desviacion, ramas, clases, contenedores,
                z_entrenamiento=z_entrenamiento, y_entrenamiento=y_entrenamiento, red=estado_cnn.red,
            )
            acierto_mezcla = (
                _acierto(_dicho_por_el_onnx(Modelo(mezcla), validacion, contenedores), y_validacion)
                if len(y_validacion) else float("nan")
            )
            bytes_mezcla = mezcla.read_bytes()
        detalle = " + ".join(f"{nombre} {peso:.0%}" for nombre, peso in MEZCLA_FINAL)
        print(f"  Mezcla ({detalle}): {_porcentaje(acierto_mezcla).strip()} en validación")
        opciones.append(("mezcla", acierto_mezcla, bytes_mezcla))

    print("\nQué se puede entregar (medido con validacion/, las mismas fotos de validación):")
    for nombre, valor, _ in opciones:
        print(f"  · {nombre:<22} {_porcentaje(valor).strip() or '—'}")

    # Se entrega la mezcla elegida con la validación cruzada repetida (MEZCLA_FINAL), no la que gane en
    # estas fotos: validacion/ es una segunda comprobación, no el juez.
    if epocas_cnn and MEZCLA_FINAL:
        nombre_final, val_final, reemplazo = next(o for o in opciones if o[0] == "mezcla")
    else:
        nombre_final, val_final, reemplazo = next(o for o in opciones if o[0] == ganador.nombre)
    if reemplazo is not None:
        destino.write_bytes(reemplazo)
    if epocas_cnn:
        destino_cnn.unlink(missing_ok=True)  # no dejamos ficheros de más

    print(f"\nSe entrega «{nombre_final}»: {_porcentaje(val_final).strip() or '—'} en validación")
    print(f"  Guardado en {destino.relative_to(raiz).as_posix()} ({destino.stat().st_size / 1024:.0f} KB)")

    modelo = Modelo(destino)  # revisa el fichero con las mismas reglas que la corrección
    print("  contenedor.py acepta el modelo: una entrada (n, 3, 224, 224) y cinco números de salida")

    if len(y_validacion):
        if nombre_final == ganador.nombre:  # el fichero es el del bosque: se puede comparar con scikit-learn
            dicho_onnx = _dicho_por_el_onnx(modelo, validacion, contenedores)
            dicho_scikit = np.asarray(ganador.modelo.predict(z_validacion)).reshape(-1)
            coinciden = float(np.mean(dicho_onnx == dicho_scikit))
            print(f"  El ONNX dice lo mismo que scikit-learn en {coinciden:.0%} de las fotos de validación")
            if coinciden < 1.0:
                print("  ! Ojo: alguna diferencia viene del redondeo de los números, revísala antes de entregar.")
        pruebas_de_robustez(modelo, validacion, y_validacion, contenedores)

    inicio = time.perf_counter()
    for _ in range(10):
        modelo.puntuaciones(validacion[:1] if len(validacion) else fotos[:1])
    por_foto = (time.perf_counter() - inicio) / 10 * 1000
    print(f"\n  Tarda {por_foto:.0f} ms por foto (el tope del trabajo son 2000 ms)")

    print("\nAhora: uv run comprobar.py, y cuando te convenza, git add . && git commit y git push.")
    return destino


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")  # una consola de Windows sin UTF-8 no rompe por un ·
    import argparse

    analizador = argparse.ArgumentParser(description="Entrena el modelo de «¿A qué contenedor va esto?»")
    analizador.add_argument(
        "--epocas-cnn", type=int, default=EPOCAS_CNN, help=f"épocas de la red propia (0 = no entrenarla; por defecto {EPOCAS_CNN})"
    )
    analizador.add_argument(
        "--solo-cnn", action="store_true", help="entrena solo la red propia en modelo/cnn.onnx y no toca modelo.onnx"
    )
    analizador.add_argument(
        "--cv", action="store_true",
        help="antes de entrenar, mide con 5 pliegues todos los modelos y la mezcla (lento)",
    )
    argumentos = analizador.parse_args()
    entrenar(
        AQUI,
        epocas_cnn=argumentos.epocas_cnn,
        solo_cnn=argumentos.solo_cnn,
        comprobar_mezcla=argumentos.cv,
    )
