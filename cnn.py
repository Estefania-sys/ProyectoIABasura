"""Una red neuronal pequeña, hecha desde cero, para «¿A qué contenedor va esto?».

No parte de ningún peso entrenado por otros: las capas se inicializan al azar y solo aprende de tus fotos.
Entra la foto tal como la deja `contenedor.preparar()` —(n, 3, 224, 224) en float32, de 0 a 1— y salen
cinco números, en el orden de `contenedor.CONTENEDORES`, con los contenedores que no usas hundidos en -1e4.
Todo son operaciones normales de ONNX (convoluciones, BatchNormalization, MaxPool, GlobalAveragePool y
una capa lineal), así que `contenedor.py` lo acepta y no hay bucles ni condiciones dentro del grafo.

Se entrena por épocas y guarda un checkpoint después de cada una: si se corta, al volver a lanzarlo sigue
donde se quedó en vez de empezar de cero.

Con GPU NVIDIA se entrena en la GPU (`torch.cuda.is_available()`); si no hay, en CPU con varios hilos. La
red es tan pequeña que el límite no es la tarjeta sino los aumentos de las fotos, que se hacen en CPU.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch import nn

LADO = 224
EPOCAS = 30  # épocas del entrenamiento completo (cada una son unos segundos con tus fotos)
LOTE = 16
CANALES = (32, 64, 128, 192)
ABANDONO = 0.3  # dropout antes de la capa final
APRENDIZAJE = 1e-3
DECAIMIENTO = 1e-4


def dispositivo(preferido: str | None = None) -> torch.device:
    """La GPU si la hay: en esta máquina una RTX 5060 Ti tarda la mitad por época que la CPU."""
    if preferido:
        return torch.device(preferido)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Red(nn.Module):
    """Cuatro bloques de convoluciones y una capa final que ya devuelve las cinco puntuaciones."""

    def __init__(self, clases: int, contenedores: tuple[str, ...], todos: tuple[str, ...]):
        super().__init__()
        capas: list[nn.Module] = []
        entrada = 3
        for indice, canales in enumerate(CANALES):
            capas += [
                nn.Conv2d(entrada, canales, 3, padding=1, bias=False),
                nn.BatchNorm2d(canales),
                nn.ReLU(inplace=True),
                nn.Conv2d(canales, canales, 3, padding=1, bias=False),
                nn.BatchNorm2d(canales),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ]
            entrada = canales
            if indice == 2:  # en el tercer bloque, un poco de abandono por si hay pocas fotos
                capas.append(nn.Dropout(0.1))
        self.cuerpo = nn.Sequential(*capas)
        self.piscina = nn.AdaptiveAvgPool2d(1)
        self.abandono = nn.Dropout(ABANDONO)
        self.final = nn.Linear(CANALES[-1], clases)
        # De las clases que reconoces a las cinco salidas, en el orden del trabajo. Las que no usas, a -1e4.
        mapa = np.zeros((len(todos), clases), np.float32)
        sesgo = np.full(len(todos), -1e4, np.float32)
        for columna, contenedor in enumerate(contenedores):
            mapa[todos.index(contenedor), columna] = 1.0
            sesgo[todos.index(contenedor)] = 0.0
        self.register_buffer("mapa", torch.from_numpy(mapa))
        self.register_buffer("sesgo", torch.from_numpy(sesgo))

    def puntuaciones_de_clase(self, foto: torch.Tensor) -> torch.Tensor:
        """Las puntuaciones de las clases que reconoces, sin el mapa final a las cinco salidas."""
        x = self.piscina(self.cuerpo(foto)).flatten(1)
        return self.final(self.abandono(x))

    def forward(self, foto: torch.Tensor) -> torch.Tensor:
        return self.puntuaciones_de_clase(foto) @ self.mapa.t() + self.sesgo


class _SoloClases(nn.Module):
    """La misma red, pero exportada con una salida de `clases` números (para mezclarla con el bosque)."""

    def __init__(self, red: Red):
        super().__init__()
        self.red = red

    def forward(self, foto: torch.Tensor) -> torch.Tensor:
        return self.red.puntuaciones_de_clase(foto)


@dataclass
class Entrenamiento:
    """Lo que se guarda en el checkpoint y lo que se enseña por pantalla."""

    red: Red
    epoca: int = 0
    mejor: float = -1.0
    mejor_estado: dict = field(default_factory=dict)
    historial: list[dict] = field(default_factory=list)
    segundos_por_epoca: float = 0.0


def _azar(semilla: int) -> torch.Generator:
    generador = torch.Generator()
    generador.manual_seed(semilla)
    return generador


def _lote(
    fotos: np.ndarray, y: np.ndarray, indices: np.ndarray, aumentar, donde: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Un lote: las fotos tal cual o retocadas (una copia distinta cada vez que se ve la foto)."""
    elegidas = [aumentar(fotos[i]) if aumentar is not None else fotos[i] for i in indices]
    x = torch.from_numpy(np.stack(elegidas).astype(np.float32)).to(donde, non_blocking=True)
    return x, torch.from_numpy(y[indices].astype(np.int64)).to(donde, non_blocking=True)


def _acierto(red: Red, fotos: np.ndarray, y: np.ndarray, clases: int, donde: torch.device) -> float:
    """Acierto con fotos que la red no ha visto; solo se miran las clases que reconoce el trabajo."""
    if len(y) == 0:
        return float("nan")
    estaba_entrenando = red.training
    red.eval()
    dicho = []
    with torch.no_grad():
        for inicio in range(0, len(fotos), 32):
            trozo = torch.from_numpy(fotos[inicio:inicio + 32].astype(np.float32)).to(donde)
            dicho.append(red(trozo)[:, :clases].argmax(dim=1).cpu().numpy())
    red.train(estaba_entrenando)
    return float(np.mean(np.concatenate(dicho) == y))


def entrenar(
    fotos: np.ndarray,
    y: np.ndarray,
    validacion: np.ndarray,
    y_validacion: np.ndarray,
    contenedores: tuple[str, ...],
    todos: tuple[str, ...],
    aumentar=None,
    epocas: int = EPOCAS,
    semilla: int = 7,
    checkpoint: Path | None = None,
    cada_epoca=None,
    donde: str | None = None,
    lote: int = LOTE,
) -> Entrenamiento:
    """Entrena (o continúa) la red. `aumentar` recibe una foto (3, 224, 224) y devuelve otra copia retocada.

    `donde` fuerza el dispositivo ("cpu", "cuda"); por defecto, la GPU si existe.
    """
    clases = len(contenedores)
    torch.manual_seed(semilla)
    np.random.seed(semilla)
    aparato = dispositivo(donde)
    if aparato.type == "cpu":
        torch.set_num_threads(min(8, torch.get_num_threads() or 8))

    red = Red(clases, contenedores, todos).to(aparato)
    optimizador = torch.optim.AdamW(red.parameters(), lr=APRENDIZAJE, weight_decay=DECAIMIENTO)
    planificador = torch.optim.lr_scheduler.CosineAnnealingLR(optimizador, T_max=max(epocas, 1))
    estado = Entrenamiento(red=red)

    if checkpoint is not None and checkpoint.is_file():
        guardado = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if guardado.get("clases") == clases and guardado.get("canales") == CANALES:
            red.load_state_dict(guardado["red"])
            red.to(aparato)
            optimizador.load_state_dict(guardado["optimizador"])
            planificador.load_state_dict(guardado["planificador"])
            estado.epoca = int(guardado.get("epoca", 0))
            estado.mejor = float(guardado.get("mejor", -1.0))
            estado.mejor_estado = guardado.get("mejor_estado", {})
            estado.historial = list(guardado.get("historial", []))
            estado.segundos_por_epoca = float(guardado.get("segundos_por_epoca", 0.0))
            print(f"  · sigo desde la época {estado.epoca} ({len(estado.historial)} hechas, mejor {estado.mejor:.0%})")

    perdida_de = nn.CrossEntropyLoss()
    generador = _azar(semilla)
    red.train()
    for _ in range(estado.epoca, epocas):
        inicio = time.perf_counter()
        orden = torch.randperm(len(fotos), generator=generador).numpy()
        suma, vistas, aciertos = 0.0, 0, 0
        for comienzo in range(0, len(orden), lote):
            indices = orden[comienzo:comienzo + lote]
            x, objetivo = _lote(fotos, y, indices, aumentar, aparato)
            optimizador.zero_grad(set_to_none=True)
            salida = red(x)[:, :clases]
            perdida = perdida_de(salida, objetivo)
            perdida.backward()
            optimizador.step()
            suma += float(perdida.detach()) * len(indices)
            aciertos += int((salida.argmax(dim=1) == objetivo).sum())
            vistas += len(indices)
            if aparato.type == "cuda":
                del x, objetivo, salida, perdida
        planificador.step()
        estado.epoca += 1
        estado.segundos_por_epoca = time.perf_counter() - inicio

        val = _acierto(red, validacion, y_validacion, clases, aparato) if len(y_validacion) else float("nan")
        fila = {
            "epoca": estado.epoca,
            "perdida": suma / max(vistas, 1),
            "entrena": aciertos / max(vistas, 1),
            "valida": val,
            "segundos": estado.segundos_por_epoca,
        }
        estado.historial.append(fila)
        if not np.isnan(val) and val >= estado.mejor:
            estado.mejor = val
            estado.mejor_estado = {k: v.detach().clone() for k, v in red.state_dict().items()}

        if checkpoint is not None:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "red": red.state_dict(),
                    "optimizador": optimizador.state_dict(),
                    "planificador": planificador.state_dict(),
                    "epoca": estado.epoca,
                    "mejor": estado.mejor,
                    "mejor_estado": estado.mejor_estado,
                    "historial": estado.historial,
                    "segundos_por_epoca": estado.segundos_por_epoca,
                    "clases": clases,
                    "canales": CANALES,
                },
                checkpoint,
            )
        if cada_epoca is not None:
            cada_epoca(fila)

    if estado.mejor_estado:
        red.load_state_dict(estado.mejor_estado)
    red.eval()
    return estado


def exportar(
    red: Red,
    destino: Path,
    solo_clases: bool = False,
    entrada: str = "foto",
    salida: str = "puntuaciones",
) -> Path:
    """El ONNX que se entrega: una entrada de (n, 3, 224, 224) y cinco números por foto.

    Con `solo_clases=True` la salida es de `clases` números, sin el mapa a las cinco salidas: es la pieza
    que se injerta en el modelo mezclado con el bosque (allí el mapa se pone una sola vez, al final).
    """
    red.eval()
    modulo = _SoloClases(red) if solo_clases else red
    cpu = copy.deepcopy(modulo).cpu().eval()  # se exporta desde una copia en CPU, sin tocar la que entrena
    ejemplo = torch.zeros(1, 3, LADO, LADO, dtype=torch.float32)
    destino.parent.mkdir(exist_ok=True)
    torch.onnx.export(
        cpu,
        ejemplo,
        str(destino),
        input_names=[entrada],
        output_names=[salida],
        dynamic_axes={entrada: {0: "n"}, salida: {0: "n"}},
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    return destino
