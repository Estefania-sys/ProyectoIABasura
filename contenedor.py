"""¿A qué contenedor va esto? Lo fijo del trabajo (BDR-067, BDR-098).

Este fichero es el mismo, byte a byte, en tu repositorio y en la corrección del aula: cómo se prepara una
foto, cómo se lee tu `trabajo.toml`, qué modelo se acepta y cómo se decide el contenedor. Si lo cambias, en
tu ordenador funcionará distinto que en la corrección, que usa su propia copia. No hace falta tocarlo.
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

# El orden de las salidas del modelo. Siempre cinco, aunque tu modelo no reconozca los cinco.
CONTENEDORES = ("amarillo", "azul", "verde", "organico", "restos")
OBLIGATORIOS = ("amarillo", "azul", "verde")
LADO = 224  # la foto entra al modelo cuadrada, de 224 x 224 puntos
EXTENSIONES = {".jpg", ".jpeg", ".png", ".webp"}
MAX_MODELO = 50 * 1024 * 1024
MAX_NOTA = 140
MAX_TRABAJO = 64 * 1024
CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
# Lo que un clasificador de fotos no necesita y deja colgar o llenar la memoria de quien lo mide.
PROHIBIDAS = {"Loop", "Scan", "If", "SequenceMap"}

FONDOS = {"blanco": ("blanco",), "liso": ("blanco", "liso"), "cualquiera": ("blanco", "liso", "revuelto")}
LUCES = {"dia": ("dia",), "lampara": ("lampara",), "cualquiera": ("dia", "lampara")}
DISTANCIAS = {"cerca": ("cerca",), "media": ("media",), "cualquiera": ("cerca", "media")}
ORIGENES = ("propias", "publicas", "mezcla")
DOMINIOS = {"", "ai.onnx", "ai.onnx.ml"}

# Lo que el profesor no tiene o no puede repetir con su móvil, y las palabras que no dicen nada concreto.
MATERIAL_RARO = re.compile(
    r"\b(tr[ií]pode|caja de luz|softbox|focos?|flash|r[ée]flex|estudio|croma|aro de luz|anillo de luz|"
    r"macro|esc[áa]ner|microscopio|dron|c[áa]mara profesional)\b",
    re.IGNORECASE,
)
PALABRAS_VAGAS = re.compile(
    r"\b(buen[ao]s?|mal[ao]s?|normal(es)?|adecuad[ao]s?|correct[ao]s?|bien|suficiente|bonit[ao]s?|etc)\b",
    re.IGNORECASE,
)
CON_SU_CAMPO = re.compile(r"\b(fondos?|luz|luces|lejos|cerca|distancia)\b", re.IGNORECASE)
LICENCIA = re.compile(r"licen|\bcc\b|cc0|cc[- ]by|dominio p[úu]blico|\bmit\b|apache", re.IGNORECASE)


class TrabajoMalEscrito(Exception):
    """`trabajo.toml` no se puede leer."""


def limpio(texto: object, largo: int = 60) -> str:
    """Un texto del alumno, sin caracteres de control y corto, para enseñarlo en un mensaje."""
    return CONTROL.sub("", str(texto))[:largo]


def _con_control(valor: object) -> bool:
    """Si algún texto lleva caracteres de control (también escritos como `\\u001b` en el TOML)."""
    pendientes = [valor]
    while pendientes:
        v = pendientes.pop()
        if isinstance(v, str) and CONTROL.search(v):
            return True
        if isinstance(v, dict):
            pendientes.extend(list(v.keys()) + list(v.values()))
        elif isinstance(v, list):
            pendientes.extend(v)
    return False


def texto_de_trabajo(ruta: Path) -> str:
    """El texto de `trabajo.toml`: un fichero de verdad (no un enlace), de como mucho 64 KB y en UTF-8."""
    if ruta.is_symlink() or not ruta.is_file():
        raise TrabajoMalEscrito(f"no está {ruta.name}")
    if ruta.stat().st_size > MAX_TRABAJO:
        raise TrabajoMalEscrito(f"{ruta.name} ocupa demasiado")
    try:
        return ruta.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        raise TrabajoMalEscrito(f"{ruta.name} no está guardado en UTF-8") from None


@dataclass(frozen=True)
class Trabajo:
    contenedores: tuple[str, ...]
    fondo: str
    luz: str
    distancia: str
    nota: str
    origen: str
    fuentes: tuple[str, ...]

    @property
    def tope(self) -> int:
        """8 con los tres obligatorios, y un punto más por cada contenedor de más."""
        return 8 + len(set(self.contenedores) - set(OBLIGATORIOS))

    def juegos(self) -> list[str]:
        """Los juegos de fotos del profesor con los que se puede medir tu modelo (`fondo-luz-distancia`)."""
        return [
            f"{f}-{l}-{d}"
            for f in FONDOS[self.fondo]
            for l in LUCES[self.luz]
            for d in DISTANCIAS[self.distancia]
        ]


def revisar_trabajo(texto: str) -> tuple[Trabajo | None, list[str], list[str]]:
    """Lee `trabajo.toml`. Devuelve el trabajo, los errores (no se entiende) y los avisos (se entiende, pero
    el profesor no podría repetir las fotos o tendría que adivinar)."""
    errores: list[str] = []
    avisos: list[str] = []
    try:
        datos = tomllib.loads(texto.removeprefix("﻿"))  # el Bloc de notas puede guardarlo con BOM
    except (tomllib.TOMLDecodeError, RecursionError, ValueError) as error:
        return None, [f"trabajo.toml no se puede leer: {limpio(error, 200)}"], []
    if _con_control(datos):
        return None, ["trabajo.toml lleva caracteres raros (de control): escríbelo solo con letras"], []

    contenedores = datos.get("contenedores")
    if not isinstance(contenedores, list) or not all(isinstance(c, str) for c in contenedores):
        errores.append('"contenedores" tiene que ser una lista, como ["amarillo", "azul", "verde"]')
        contenedores = []
    for c in contenedores:
        if c not in CONTENEDORES:
            errores.append(f'"{limpio(c)}" no es un contenedor: son {", ".join(CONTENEDORES)}')
    if len(set(contenedores)) != len(contenedores):
        errores.append('en "contenedores" hay uno repetido')
    for c in OBLIGATORIOS:
        if c not in contenedores:
            errores.append(f'falta "{c}" en "contenedores": amarillo, azul y verde van siempre')

    fotos = datos.get("fotos_del_profesor")
    if not isinstance(fotos, dict):
        errores.append("falta la sección [fotos_del_profesor]")
        fotos = {}
    elegidos = {}
    for campo, opciones in (("fondo", FONDOS), ("luz", LUCES), ("distancia", DISTANCIAS)):
        valor = fotos.get(campo)
        if valor not in opciones:
            errores.append(f'"{campo}" tiene que ser uno de estos: {", ".join(opciones)}')
        elegidos[campo] = valor
    nota = fotos.get("nota", "")
    if not isinstance(nota, str):
        errores.append('"nota" tiene que ir entre comillas')
        nota = ""
    nota = nota.strip()
    if "\n" in nota:
        errores.append('"nota" es una sola línea')
    if len(nota) > MAX_NOTA:
        errores.append(f'"nota" tiene {len(nota)} letras y caben {MAX_NOTA}')
    if raro := MATERIAL_RARO.search(nota):
        avisos.append(f'la nota pide "{raro.group(0)}": el profesor solo tiene su móvil y lo que hay en casa')
    if vaga := PALABRAS_VAGAS.search(nota):
        avisos.append(f'en la nota, "{vaga.group(0)}" no dice nada concreto: di cómo, no si está bien')
    if campo := CON_SU_CAMPO.search(nota):
        avisos.append(f'la nota habla de "{campo.group(0)}", que ya tiene su campo: dilo solo allí')

    mias = datos.get("mis_fotos")
    if not isinstance(mias, dict):
        errores.append("falta la sección [mis_fotos]")
        mias = {}
    origen = mias.get("origen")
    if origen not in ORIGENES:
        errores.append(f'"origen" tiene que ser uno de estos: {", ".join(ORIGENES)}')
    fuentes = mias.get("fuentes", [])
    if not isinstance(fuentes, list) or not all(isinstance(f, str) for f in fuentes):
        errores.append('"fuentes" tiene que ser una lista de textos')
        fuentes = []
    if origen in ("publicas", "mezcla") and not fuentes:
        errores.append('si usas fotos que no son tuyas, di en "fuentes" de dónde salen y con qué licencia')
    for f in fuentes:
        if not LICENCIA.search(f):
            avisos.append(f'la fuente "{limpio(f)}" no dice su licencia')

    extra = set(datos) - {"contenedores", "fotos_del_profesor", "mis_fotos"}
    if extra:
        errores.append(f"trabajo.toml no lleva {limpio(', '.join(sorted(extra)), 120)}")
    if errores:
        return None, errores, avisos
    return (
        Trabajo(
            tuple(contenedores), elegidos["fondo"], elegidos["luz"], elegidos["distancia"], nota, origen,
            tuple(fuentes),
        ),
        errores,
        avisos,
    )


def leer_trabajo(ruta: Path) -> Trabajo:
    """El trabajo, o `TrabajoMalEscrito` con el primer problema."""
    trabajo, errores, avisos = revisar_trabajo(texto_de_trabajo(ruta))
    if trabajo is None or avisos:
        raise TrabajoMalEscrito((errores + avisos)[0])
    return trabajo


def preparar(foto: Path | Image.Image) -> np.ndarray:
    """La foto como la ve el modelo: derecha, en color, recortada al cuadrado del centro, de 224 x 224 y con
    valores de 0 a 1. Forma (1, 3, 224, 224)."""
    imagen = foto if isinstance(foto, Image.Image) else Image.open(foto)
    imagen = ImageOps.exif_transpose(imagen).convert("RGB")
    ancho, alto = imagen.size
    lado = min(ancho, alto)
    izquierda, arriba = (ancho - lado) // 2, (alto - lado) // 2
    imagen = imagen.crop((izquierda, arriba, izquierda + lado, arriba + lado))
    imagen = imagen.resize((LADO, LADO), Image.Resampling.BILINEAR)
    datos = np.asarray(imagen, dtype=np.float32) / 255.0
    return datos.transpose(2, 0, 1)[np.newaxis, ...].copy()


def fotos_de(carpeta: Path) -> list[Path]:
    if not carpeta.is_dir():
        return []
    return sorted(p for p in carpeta.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONES)


def revisar_modelo(ruta: Path) -> list[str]:
    """Los motivos por los que no se acepta el modelo; vacío si se acepta. Solo números (ONNX): sin datos en
    otros ficheros, sin operaciones que no sean las de ONNX, una entrada de (n, 3, 224, 224) y cinco salidas."""
    import onnx

    if ruta.is_symlink() or ruta.parent.is_symlink() or not ruta.is_file():
        return [f"no está {ruta.parent.name}/{ruta.name}"]
    if ruta.stat().st_size > MAX_MODELO:
        return [f"el modelo ocupa más de {MAX_MODELO // (1024 * 1024)} MB"]
    try:
        modelo = onnx.load(str(ruta), load_external_data=False)
        onnx.checker.check_model(modelo)
    except Exception as error:  # noqa: BLE001 — cualquier fallo al leerlo es «no es un ONNX válido»
        return [f"modelo.onnx no es un ONNX válido: {limpio(error, 200)}"]
    problemas: list[str] = []
    if len(modelo.functions):
        problemas.append("define funciones propias: tiene que usar solo operaciones de ONNX")
    for o in modelo.opset_import:
        if o.domain not in DOMINIOS:
            problemas.append(f"usa operaciones de fuera de ONNX ({limpio(o.domain)})")
    for nodo in _todos_los_nodos(modelo):
        if nodo.domain not in DOMINIOS:
            problemas.append(f"usa la operación {limpio(nodo.op_type)} de {limpio(nodo.domain)}, que no es de ONNX")
            break
        if nodo.op_type in PROHIBIDAS or nodo.op_type.startswith(("Sequence", "Optional")):
            problemas.append(f"usa {limpio(nodo.op_type)}: un clasificador de fotos no necesita bucles ni condiciones")
            break
    for tensor in _todos_los_tensores(modelo):
        if tensor.data_location == onnx.TensorProto.EXTERNAL or len(tensor.external_data):
            problemas.append("guarda sus números en otro fichero: tienen que ir dentro de modelo.onnx")
            break
    iniciales = {t.name for t in modelo.graph.initializer}
    entradas = [e for e in modelo.graph.input if e.name not in iniciales]
    if len(entradas) != 1:
        problemas.append(f"tiene {len(entradas)} entradas y tiene que tener una, la foto")
    else:
        tipo = entradas[0].type.tensor_type
        dims = [d.dim_value if d.HasField("dim_value") else None for d in tipo.shape.dim]
        if tipo.elem_type != onnx.TensorProto.FLOAT or len(dims) != 4 or dims[1:] != [3, LADO, LADO]:
            problemas.append(f"su entrada tiene que ser una foto de (n, 3, {LADO}, {LADO}) en float32")
    return problemas


def _todos_los_nodos(modelo):
    pendientes = [modelo.graph] + [f for f in modelo.functions]
    while pendientes:
        grafo = pendientes.pop()
        for nodo in grafo.node:
            yield nodo
            for atributo in nodo.attribute:
                pendientes.extend([atributo.g] if atributo.HasField("g") else [])
                pendientes.extend(atributo.graphs)


def _todos_los_tensores(modelo):
    """Todos los tensores con números, también los dispersos y los de dentro de subgrafos y funciones."""
    pendientes = [modelo.graph] + [f for f in modelo.functions]
    while pendientes:
        grafo = pendientes.pop()
        yield from getattr(grafo, "initializer", [])
        for disperso in getattr(grafo, "sparse_initializer", []):
            yield from (disperso.values, disperso.indices)
        for nodo in grafo.node:
            for atributo in nodo.attribute:
                if atributo.HasField("t"):
                    yield atributo.t
                yield from atributo.tensors
                if atributo.HasField("sparse_tensor"):
                    yield from (atributo.sparse_tensor.values, atributo.sparse_tensor.indices)
                for disperso in atributo.sparse_tensors:
                    yield from (disperso.values, disperso.indices)
                pendientes.extend([atributo.g] if atributo.HasField("g") else [])
                pendientes.extend(atributo.graphs)


class Modelo:
    """Un modelo ya revisado, listo para decir el contenedor de una foto."""

    def __init__(self, ruta: Path):
        problemas = revisar_modelo(ruta)
        if problemas:
            raise ValueError(problemas[0])
        import onnxruntime

        opciones = onnxruntime.SessionOptions()
        opciones.intra_op_num_threads = 2
        self._sesion = onnxruntime.InferenceSession(
            str(ruta), sess_options=opciones, providers=["CPUExecutionProvider"]
        )
        self._entrada = self._sesion.get_inputs()[0].name
        prueba = self.puntuaciones(np.zeros((1, 3, LADO, LADO), dtype=np.float32))
        if prueba.shape != (len(CONTENEDORES),):
            raise ValueError(f"su primera salida tiene que dar {len(CONTENEDORES)} números por foto")

    def puntuaciones(self, x: np.ndarray) -> np.ndarray:
        salida = np.asarray(self._sesion.run(None, {self._entrada: x})[0], dtype=np.float64)
        if salida.size != len(CONTENEDORES) or not np.all(np.isfinite(salida)):
            raise ValueError(f"su primera salida tiene que dar {len(CONTENEDORES)} números por foto")
        return salida.reshape(-1)

    def contenedor(self, foto: Path | Image.Image, contenedores: tuple[str, ...]) -> str:
        """El contenedor con más puntuación entre los que reconoce tu modelo."""
        puntos = self.puntuaciones(preparar(foto))
        return max(contenedores, key=lambda c: puntos[CONTENEDORES.index(c)])


def medir(modelo: Modelo, carpetas: dict[str, list[Path]], contenedores: tuple[str, ...]):
    """Acierto con unas fotos de cada contenedor: (aciertos, total, {real: {dicho: cuántas}})."""
    confusion = {c: {d: 0 for d in contenedores} for c in contenedores}
    for real in contenedores:
        for foto in carpetas.get(real, []):
            confusion[real][modelo.contenedor(foto, contenedores)] += 1
    aciertos = sum(confusion[c][c] for c in contenedores)
    total = sum(sum(fila.values()) for fila in confusion.values())
    return aciertos, total, confusion
