# ¿A qué contenedor va esto?

El enunciado completo, con la nota y las fechas, está en tu aula. Aquí tienes lo que necesitas para trabajar.

## Qué hay en el repositorio

- `trabajo.toml`: **lo que rellenas a mano.** Qué contenedores reconoce tu modelo, cómo tiene que hacer el profesor sus fotos para que funcione y de dónde salen las tuyas.
- `fotos/<contenedor>/`: tus fotos para **entrenar**, una carpeta por contenedor (`amarillo`, `azul`, `verde`, `organico`, `restos`). Tus fotos **no se suben**: se quedan en tu ordenador (lo hace `.gitignore`), así que da igual cuántas pongas.
- `validacion/<contenedor>/`: **otras** fotos tuyas, hechas en otros sitios o con otros objetos, que el modelo no ve al entrenar. Con ellas sabes si vas bien.
- `entrenar.py`: un modelo de partida que mira solo los colores. Acierta poco: cámbialo por lo que quieras, con la ayuda de tu IA.
- `modelo/modelo.onnx`: tu modelo entrenado. **Se entrega**: lo crea `entrenar.py` (o lo que pongas en su lugar).
- `comprobar.py`: revisa `trabajo.toml` y el modelo, y te dice cuánto acierta con tus fotos de validación.
- `clasificar.py`: dile una foto o una carpeta y te dice el contenedor de cada una.
- `reducir.py`: deja tus fotos pequeñas (se entrena más rápido) y sin los datos de dónde se hicieron.
- `contenedor.py`: lo fijo del trabajo (cómo se prepara la foto, qué modelo se acepta, cómo se elige el contenedor). La corrección usa su propia copia: **no lo cambies**.

## Cómo se trabaja

1. Clona este repositorio en PyCharm: **File → Project from Version Control…**, pega su dirección y pulsa
   **Clone**.
2. Copia tus fotos a `fotos/<contenedor>/` y a `validacion/<contenedor>/`, y ejecuta en la terminal de PyCharm (o en PowerShell, desde la carpeta del repositorio):

       uv run reducir.py
       uv run entrenar.py
       uv run comprobar.py

3. Cambia `trabajo.toml`, tus fotos o `entrenar.py`, y vuelve a entrenar y comprobar. Repite hasta que te convenza.

**El modelo lo entrenas tú, desde cero y con tus fotos.** No vale partir de una red ni de unos pesos entrenados por
otros (MobileNet, ResNet, modelos de Hugging Face, de Kaggle…).

Si usas otra forma de entrenar (por ejemplo, una red neuronal tuya), lo único fijo es lo que pide `contenedor.py`: un ONNX con una entrada de forma `(n, 3, 224, 224)`, la foto como la deja `preparar()`, y cinco números de salida, uno por contenedor, en el orden `amarillo, azul, verde, organico, restos`. 
Nada de `pickle`. 
Si tu modelo trabaja con otro tamaño, que empiece reescalando la foto dentro del propio ONNX. Las librerías que añadas, con `uv add`.

## Entrega

    git add .
    git commit -m "Mis fotos, mi modelo y cómo hacer las fotos"
    git push

Tus fotos no viajan: se suben `trabajo.toml`, tu código y tu modelo. En cada `push` el aula comprueba que `trabajo.toml` se entiende y que tu modelo se acepta y contesta. La nota la
ponen las fotos del profesor, hechas como dices en `trabajo.toml`, cuando se cierre el plazo.
