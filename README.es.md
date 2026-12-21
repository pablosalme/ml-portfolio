# Machine learning con Python

[English](README.md) · [Ejecución local](#ejecución-local) · [Pruebas](tests/)

Dos prácticas del máster de 2024, revisadas y ejecutadas de nuevo con datos públicos. Los cuadernos muestran el código, las gráficas y los resultados. Los módulos de Python se pueden ejecutar sin Jupyter.

| Experimento | Código Python | Cuaderno ejecutado | Métricas |
| --- | --- | --- | --- |
| Clasificación de dígitos manuscritos | [Entrenamiento y evaluación](ml_portfolio/digits.py) | [MNIST](notebooks/02-digits.ipynb) | [Matrices de confusión](results/mnist.json) |
| Predicción de gasto mensual | [Evaluación temporal](ml_portfolio/forecast.py) | [H02](notebooks/01-forecast.ipynb) | [Cinco periodos de prueba](results/h02.json) |

## Comprueba los resultados solo con Python

Desde la raíz del repositorio puedes ejecutar [dos pruebas](tests/test_reports.py) con la biblioteca estándar. Una calcula la diferencia de 173 errores a partir de las matrices de confusión. La otra cuenta en cuántos años gana AR(48) a partir de las diferencias mensuales. Ambas usan los resultados guardados y funcionan sin conexión ni entrenamiento.

```bash
python3 -m unittest discover -s tests -p test_reports.py -v
```

## ¿Qué dígitos reconoce mejor la red convolucional?

En 10.000 imágenes de prueba, la red convolucional cometió **173 errores menos**. La mayor diferencia se dio al reconocer el dígito 3, con 23 errores frente a los 72 de la red densa. El ocho siguió siendo el dígito con mayor tasa de error.

| Modelo | Parámetros | Aciertos | F1 macro | Errores |
| --- | ---: | ---: | ---: | ---: |
| Red densa | 119.810 | 95,18 % | 0,9514 | 482 |
| Red convolucional | 313.230 | 96,91 % | 0,9689 | 309 |

![Errores por dígito real. Ambas redes cometieron 12 errores con los ceros y la mayor diferencia se dio con el dígito 3.](results/mnist.png)

Usé la misma partición estratificada, la misma semilla y tres épocas para ambas redes. La convolucional tiene 2,6 veces más parámetros. Para aislar el efecto de la convolución compararía redes de tamaño similar con varias semillas.

## ¿Se mantiene la mejora al cambiar de año?

Comparé un modelo autorregresivo AR(48) con una referencia que repite el gasto del mismo mes del año anterior. En los últimos 12 meses, el error porcentual absoluto medio (MAPE) fue del **8,06 % con AR(48) y del 9,69 % con la referencia**.

![Error porcentual absoluto medio en cinco periodos. La referencia estacional tuvo menos error en tres de ellos.](results/h02.png)

Al repetir la prueba con cuatro fechas de corte anteriores, AR(48) ganó en **dos de los cinco periodos**. En los 60 meses, el MAPE fue del 7,488 % con AR(48) y del 7,512 % con la referencia. La pequeña diferencia y la variación entre años me llevarían a mantener el método más sencillo.

## Qué cambia respecto a las prácticas originales

- **MNIST.** Conservé las arquitecturas, la semilla (333), los lotes de 1.000 imágenes y las tres épocas. Esta versión usa entropía cruzada categórica con etiquetas enteras. Separé 6.000 imágenes de validación de las 60.000 de entrenamiento y evalué cada modelo final con las 10.000 de prueba. Estas imágenes ya se habían usado en el máster. Las cifras pertenecen a la nueva ejecución.
- **H02.** Los 195 valores del ejercicio coinciden con la serie pública de abril de 1992 a junio de 2008. La serie mide el gasto público australiano en subvenciones a corticoides. Reproduje la comparación del último año y añadí cuatro periodos anteriores y el análisis del error mensual.

## Ejecución local

Con Python 3.11 en macOS o Linux, ejecuta los siguientes comandos en una terminal.

```bash
git clone https://github.com/pablosalme/ml-portfolio.git
cd ml-portfolio
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m ml_portfolio.forecast
python -m pytest -q
```

El primer módulo descarga una [versión fija del CSV](https://github.com/vincentarelbundock/Rdatasets/blob/cc03c29690889dbe83089f5206e2422db8c3f71f/csv/fpp2/h02.csv) y comprueba su huella SHA-256. Las pruebas utilizan ejemplos sintéticos e informes guardados y se pueden ejecutar sin conexión. Las que requieren TensorFlow se activan al instalar las dependencias de clasificación.

```bash
python -m pip install -e ".[digits]"
python -m ml_portfolio.digits
python -m pytest -q
```

Keras descarga MNIST la primera vez y lo guarda en caché. Los dos módulos escriben las métricas en `results/`. La ejecución documentada se hizo con Python 3.11 en una CPU Apple Silicon. Los valores exactos del entrenamiento pueden variar según el equipo y las versiones de las bibliotecas.

Para ejecutar los cuadernos en un editor Jupyter, instala `python -m pip install -e ".[digits,notebooks]"` y selecciona el entorno virtual del proyecto como kernel. Puedes leer los resultados directamente en GitHub.

## Datos y licencia

- [H02, Medicare Australia](https://pkg.robjhyndman.com/fpp2/reference/h02.html), a través de [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/doc/fpp2/h02.html). Cifras en millones de dólares australianos.
- [MNIST a través de Keras](https://keras.io/api/datasets/mnist/), de Yann LeCun y Corinna Cortes, bajo [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).

El código se distribuye con [licencia MIT](LICENSE). Los datos mantienen sus propias condiciones de uso. El repositorio incluye las implementaciones, las métricas y las pruebas. Los enunciados, los datos originales y los pesos de las redes se mantienen fuera del repositorio.
