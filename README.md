# Machine learning with Python

[Leer en español](README.es.md) · [Run locally](#run-locally) · [Tests](tests/)

Two experiments from my 2024 coursework, rebuilt with public data. Each notebook includes the code, executed outputs and a short error analysis. The Python modules run independently of Jupyter.

| Experiment | Python | Executed notebook | Metrics |
| --- | --- | --- | --- |
| Handwritten digit classification | [Train and evaluate](ml_portfolio/digits.py) | [MNIST](notebooks/02-digits.ipynb) | [Confusion matrices](results/mnist.json) |
| Monthly expenditure forecasting | [Backtest](ml_portfolio/forecast.py) | [H02](notebooks/01-forecast.ipynb) | [Five test periods](results/h02.json) |

## Check the results with Python alone

From the repository root, run the [two checks](tests/test_reports.py) with the standard library. They recalculate the 173-error difference from the confusion matrices and count how often AR(48) wins from the monthly errors. They use the saved results, so you can run them offline without training either model.

```bash
python3 -m unittest discover -s tests -p test_reports.py -v
```

## What changed when I used a convolutional network?

On 10,000 test images, the convolutional network made **173 fewer mistakes**. Its biggest gain was on handwritten threes, with 23 mistakes instead of 72. Eights still had the highest error rate.

| Model | Parameters | Accuracy | Macro F1 | Errors |
| --- | ---: | ---: | ---: | ---: |
| Dense | 119,810 | 95.18% | 0.9514 | 482 |
| Convolutional | 313,230 | 96.91% | 0.9689 | 309 |

![Test error by true digit. Both models made 12 mistakes on zeros. The largest gain was on threes.](results/mnist.png)

Both networks used the same stratified split, seed and three training epochs. The convolutional model has 2.6 times as many parameters. A comparison at matched capacity and across several seeds would help isolate the effect of convolution.

## Does the forecasting result hold across years?

I compared an AR(48) model with a simple forecast that repeats the same month from the previous year. In the final 12 months, AR(48) reduced mean absolute percentage error (MAPE) from **9.69% to 8.06%**. That period alone gives an incomplete picture.

![Mean absolute percentage error in five test periods. The seasonal baseline won three of the five.](results/h02.png)

With the training cutoff moved back in one-year steps, AR(48) won **two of five** non-overlapping test periods. Mean errors across 60 months were 7.488% for AR(48) and 7.512% for the seasonal baseline. I would keep the simpler forecast given that small and inconsistent advantage.

## What this edition changes

- **MNIST.** I kept the original architectures, seed (333), batch size (1,000) and three epochs. This version uses sparse categorical cross-entropy for ten mutually exclusive labels. It reserves 6,000 of the 60,000 training images for validation and scores each final model on the official test set. The test set was already familiar from the coursework. The reported numbers belong to this rerun.
- **H02.** The original 195 monthly values match the public series from April 1992 through June 2008. The series measures Australian government expenditure on corticosteroid subsidies. The final-year comparison reproduces the original exercise. The four earlier periods and monthly error analysis are additions.

## Run locally

Use Python 3.11 and a virtual environment. From a terminal on macOS or Linux, run these commands.

```bash
git clone https://github.com/pablosalme/ml-portfolio.git
cd ml-portfolio
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m ml_portfolio.forecast
python -m pytest -q
```

The forecasting run fetches a [pinned CSV](https://github.com/vincentarelbundock/Rdatasets/blob/cc03c29690889dbe83089f5206e2422db8c3f71f/csv/fpp2/h02.csv) and checks its SHA-256 digest. The offline tests use synthetic examples and saved reports. Tests that require TensorFlow are skipped until the following extra is installed.

```bash
python -m pip install -e ".[digits]"
python -m ml_portfolio.digits
python -m pytest -q
```

Keras downloads and caches MNIST on first use. Both commands write their metrics under `results/`. The recorded run used Python 3.11 on an Apple Silicon CPU. Exact training scores can vary with hardware and library builds.

To run the notebooks in a Jupyter editor, install `python -m pip install -e ".[digits,notebooks]"` and select the project's virtual environment as the kernel. GitHub displays the saved outputs without installation.

## Data and licence

- [H02, Medicare Australia](https://pkg.robjhyndman.com/fpp2/reference/h02.html) via [Rdatasets](https://vincentarelbundock.github.io/Rdatasets/doc/fpp2/h02.html). Values are in millions of Australian dollars.
- [MNIST via Keras](https://keras.io/api/datasets/mnist/), credited to Yann LeCun and Corinna Cortes under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).

The [MIT licence](LICENSE) covers the project code. The underlying datasets retain their own terms. This repository contains the two implementations, summaries and tests. Course handouts, raw datasets and trained weights are excluded.
