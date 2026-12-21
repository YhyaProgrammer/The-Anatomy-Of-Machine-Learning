# The Anatomy of Machine Learning

**From First Principles to AI Model Engineering**

<img src="assets/cover.png" alt="The Anatomy of Machine Learning book cover" width="300">

![Python](https://img.shields.io/badge/Python-3.12-blue) ![Chapters](https://img.shields.io/badge/Chapters-70-teal) ![Projects](https://img.shields.io/badge/Projects-25-orange)

A practical textbook for readers who know basic Python but are new to machine learning. Learn the intuition, mathematics and implementation behind algorithms, then build, inspect, train and optimize your own models.

## Start here

- [Read or download the 368-page textbook](book/The_Anatomy_of_Machine_Learning.pdf)
- [Open the setup notebook](companion/notebooks/00_Getting_started.ipynb)
- [Browse all notebooks](companion/notebooks)
- [Browse standalone Python scripts](companion/scripts)
- [Read detailed environment instructions](companion/README.md)

## Learning roadmap

| Chapters | Topics |
|---|---|
| 1–4 | Machine learning foundations |
| 5–10 | Linear algebra, probability, statistics and optimization |
| 11–20 | Applied Python, data preparation and feature engineering |
| 21–30 | Supervised learning and ensemble methods |
| 31–40 | Unsupervised learning, evaluation and model selection |
| 41–54 | Neural networks, PyTorch and model training |
| 55–59 | Tokenization, attention, transformers and miniature language models |
| 60–64 | Transfer learning, fine-tuning, LoRA and QLoRA concepts |
| 65–68 | Pruning, quantization, distillation and export |
| 69–70 | Independent projects and capstone |

## How to use the companion

Read a chapter, open its matching notebook, predict the output, run the cells in order, then change a parameter and explain what happened. Compare your results with the saved reference outputs. Complete the chapter questions and projects independently before consulting the book's answers.

```text
Read → Predict → Run → Experiment → Evaluate → Build
```

## Local installation

Install [Python 3.12](https://www.python.org/downloads/) and download or clone this repository using its GitHub Code menu. Open a terminal in the repository root.

```bash
cd companion
python -m venv .venv
```

Activate the environment in Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```bash
source .venv/bin/activate
```

Install the core dependencies and launch JupyterLab:

```bash
python -m pip install -r core.txt
jupyter lab
```

Open `notebooks/00_Getting_started.ipynb`. Use a fresh kernel for each chapter. The dependency files record the reference environment; package availability may vary by platform.

### VS Code and PyCharm

Open the companion directory in [VS Code](https://code.visualstudio.com/) with the Python and Jupyter extensions, or in [PyCharm](https://www.jetbrains.com/pycharm/). Select the `.venv` Python interpreter. Run notebooks in an environment with notebook support, or execute the matching scripts directly.

### Kaggle notebooks

Visit [Kaggle Code](https://www.kaggle.com/code), create a notebook or import a supplied `.ipynb` file. Select a GPU accelerator in notebook settings when available and needed. Install missing dependencies in the notebook environment; retain its compatible GPU-enabled PyTorch build. Restart the kernel if required. Free accelerator access is subject to eligibility, quotas and availability. GPU workflows have not been hardware-tested for this edition.

## Run your first model

```bash
python scripts/21_Linear_regression.py
```

Or try this small independent example in a notebook:

```python
from sklearn.linear_model import LinearRegression

X = [[1], [2], [3]]
y = [4, 6, 8]
model = LinearRegression().fit(X, y)
print(round(float(model.predict([[4]])[0]), 2))
```

Expected output:

```text
10.0
```

The model learns the relationship between input and output rather than receiving the prediction as a hard-coded rule.

## Advanced dependencies

Install only the packages needed for the chapter you are studying.

| File | Purpose |
|---|---|
| [core.txt](companion/core.txt) | Numerical computing, classical ML and notebooks |
| [boosting.txt](companion/boosting.txt) | Ensemble libraries |
| [neural.txt](companion/neural.txt) | Neural network support |
| [language.txt](companion/language.txt) | Language model adaptation and low precision |
| [export.txt](companion/export.txt) | Model export and inference |

For PyTorch, select a compatible CPU or GPU build using the [official installation guide](https://pytorch.org/get-started/locally/). See the [companion guide](companion/README.md) for platform-specific notes, including bitsandbytes and XGBoost.

## Projects

Start with [Chapter 69](companion/notebooks/69_Independent_projects.ipynb) and finish with [Chapter 70](companion/notebooks/70_Engineering_projects_and_capstone.ipynb). Build regression and classification systems, neural networks, miniature language models and model optimization experiments. Record your baseline, metrics, failure cases and improvements.

## Reproducibility

The reference worked examples were executed on CPU. Saved outputs are provided for comparison; timings, numerical precision and model scores may vary. Some scripts write or replace local model checkpoints and figures. Work in a writable directory and keep your own experiments separate. Pruning and quantization do not guarantee unchanged accuracy or faster inference.

## Contributing

Issues and pull requests are welcome for corrections, clearer explanations, reproducible bugs and improved exercises. Include the chapter, package versions, expected behavior and actual output. Do not submit credentials, private datasets or material you lack permission to redistribute.

## Credits and licensing

See the textbook bibliography and image credits, and the [companion source notes](companion/README.md). Third-party datasets and images retain their respective licenses. The handwritten digit data is credited to E. Alpaydin and C. Kaynak ([UCI dataset](https://doi.org/10.24432/C50P49), CC BY 4.0). The camera photograph is credited to Lav Varshney (CC0).

A repository-wide reuse license has not yet been selected. Public visibility alone does not grant permission to redistribute or modify the textbook or companion code.
