# data -driven personality insights

This project runs an ML/analytics script that loads `responses_data.csv`, preprocesses it, trains multiple models to predict **“Happiness in life”**, performs a classification ROC analysis, and prints example predictions (including a simple interest recommendation).

The existing ML logic is contained in `DDPI.py`. The new `app/` code provides a clean entrypoint for running the legacy script in a consistent way (including an optional headless mode for Docker/CI).

## Features

- Loads and preprocesses the CSV dataset (`responses_data.csv`)
- Detects Likert-scale columns and applies bounds/rounding
- Imputes missing numeric values with `KNNImputer`
- Builds PCA-based trait features and computes consistency metrics
- Compares regression models for **Happiness in life**
- Compares classification models and prints the best ROC AUC
- Provides helper functions for:
  - cluster prediction (`predict_cluster_for_new_person`)
  - happiness prediction (`predict_happiness`)
  - simple interest recommendations (`recommend_interests`)

## Architecture

- `DDPI.py` (legacy): the original single-file script with all ML logic.
- `app/main.py`: wrapper entrypoint that:
  - sets working directory so the legacy script can find the CSV via its relative path
  - optionally runs in headless mode by disabling blocking `matplotlib` display

## Folder Structure

```text
data -driven personality insights/
├── app/
│   ├── __init__.py
│   └── main.py
├── DDPI.py
├── responses_data.csv
├── tests/
│   └── test_structure.py
├── requirements.txt
├── requriedments.txt
├── README.md
├── .gitignore
├── Dockerfile
├── .dockerignore
└── .github/
    └── workflows/
        └── ci.yml
```

## Requirements

- Python 3.10+ (the project was developed with modern Python 3.x)
- See `requirements.txt` for Python dependencies

### System dependencies (Docker)

- `xgboost` typically requires OpenMP runtime libraries; the Dockerfile installs minimal runtime deps.

## Installation

```bash
python -m venv venv

# Windows
venv\\Scripts\\activate

pip install -r requirements.txt
```

## Running the Application

### Streamlit (recommended)

```bash
streamlit run app/streamlit_app.py
```

### CLI wrapper

```bash
python -m app.main
```

### Headless mode (recommended for Docker/CI)

```bash
set DDPI_HEADLESS=1
python -m app.main
```

## Deployment

The most appropriate deployment method for this project (based on the fact it is a single Python script, not a web server) is **Docker**.

Docker runs the script and prints results to stdout.

## Docker

### Build

```bash
docker build -t ddpi .
```

### Run

```bash
docker run --rm ddpi
```

## CI / CD

This repo includes a GitHub Actions workflow that:

- checks out the repo
- sets up Python
- installs dependencies
- runs lightweight validation tests

## Troubleshooting

- `FileNotFoundError: responses_data.csv`: run via `python -m app.main` from the project root (the wrapper sets the working directory correctly).
- Matplotlib GUI hangs: set `DDPI_HEADLESS=1` (Docker and CI do this automatically).
- `xgboost` install issues: ensure you are using the provided Dockerfile or that your Python environment supports prebuilt wheels for your platform.

## License

MIT

