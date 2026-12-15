# stronk_machine_learning_models

An end-to-end Machine Learning suite covering **Numerical Regression**, **Image Classification**, and **Text Classification**, wrapped in an interactive **Streamlit GUI**.

Each pipeline performs exploratory data analysis (EDA), data cleaning & preprocessing, a reproducible **70% / 15% / 15%** train/validation/test split (`random_state=42`), hyperparameter tuning on the validation set, test-set evaluation, and model serialization using `joblib`.

---

## Project Overview

| Part | Task | Dataset | Target / Classes | Models Implemented |
| :--- | :--- | :--- | :--- | :--- |
| **Part A** | Numerical Regression | [Medical Insurance Cost (Kaggle)](https://www.kaggle.com/datasets/mirichoi0218/insurance) | Continuous `charges` (USD) | Linear Regression, k-NN Regressor |
| **Part B** | Image Classification | [Intel Image Classification (Kaggle)](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) | 5 scenes: `buildings`, `forest`, `mountain`, `sea`, `street` *(excluded `glacier`)* | Logistic Regression, k-NN Classifier |
| **Part C** | Text Classification | [BBC News Articles](https://github.com/derekgreene/bbc-datasets) | 5 topics: `business`, `entertainment`, `politics`, `sport`, `tech` | Logistic Regression (TF-IDF) |
| **Part D** | Interactive GUI | Pre-trained `.joblib` artifacts | Live predictions across all 3 data modalities | Streamlit Web App (`gui/app.py`) |

---

## Repository Structure

```text
stronk_machine_learning_models/
├── gui/
│   └── app.py                      # Streamlit GUI (loads saved models, no retraining)
├── models/                         # Saved .joblib models, scalers, encoders & TF-IDF vectorizer
├── numerical/
│   ├── dataset/insurance.csv       # Medical Insurance dataset
│   ├── plots/                      # Histograms, correlation heatmap & Actual vs. Predicted plots
│   ├── eda.py                      # Summary statistics & EDA visualizations
│   ├── processor.py                # Deduplication, 70/15/15 split, imputation, encoding & scaling
│   ├── linearRegression.py         # Linear Regression training, evaluation & saving
│   ├── scratchLinearRegression.py  # NumPy from-scratch Linear Regression vs. scikit-learn
│   └── KNN.py                      # k-NN Regressor tuning (k=1..25), evaluation & saving
├── images/
│   ├── dataset/seg/                # 5 scene folders (buildings, forest, mountain, sea, street)
│   ├── plots/                      # Class distribution pie charts (raw & stratified sample)
│   ├── eda.ipynb                   # Image EDA notebook (class counts & image dimensions)
│   ├── eda.py                      # Image EDA script
│   ├── processor.py                # Balanced sampling (5,000 imgs), 64x64 resize, RGB norm & scaling
│   ├── logisticRegression.py       # Logistic Regression tuning (C values) & model saving
│   └── knn.py                      # k-NN Classifier tuning (odd k=1..25) & model saving
├── text/
│   ├── dataset/bbc/                # Raw BBC News .txt files organized by topic folder
│   ├── plots/                      # Class distribution pie chart & word-count histogram
│   ├── eda.ipynb                   # Text EDA notebook (class counts, word lengths & duplicates)
│   ├── preprocessing.py            # Dataset loader & clean_text (lowercase, HTML/punct/stopword removal)
│   └── train.py                    # Deduplication, TF-IDF vectorization, C tuning, metrics & saving
├── Dockerfile                      # Containerized setup for launching the Streamlit GUI
├── requirements.txt                # Pinned Python dependencies
└── README.md
```

---

## Datasets Setup

- **Part A (Numerical):** Included directly at `numerical/dataset/insurance.csv`.
- **Part B (Images):** Download [Intel Image Classification](https://www.kaggle.com/datasets/puneet6060/intel-image-classification) and place the 5 selected class folders (`buildings`, `forest`, `mountain`, `sea`, `street`) inside `images/dataset/seg/`.
- **Part C (Text):** Download the [BBC News Dataset](https://github.com/derekgreene/bbc-datasets) and place the 5 topic folders (`business`, `entertainment`, `politics`, `sport`, `tech`) inside `text/dataset/bbc/`.

---

## Installation & Environment Setup

**Python version:** Python `3.11` or `3.12`

### Linux / macOS
```bash
git clone https://github.com/RealAhmedKhairi/stronk_machine_learning_models.git
cd stronk_machine_learning_models
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Windows (PowerShell)
```powershell
git clone https://github.com/RealAhmedKhairi/stronk_machine_learning_models.git
cd stronk_machine_learning_models
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Running EDA Notebooks & Training Pipelines

Run all commands from the **project root directory** with your virtual environment activated.

### 1. Exploratory Data Analysis (EDA)
```bash
# Part A: Numerical EDA (generates numerical/eda.txt and plots in numerical/plots/)
python numerical/eda.py

# Part B & Part C: Launch Jupyter to view and run images/eda.ipynb and text/eda.ipynb
jupyter notebook
```

### 2. Model Training & Saving Artifacts (`models/`)

> **Note on `image_knn_model.joblib`:** Most pre-trained `.joblib` models are already committed in `models/`. Because `models/image_knn_model.joblib` (~165 MB) exceeds GitHub's 100 MB file limit, it is listed in `.gitignore`—run `images/knn.py` once locally if you want to test the Image k-NN option in the GUI.

**Linux / macOS:**
```bash
# Part A: Numerical Regression
PYTHONPATH=numerical python numerical/linearRegression.py
PYTHONPATH=numerical python numerical/KNN.py
PYTHONPATH=numerical python numerical/scratchLinearRegression.py

# Part B: Image Classification
PYTHONPATH=images python images/logisticRegression.py
PYTHONPATH=images python images/knn.py

# Part C: Text Classification
PYTHONPATH=text python text/train.py
```

**Windows (PowerShell):**
```powershell
# Part A: Numerical Regression
$env:PYTHONPATH="numerical"; python numerical/linearRegression.py
$env:PYTHONPATH="numerical"; python numerical/KNN.py
$env:PYTHONPATH="numerical"; python numerical/scratchLinearRegression.py

# Part B: Image Classification
$env:PYTHONPATH="images"; python images/logisticRegression.py
$env:PYTHONPATH="images"; python images/knn.py

# Part C: Text Classification
$env:PYTHONPATH="text"; python text/train.py
```

---

## Launching the GUI (Part D)

Start the Streamlit web interface from the project root:

```bash
streamlit run gui/app.py
```

Then open **`http://localhost:8501`** in your browser to:
1. **Part A Tab:** Enter patient attributes (`Age`, `Sex`, `BMI`, `Children`, `Smoker`, `Region`) to predict medical insurance charges.
2. **Part B Tab:** Upload a `.jpg` or `.png` scene photo to classify it into one of the 5 scene categories.
3. **Part C Tab:** Paste or type a news article to classify its topic.

### Optional: Run with Docker
```bash
docker build -t stronk-ml-models .
docker run -p 8501:8501 stronk-ml-models
```

## pictures

![alt text](image.png)
![alt text](image-1.png)
![alt text](image-2.png)

---

## Summary of Results (Test Set)

| Part | Model | Best Validation Hyperparameter | Test Set Performance |
| :--- | :--- | :---: | :--- |
| **Part A (Numerical)** | Linear Regression | — | MAE: `4625.02` \| RMSE: `6280.44` \| R²: `0.7600` |
| **Part A (Numerical)** | k-NN Regressor | `k = 14` | MAE: `4206.10` \| RMSE: `6192.08` \| R²: `0.7667` |
| **Part B (Images)** | Logistic Regression | `C = 0.001` | Accuracy: `58.13%` (5 balanced classes, raw `64x64` RGB pixels) |
| **Part B (Images)** | k-NN Classifier | `k = 5` | Accuracy: `45.33%` (5 balanced classes, raw `64x64` RGB pixels) |
| **Part C (Text)** | Logistic Regression | `C = 1` | Accuracy: `98.75%` (TF-IDF features) |

---

## Commit Conventions

When contributing to this repository, follow these commit prefixes:

- **`feat:`** — Adding new code, models, or features (e.g., `feat: add Streamlit GUI for Part D`).
- **`fix:`** — Fixing a bug or issue (e.g., `fix: use cross-platform path in text loader`).
- **`perf:`** — Improving execution speed or reducing memory usage.
- **`style:`** — Formatting or cleaning up code readability without changing logic.
- **`chore:`** — Maintenance updates to `.gitignore`, `requirements.txt`, Docker configs, or documentation (e.g., `chore: ignore image_knn_model.joblib exceeding 100MB`).
