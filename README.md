# Unibloom Emission Predictor (TabPFN + RAG)

A machine learning imputation and prediction pipeline for Life Cycle Assessment (LCA) emission factors (`kgCO2e`). The system combines **Retrieval-Augmented Generation (RAG)** via character n-gram TF-IDF nearest neighbors with a **TabPFN (Tabular Prior-Data Fitted Network)** foundation model ensemble, complete with **Explainable AI (XAI)** PDF audit generation and a Gradio web interface.

---

## Key Features
* **Smart Exact-Match Routing:** Automatically checks verified historical LCA records first. If an exact material and lifecycle stage match exists, it bypasses AI inference and returns the ground-truth value.
* **Leak-Free Feature Engineering (`V2BFeatureFactory`):** Normalizes locations, maps regional grid carbon intensities (`gCO2/kWh`) with annual decarbonization adjustments, classifies materials into 19 domain categories, and computes smoothed target statistics.
* **Retrieval-Augmented In-Context Learning:** Uses `char_wb` TF-IDF (`3–5` n-grams) and cosine similarity ($k=10$) to anchor predictions to structurally and contextually similar materials, preventing hallucination.
* **Heavy-Tail Target Modeling:** Applies an inverse hyperbolic sine (`asinh`) transformation to handle skewed emission factor distributions (ranging from `0.0` to `~100 kgCO2e`).
* **Automated XAI Audit Reports:** Generates downloadable PDF reports (`Unibloom_Official_XAI_Report.pdf`) detailing confidence ratings, expected bounds, regional grid factors, and the top-3 reference materials used to anchor each prediction.

---

## Repository Structure

| Notebook | Description |
| :--- | :--- |
| `V01.ipynb` | Initial baseline model and single-model TabPFN prototype. |
| `V_02.ipynb` | **Core v2.0b Pipeline:** Adds lifecycle-stage cleaning, grid intensity features, leak-free group splits, bootstrap confidence intervals, API JSON simulator, and Gradio XAI app. |
| `V03.ipynb` | Extended UI/XAI iterations and deployment refinements. |
| `imputation_pipeline.ipynb` | End-to-end batch imputation workflow for missing emission factors. |
| `imputation-final.ipynb` | Final production-ready handover notebook. |

---

## Model Performance (Unseen Materials Split)

Evaluated on a strict **70 / 15 / 15 group split** by `material_name` (26,141 total rows across 9,164 unique materials, 345 locations, and 13 lifecycle stages) to ensure zero material leakage between training and test sets:

| Metric | Validation (4,009 rows) | Test (4,094 rows) |
| :--- | :---: | :---: |
| **Median Absolute Error (MedAE)** | `0.364` | `0.343` |
| **Mean Absolute Error (MAE)** | `2.047` | `1.296` |
| **asinh MAE** | `0.364` | `0.328` |
| **Median Relative Error (MdAPE)** | — | `35.5%` |
| **Predictions Within 2x of True EF** | `63.1%` | `70.3%` |
| **Predictions Within 10x of True EF** | `93.7%` | `96.0%` |

---

## Quickstart & Setup

### 1. Prerequisites
* **Python 3.10+**
* **GPU Runtime Recommended:** Running TabPFN on CPU caps training subsets at 500–1,000 rows per model. Enable GPU (`Runtime > Change runtime type > GPU` in Google Colab) for full ensemble training (up to 10,000 rows per member).
* **Prior Labs / TabPFN API Token:** Register at [Prior Labs](https://ux.priorlabs.ai) to obtain a `TABPFN_TOKEN` for downloading model weights.

### 2. Installation
```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib tabpfn openpyxl gradio fpdf2
