# Resume Screener Project Instructions (For Lovable AI)

Use this document to recreate the exact same project with the same behavior and outputs.

## 1) Project Goal

Build a Streamlit web app that:

1. Predicts the most likely job role/category from uploaded resume `.txt` files.
2. Ranks uploaded resumes against a pasted job description using semantic similarity.
3. Lets users download results as CSV files.

The project has two pipelines:

- **Classification pipeline**: TF-IDF + Logistic Regression (trained on `UpdatedResumeDataSet.csv`)
- **Semantic ranking pipeline**: Sentence Transformers embeddings + cosine similarity

## 2) Tech Stack

- Python 3.10+ (3.11 recommended)
- Streamlit for UI
- pandas + numpy for data handling
- scikit-learn for TF-IDF and Logistic Regression
- joblib for model artifact persistence
- sentence-transformers (`all-MiniLM-L6-v2`) for semantic ranking

Use these dependencies:

```txt
pandas>=2.0.0
scikit-learn>=1.3.0
scipy>=1.11.0
streamlit>=1.28.0
joblib>=1.3.0
sentence-transformers>=3.0.0
```

## 3) Required Files and Their Purpose

- `UpdatedResumeDataSet.csv`
  - Training dataset
  - Must contain columns: `Category`, `Resume`

- `train_model.py`
  - Reads dataset
  - Cleans null/empty text
  - Trains TF-IDF + Logistic Regression
  - Evaluates on stratified hold-out split
  - Retrains on full dataset for deployment
  - Saves artifact: `artifacts/model_bundle.joblib`

- `app.py`
  - Main Streamlit app
  - Loads trained bundle (or auto-trains if missing)
  - Tab 1: role prediction from uploaded resume text files
  - Tab 2: semantic JD-vs-resume ranking ("SMART MODE")
  - CSV download buttons for both modes

- `artifacts/model_bundle.joblib` (generated)
  - Contains:
    - `vectorizer`
    - `classifier`
    - `X_corpus`
    - `categories`
    - `resume_texts`
    - `holdout_accuracy`
    - `classification_report`
    - `class_labels`

## 4) Exact Model/Training Logic

Training script behavior:

1. Read CSV with UTF-8.
2. Validate required columns `Category` and `Resume`.
3. Drop rows with null category/resume.
4. Trim resume strings and remove empty resumes.
5. Stratified train/test split:
   - `test_size=0.2`
   - `random_state=42`
6. TF-IDF vectorizer config:
   - `max_features=30000`
   - `ngram_range=(1, 2)`
   - `min_df=1`
   - `max_df=0.9`
   - `sublinear_tf=True`
   - `stop_words="english"`
7. Logistic Regression config:
   - `max_iter=4000`
   - `class_weight="balanced"`
   - `C=1.0`
   - `solver="lbfgs"`
   - `n_jobs=-1`
8. Evaluate hold-out accuracy + classification report.
9. Refit vectorizer and classifier on full dataset.
10. Save `model_bundle.joblib`.

## 5) Exact App Behavior

### General

- Streamlit page:
  - title: `Resume Screener`
  - icon: `📄`
  - layout: `wide`

- Sidebar:
  - Text input for dataset path (default `UpdatedResumeDataSet.csv`)
  - Shows metrics:
    - Resumes in model
    - Categories
    - Hold-out accuracy (if present)
  - "Retrain on current CSV" button

- Startup logic:
  - If `artifacts/model_bundle.joblib` exists: load it.
  - If not: auto-run `train_model.py --csv <path>` once and then load artifact.
  - Cache model and sentence transformer using `st.cache_resource`.

### Tab 1: Predict Roles

- Accept multiple `.txt` resume files.
- Decode as UTF-8 (`errors="ignore"`), strip empty files.
- For each resume:
  - Compute class probabilities via trained classifier.
  - Sort descending.
  - Show:
    - Resume file
    - Predicted role
    - Confidence
    - Top K roles (K selectable from 2 to 5; default 3)
    - Resume preview (first ~400 chars)
- Offer download as `resume_roles.csv`.

### Tab 2: Semantic Ranking Mode (SMART MODE)

- User pastes a job description text.
- Uploads multiple `.txt` resume files.
- Use sentence-transformers model:
  - `sentence-transformers/all-MiniLM-L6-v2`
- Encode `[job_description, resume1, resume2, ...]` with normalized embeddings.
- Compute similarity score using dot product (`resume_embeddings @ query_embedding`).
- Rank descending by similarity.
- For each ranked resume also show classifier top category + confidence.
- Show best candidate summary and downloadable `resume_ranking.csv`.

## 6) Commands to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train model manually:

```bash
python train_model.py --csv UpdatedResumeDataSet.csv
```

Run app:

```bash
streamlit run app.py
```

## 7) Deployment/Publish Requirements

For deployment, keep these files in repository root:

- `app.py`
- `train_model.py`
- `requirements.txt`
- `UpdatedResumeDataSet.csv` (or provide external path)

Runtime requirements:

- Internet access on first run to download `all-MiniLM-L6-v2` model (unless pre-cached).
- Write access to create `artifacts/model_bundle.joblib`.

If deployment platform has ephemeral storage:

- Re-training may happen again if artifact is not persisted.
- Prefer persistent disk or pre-build artifact in image.

## 8) Rebuild Prompt for Lovable (Copy/Paste)

Build a Python Streamlit app named "Resume Screener" with two tabs:
1) "Predict roles" tab that accepts multiple resume .txt files, runs TF-IDF + Logistic Regression category prediction, and shows predicted role, confidence, top-k roles, and 400-char preview.
2) "Semantic Ranking Mode (SMART MODE)" tab that accepts a job description and multiple resume .txt files, uses sentence-transformers/all-MiniLM-L6-v2 embeddings with normalized vectors, computes similarity by dot product, ranks resumes descending, and also shows predicted category/confidence from the classifier.

Add sidebar with dataset CSV path input (default UpdatedResumeDataSet.csv), metrics (resumes count, categories count, hold-out accuracy), and retrain button.

Implement a training script train_model.py that reads UpdatedResumeDataSet.csv with columns Category and Resume, cleans empty rows, uses stratified 80/20 split, TF-IDF config max_features=30000, ngram_range=(1,2), min_df=1, max_df=0.9, sublinear_tf=True, stop_words='english', and LogisticRegression config max_iter=4000, class_weight='balanced', C=1.0, solver='lbfgs', n_jobs=-1.

Evaluate hold-out accuracy and classification report, then refit on full dataset and save artifacts/model_bundle.joblib containing vectorizer, classifier, X_corpus, categories, resume_texts, holdout_accuracy, classification_report, and class_labels.

In app startup, if artifact missing, auto-run train_model.py once and then load bundle. Add CSV download buttons in both tabs.

Use requirements:
pandas>=2.0.0
scikit-learn>=1.3.0
scipy>=1.11.0
streamlit>=1.28.0
joblib>=1.3.0
sentence-transformers>=3.0.0
