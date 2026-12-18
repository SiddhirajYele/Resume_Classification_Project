# AI Resume Classification

## 1. Requirements
- Python 3.9 or newer
- pip

## 2. Put the dataset in the correct location
Copy your original dataset ZIP into `data/raw/`, for example:

`data/raw/P-729 Dataset.zip`

The ZIP should contain category folders, and each category folder should contain PDF, DOCX, or TXT resumes. Example:

```text
P-729 Dataset/
  React Developer/
    resume1.pdf
    resume2.docx
  SQL Developer/
    resume3.pdf
  PeopleSoft/
    resume4.txt
```

If the ZIP has one extra outer folder, that is okay as long as the category folders are the folders directly containing the resume files. If your dataset is already extracted, put its category folders inside `data/processed/`.

## 3. Create and activate a virtual environment (Windows PowerShell)

```powershell
python -m venv venv
.env\Scripts\Activate.ps1
```

If PowerShell blocks activation, use Command Prompt instead:

```cmd
venv\Scripts\activate
```

## 4. Install libraries

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 5. Train the model

Run this from the main `Resume_Classification` folder:

```bash
python train_model.py
```

This extracts the ZIP (if needed), trains and compares the classifiers, and creates:

- `models/champion_model.pkl`
- `reports/category_distribution.png`
- `reports/confusion_matrix.png`
- `reports/classification_report.txt`
- `reports/model_comparison.csv`

## 6. Start the Streamlit application

```bash
streamlit run app.py
```

Streamlit will display a local URL, usually `http://localhost:8501`. Open it in your browser and upload a PDF, DOCX, or TXT resume.

## Important notes
- Train the model before starting the app.
- Run commands from the project root folder, the folder containing `app.py`.
- If you change the dataset or preprocessing code, retrain the model.
- The pickle file is a Python-specific serialized artifact. Only load pickle files you created or otherwise trust.
- Scanned/image-only PDFs may need OCR; this project currently extracts selectable PDF text.
- Legacy `.doc` files are not supported; save them as `.docx` first.
