
from pathlib import Path
import zipfile
import pickle
import warnings

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier
)

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from src.text_processing import clean_text
from src.resume_extractor import (
    extract_text_from_path,
    SUPPORTED_EXTENSIONS
)

warnings.filterwarnings("ignore")

# --------------------------------------------------
# PROJECT DIRECTORIES
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

RAW_DIR = ROOT / "data" / "raw"
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"


# --------------------------------------------------
# STEP 1: EXTRACT DATASET
# --------------------------------------------------

def prepare_dataset():

    """Extract ZIP dataset if readable resumes are not already present."""

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Check whether resume files already exist.
    existing_resumes = [
        file for file in DATA_DIR.rglob("*")
        if file.is_file()
        and file.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if existing_resumes:
        print(f"Found {len(existing_resumes)} existing resume files.")
        return DATA_DIR

    # Find ZIP files in raw folder.
    zip_files = list(RAW_DIR.glob("*.zip"))

    if not zip_files:
        raise FileNotFoundError(
            "No ZIP dataset found in data/raw/. "
            "Please place your resume dataset ZIP file there."
        )

    zip_path = zip_files[0]

    print(f"\nExtracting dataset: {zip_path.name}")

    try:
        with zipfile.ZipFile(zip_path, "r") as archive:

            # Extract dataset.
            archive.extractall(DATA_DIR)

        print("Dataset extracted successfully!")

    except zipfile.BadZipFile:
        raise ValueError(
            "The dataset ZIP file is invalid or corrupted."
        )

    # Verify extracted files.
    extracted_resumes = [
        file for file in DATA_DIR.rglob("*")
        if file.is_file()
        and file.suffix.lower() in SUPPORTED_EXTENSIONS
    ]

    if not extracted_resumes:
        raise ValueError(
            "ZIP extracted, but no PDF, DOCX, or TXT resumes were found."
        )

    print(f"Total resume files found: {len(extracted_resumes)}")

    return DATA_DIR


# --------------------------------------------------
# STEP 2: LOAD RESUME DATASET
# --------------------------------------------------

def load_dataset(dataset_dir):

    records = []

    print("\nReading resume files...")

    for file_path in dataset_dir.rglob("*"):

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        # Category is the immediate parent folder.
        category = file_path.parent.name

        try:
            text = extract_text_from_path(file_path)

            if text and text.strip():

                records.append({
                    "filename": file_path.name,
                    "category": category,
                    "text": text,
                    "word_count": len(text.split())
                })

        except Exception as exc:

            print(f"Could not read {file_path.name}: {exc}")

    df = pd.DataFrame(records)

    if df.empty:

        raise ValueError(
            "No readable resumes found. Check the dataset folder structure."
        )

    return df


# --------------------------------------------------
# STEP 3: BUILD MACHINE LEARNING MODELS
# --------------------------------------------------

def build_pipelines():

    return {

        "Random Forest": Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=1500,
                ngram_range=(1, 2)
            )),
            ("classifier", RandomForestClassifier(
                random_state=42
            ))
        ]),

        "Support Vector Machine": Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=1500,
                ngram_range=(1, 2)
            )),
            ("classifier", LinearSVC(
                random_state=42
            ))
        ]),

        "Multinomial Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=1500,
                ngram_range=(1, 2)
            )),
            ("classifier", MultinomialNB())
        ]),

        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=1500,
                ngram_range=(1, 2)
            )),
            ("classifier", LogisticRegression(
                random_state=42,
                max_iter=1000
            ))
        ]),

        "Gradient Boosting": Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=1500,
                ngram_range=(1, 2)
            )),
            ("classifier", GradientBoostingClassifier(
                random_state=42
            ))
        ]),

        "Extra Trees": Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=1500,
                ngram_range=(1, 2)
            )),
            ("classifier", ExtraTreesClassifier(
                random_state=42
            ))
        ]),

        "AdaBoost": Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=1500,
                ngram_range=(1, 2)
            )),
            ("classifier", AdaBoostClassifier(
                random_state=42,
            ))
        ]),

        "K-Nearest Neighbors": Pipeline([
            ("tfidf", TfidfVectorizer(
                max_features=1500,
                ngram_range=(1, 2)
            )),
            ("classifier", KNeighborsClassifier())
        ])

    }


# --------------------------------------------------
# STEP 4: MAIN TRAINING FUNCTION
# --------------------------------------------------

def main():

    # Create required directories.
    for folder in (MODEL_DIR, REPORT_DIR):
        folder.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("RESUME CLASSIFICATION - MODEL TRAINING")
    print("=" * 60)

    # Prepare dataset.
    dataset_dir = prepare_dataset()

    # Load resumes.
    df = load_dataset(dataset_dir)

    print(f"\nTotal resumes loaded: {len(df)}")

    print("\nResume category distribution:")
    print(df["category"].value_counts())

    # --------------------------------------------------
    # STEP 5: TEXT CLEANING
    # --------------------------------------------------

    print("\nCleaning resume text...")

    df["cleaned_text"] = df["text"].apply(clean_text)

    # Remove empty cleaned text.
    df = df[
        df["cleaned_text"].str.strip().ne("")
    ].copy()

    if df.empty:
        raise ValueError(
            "No usable resume text remains after cleaning."
        )

    print("Text cleaning completed!")

    # --------------------------------------------------
    # STEP 6: EXPLORATORY DATA ANALYSIS
    # --------------------------------------------------

    print("\nGenerating category distribution graph...")

    plt.figure(figsize=(10, 6))

    sns.countplot(
        data=df,
        y="category",
        order=df["category"].value_counts().index
    )

    plt.title("Resume Category Distribution")
    plt.xlabel("Number of Resumes")
    plt.ylabel("Resume Category")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "category_distribution.png",
        dpi=150
    )

    plt.close()

    # --------------------------------------------------
    # STEP 7: DATA VALIDATION
    # --------------------------------------------------

    if df["category"].nunique() < 2:

        raise ValueError(
            "At least two different resume categories are required."
        )

    if df["category"].value_counts().min() < 2:

        raise ValueError(
            "Each category needs at least two readable resumes."
        )

    # Encode category labels.
    label_encoder = LabelEncoder()

    y = label_encoder.fit_transform(df["category"])

    X = df["cleaned_text"]

    # --------------------------------------------------
    # STEP 8: TRAIN TEST SPLIT
    # --------------------------------------------------

    print("\nSplitting dataset into training and testing sets...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    # --------------------------------------------------
    # STEP 9: TRAIN ALL MODELS
    # --------------------------------------------------

    results = {}

    pipelines = build_pipelines()

    for name, pipeline in pipelines.items():

        print("\n" + "-" * 50)
        print(f"Training {name}...")

        try:

            pipeline.fit(X_train, y_train)

            predictions = pipeline.predict(X_test)

            accuracy = accuracy_score(
                y_test,
                predictions
            )

            results[name] = {
                "pipeline": pipeline,
                "accuracy": accuracy,
                "predictions": predictions
            }

            print(
                f"{name} Accuracy: {accuracy * 100:.2f}%"
            )

        except Exception as exc:

            print(
                f"Skipping {name} due to error: {exc}"
            )

    if not results:

        raise RuntimeError(
            "None of the machine learning models trained successfully."
        )

    # --------------------------------------------------
    # STEP 10: SELECT BEST MODEL
    # --------------------------------------------------

    best_name = max(
        results,
        key=lambda name: results[name]["accuracy"]
    )

    best = results[best_name]

    print("\n" + "=" * 60)
    print("BEST PERFORMING MODEL")
    print("=" * 60)

    print(f"Model: {best_name}")

    print(
        f"Accuracy: {best['accuracy'] * 100:.2f}%"
    )

    # --------------------------------------------------
    # STEP 11: CLASSIFICATION REPORT
    # --------------------------------------------------

    report = classification_report(
        y_test,
        best["predictions"],
        labels=range(len(label_encoder.classes_)),
        target_names=label_encoder.classes_,
        zero_division=0
    )

    report_path = REPORT_DIR / "classification_report.txt"

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    print("\nClassification Report:\n")
    print(report)

    # --------------------------------------------------
    # STEP 12: CONFUSION MATRIX
    # --------------------------------------------------

    cm = confusion_matrix(
        y_test,
        best["predictions"],
        labels=range(len(label_encoder.classes_))
    )

    plt.figure(figsize=(10, 7))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=label_encoder.classes_,
        yticklabels=label_encoder.classes_
    )

    plt.title(f"Confusion Matrix - {best_name}")
    plt.xlabel("Predicted Category")
    plt.ylabel("Actual Category")

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "confusion_matrix.png",
        dpi=150
    )

    plt.close()

    # --------------------------------------------------
    # STEP 13: MODEL COMPARISON
    # --------------------------------------------------

    accuracy_df = pd.DataFrame([
        {
            "Model": name,
            "Accuracy (%)": item["accuracy"] * 100
        }
        for name, item in results.items()
    ])

    accuracy_df = accuracy_df.sort_values(
        "Accuracy (%)",
        ascending=False
    )

    accuracy_df.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    print("\nModel Comparison:")
    print(accuracy_df.to_string(index=False))

    # --------------------------------------------------
    # STEP 14: SAVE CHAMPION MODEL
    # --------------------------------------------------

    model_data = {

        "model_name": best_name,

        "pipeline": best["pipeline"],

        "label_encoder": label_encoder

    }

    model_path = MODEL_DIR / "champion_model.pkl"

    with model_path.open("wb") as file:

        pickle.dump(
            model_data,
            file
        )

    print("\n" + "=" * 60)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"\nChampion model saved at:\n{model_path}")

    print(f"\nReports saved in:\n{REPORT_DIR}")


# --------------------------------------------------
# PROGRAM ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":

    main()
