
from pathlib import Path
import pickle

import pandas as pd
import streamlit as st
import plotly.express as px

from src.text_processing import clean_text
from src.resume_extractor import extract_text_from_upload
from src.experience_extractor import analyze_experience


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "champion_model.pkl"
REPORT_DIR = ROOT / "reports"
DATA_DIR = ROOT / "data" / "processed"


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ResumeAI Analyzer",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
    .main {
        background-color: #f7f9fc;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    .hero {
        padding: 25px;
        border-radius: 15px;
        background: linear-gradient(120deg, #123c69, #247ba0);
        color: white;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        font-size: 32px;
    }

    .hero p {
        color: #e8f1fa;
        font-size: 16px;
    }
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    if not MODEL_PATH.exists():
        return None

    # Only load trusted model files created by your training script.
    with MODEL_PATH.open("rb") as file:
        return pickle.load(file)


model_data = load_model()


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "history" not in st.session_state:
    st.session_state.history = []

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def get_category_counts():

    counts = {}

    if not DATA_DIR.exists():
        return counts

    for file in DATA_DIR.rglob("*"):

        if (
            file.is_file()
            and file.suffix.lower() in {".pdf", ".docx", ".txt"}
        ):

            category = file.parent.name

            counts[category] = counts.get(category, 0) + 1

    return counts


def get_model_comparison():

    path = REPORT_DIR / "model_comparison.csv"

    if path.exists():
        return pd.read_csv(path)

    return pd.DataFrame()


def extract_skills(text):

    skills_dictionary = {

        "Programming Languages": [
            "python", "java", "javascript",
            "c++", "c", "sql", "r", "php"
        ],

        "Web Technologies": [
            "html", "css", "react", "angular",
            "node.js", "django", "flask", "bootstrap"
        ],

        "Data Science & AI": [
            "machine learning",
            "deep learning",
            "artificial intelligence",
            "pandas", "numpy", "scikit-learn",
            "tensorflow", "pytorch",
            "data analysis", "nlp"
        ],

        "Databases": [
            "mysql", "postgresql",
            "mongodb", "oracle", "sqlite"
        ],

        "Tools & Platforms": [
            "git", "github", "docker",
            "aws", "azure", "power bi",
            "tableau", "excel", "jira"
        ]
    }

    text_lower = text.lower()

    found = {}

    for group, skills in skills_dictionary.items():

        matched = [
            skill for skill in skills
            if skill in text_lower
        ]

        if matched:
            found[group] = matched

    return found


def create_analysis_report(result):

    experience = result["experience"]

    lines = [
        "RESUME AI ANALYSIS REPORT",
        "=" * 45,
        "",
        f"Filename: {result['filename']}",
        f"Predicted Category: {result['category']}",
        f"Word Count: {result['word_count']}",
        f"Character Count: {len(result['raw_text'])}",
        "",
        "WORK EXPERIENCE",
        "=" * 45,
        f"Employment: {experience['total_experience']}",
        f"Internships: {experience['internship_experience']}",
        f"Combined: {experience['combined_experience']}",
        "",
        "EXPERIENCE DETAILS",
        "=" * 45
    ]

    if experience["experiences"]:

        for item in experience["experiences"]:

            lines.append(
                f"{item['Description']} | "
                f"{item['Start Date']} - {item['End Date']} | "
                f"{item['Type']} | {item['Duration']}"
            )

    else:

        lines.append("No date-based experience detected.")

    lines.extend([
        "",
        "DETECTED SKILLS",
        "=" * 45
    ])

    if result["skills"]:

        for group, values in result["skills"].items():

            lines.append(
                f"{group}: {', '.join(values)}"
            )

    else:

        lines.append("No matching skills detected.")

    return "\n".join(lines)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.title("📄 ResumeAI")

    st.caption("AI-Powered Resume Classification")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Resume Analyzer",
            "Model Performance",
            "Prediction History",
            "About Project"
        ]
    )

    st.divider()

    if model_data:

        st.success("ML Model Loaded")

        st.caption(
            f"Champion: {model_data['model_name']}"
        )

    else:

        st.error("Model Not Found")

        st.caption(
            "Run python train_model.py first."
        )

    st.divider()

    st.caption("Built with Python and Streamlit")


# ==================================================
# DASHBOARD
# ==================================================

if page == "Dashboard":

    st.markdown("""
    <div class="hero">
        <h1>Welcome to ResumeAI Analyzer 👋</h1>
        <p>
        Intelligent resume classification using
        Machine Learning and Natural Language Processing.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Dashboard Overview")

    category_counts = get_category_counts()
    comparison_df = get_model_comparison()

    total_resumes = sum(category_counts.values())
    total_categories = len(category_counts)
    total_models = len(comparison_df)

    best_accuracy = (
        comparison_df["Accuracy (%)"].max()
        if not comparison_df.empty
        else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Resumes", total_resumes)
    c2.metric("Job Categories", total_categories)
    c3.metric("ML Models Trained", total_models)

    c4.metric(
        "Best Model Accuracy",
        f"{best_accuracy:.2f}%"
        if total_models else "N/A"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Resume Category Distribution")

        if category_counts:

            category_df = pd.DataFrame(
                list(category_counts.items()),
                columns=["Category", "Resumes"]
            )

            fig = px.pie(
                category_df,
                names="Category",
                values="Resumes",
                hole=0.45
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info("No processed resumes found.")

    with right:

        st.subheader("Model Comparison")

        if not comparison_df.empty:

            fig = px.bar(
                comparison_df.sort_values("Accuracy (%)"),
                x="Accuracy (%)",
                y="Model",
                orientation="h",
                color="Accuracy (%)",
                text_auto=".2f"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info("Train your models to view results.")

    st.divider()

    st.subheader("Recent Resume Predictions")

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history[-5:]
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No predictions available yet.")


# ==================================================
# RESUME ANALYZER
# ==================================================

elif page == "Resume Analyzer":

    st.title("📄 Resume Analyzer")

    st.write(
        "Upload a candidate resume to identify the professional "
        "category, skills and work experience."
    )

    uploaded_file = st.file_uploader(
        "Upload Resume",
        type=["pdf", "docx", "txt"]
    )

    if uploaded_file:

        st.success(
            f"Uploaded successfully: {uploaded_file.name}"
        )

        if st.button(
            "🚀 Analyze Resume",
            type="primary",
            use_container_width=True
        ):

            if not model_data:

                st.error(
                    "Trained model not found. "
                    "Run python train_model.py first."
                )

            else:

                try:

                    with st.spinner(
                        "Extracting and analyzing resume..."
                    ):

                        raw_text = extract_text_from_upload(
                            uploaded_file
                        )

                        if not raw_text or not raw_text.strip():

                            st.error(
                                "No readable text found. "
                                "Scanned PDFs may require OCR."
                            )

                        else:

                            cleaned = clean_text(raw_text)

                            if not cleaned.strip():

                                st.warning(
                                    "No usable text found after cleaning."
                                )

                            else:

                                prediction = (
                                    model_data["pipeline"].predict(
                                        [cleaned]
                                    )[0]
                                )

                                category = (
                                    model_data["label_encoder"]
                                    .inverse_transform(
                                        [prediction]
                                    )[0]
                                )

                                # Extract skills.
                                skills = extract_skills(raw_text)

                                # Detect employment and internship experience.
                                experience = analyze_experience(
                                    raw_text
                                )

                                result = {
                                    "filename": uploaded_file.name,
                                    "category": category,
                                    "raw_text": raw_text,
                                    "cleaned_text": cleaned,
                                    "skills": skills,
                                    "experience": experience,
                                    "word_count": len(raw_text.split())
                                }

                                st.session_state.latest_result = result

                                st.session_state.history.append({
                                    "Filename": uploaded_file.name,
                                    "Predicted Category": category,
                                    "Employment Experience": (
                                        experience["total_experience"]
                                    ),
                                    "Internship Experience": (
                                        experience["internship_experience"]
                                    ),
                                    "Word Count": result["word_count"]
                                })

                except Exception as exc:

                    st.error(
                        f"Analysis failed: {exc}"
                    )

    # --------------------------------------------------
    # DISPLAY ANALYSIS RESULT
    # --------------------------------------------------

    result = st.session_state.latest_result

    if result:

        st.divider()

        st.subheader("🎯 Classification Result")

        st.success(
            f"Predicted Category: {result['category']}"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Word Count",
            result["word_count"]
        )

        c2.metric(
            "Characters",
            len(result["raw_text"])
        )

        c3.metric(
            "Detected Skill Groups",
            len(result["skills"])
        )

        # --------------------------------------------------
        # EXPERIENCE ANALYSIS
        # --------------------------------------------------

        st.divider()

        st.subheader("💼 Work Experience Analysis")

        experience = result["experience"]

        e1, e2, e3 = st.columns(3)

        e1.metric(
            "Employment Experience",
            experience["total_experience"]
        )

        e2.metric(
            "Internship Experience",
            experience["internship_experience"]
        )

        e3.metric(
            "Combined Experience",
            experience["combined_experience"]
        )

        st.caption(
            "Combined experience is the union of detected employment "
            "and internship periods. Overlapping dates are counted once."
        )

        if experience["experiences"]:

            st.subheader("Experience Timeline")

            timeline_df = pd.DataFrame(
                experience["experiences"]
            )

            st.dataframe(
                timeline_df[
                    [
                        "Description",
                        "Start Date",
                        "End Date",
                        "Type",
                        "Duration"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning(
                "No recognizable employment date ranges were found. "
                "Check whether the resume includes dates such as "
                "'Jan 2022 - Dec 2024'."
            )

        st.info(
            "Experience is estimated from date ranges and nearby "
            "internship-related keywords. Please verify the detected "
            "periods against the original resume."
        )

        # --------------------------------------------------
        # SKILL ANALYSIS
        # --------------------------------------------------

        st.divider()

        st.subheader("🧠 Extracted Skills")

        if result["skills"]:

            for group, values in result["skills"].items():

                st.markdown(f"**{group}**")

                st.write(" • ".join(values))

        else:

            st.info("No matching skills detected.")

        # --------------------------------------------------
        # RESUME TEXT
        # --------------------------------------------------

        st.divider()

        with st.expander("View Extracted Resume Text"):

            st.text_area(
                "Resume Content",
                result["raw_text"],
                height=300
            )

        # --------------------------------------------------
        # DOWNLOAD REPORT
        # --------------------------------------------------

        report = create_analysis_report(result)

        st.download_button(
            "⬇️ Download Complete Analysis Report",
            data=report,
            file_name="resume_analysis_report.txt",
            mime="text/plain",
            use_container_width=True
        )


# ==================================================
# MODEL PERFORMANCE
# ==================================================

elif page == "Model Performance":

    st.title("📊 Model Performance")

    st.write(
        "Compare machine learning models and review their performance."
    )

    comparison_df = get_model_comparison()

    if not comparison_df.empty:

        best_row = comparison_df.loc[
            comparison_df["Accuracy (%)"].idxmax()
        ]

        c1, c2 = st.columns(2)

        c1.metric(
            "Best Model",
            best_row["Model"]
        )

        c2.metric(
            "Best Accuracy",
            f"{best_row['Accuracy (%)']:.2f}%"
        )

        st.subheader("Model Accuracy Comparison")

        fig = px.bar(
            comparison_df.sort_values("Accuracy (%)"),
            x="Accuracy (%)",
            y="Model",
            orientation="h",
            color="Accuracy (%)",
            text_auto=".2f"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Model Comparison Table")

        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Model Comparison CSV",
            data=comparison_df.to_csv(index=False),
            file_name="model_comparison.csv",
            mime="text/csv"
        )

    else:

        st.info(
            "Run python train_model.py to generate model results."
        )

    st.divider()

    st.subheader("Confusion Matrix")

    confusion_path = REPORT_DIR / "confusion_matrix.png"

    if confusion_path.exists():

        st.image(
            str(confusion_path),
            use_container_width=True
        )

    else:

        st.info("Confusion matrix is not available.")

    st.subheader("Classification Report")

    report_path = REPORT_DIR / "classification_report.txt"

    if report_path.exists():

        report_text = report_path.read_text(
            encoding="utf-8"
        )

        st.code(report_text, language="text")

        st.download_button(
            "Download Classification Report",
            data=report_text,
            file_name="classification_report.txt",
            mime="text/plain"
        )

    else:

        st.info("Classification report is not available.")


# ==================================================
# PREDICTION HISTORY
# ==================================================

elif page == "Prediction History":

    st.title("🕒 Prediction History")

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.metric(
            "Total Predictions",
            len(history_df)
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Prediction History",
            data=history_df.to_csv(index=False),
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear History"):

            st.session_state.history = []

            st.rerun()

    else:

        st.info(
            "No prediction history available. "
            "Analyze a resume first."
        )


# ==================================================
# ABOUT PROJECT
# ==================================================

elif page == "About Project":

    st.title("ℹ️ About ResumeAI Analyzer")

    st.markdown("""
    ### Project Overview

    ResumeAI Analyzer is a Machine Learning-based application
    that automatically classifies resumes into professional
    job categories using Natural Language Processing.

    ### Main Features

    - Resume text extraction
    - Text preprocessing and cleaning
    - TF-IDF feature extraction
    - Eight machine learning classifiers
    - Automatic champion model selection
    - Resume category prediction
    - Technical skill keyword extraction
    - Work experience and internship detection
    - Experience timeline
    - Model performance visualization
    - Downloadable analysis reports

    ### Machine Learning Algorithms

    1. Random Forest
    2. Support Vector Machine
    3. Multinomial Naive Bayes
    4. Logistic Regression
    5. Gradient Boosting
    6. Extra Trees
    7. AdaBoost
    8. K-Nearest Neighbors

    ### Technologies Used

    - Python
    - Streamlit
    - Scikit-learn
    - Pandas
    - NLTK
    - Plotly
    - Regular Expressions

    ### Supported Resume Formats

    PDF, DOCX and TXT
    """)

    st.divider()

    st.caption(
        "ResumeAI Analyzer | Machine Learning and NLP Project"
    )
