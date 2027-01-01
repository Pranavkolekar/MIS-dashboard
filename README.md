# Student Feedback Analytics & Intelligence System

An end-to-end **Data Engineering, Exploratory Analytics, Machine Learning, and Interactive Streamlit Dashboard** platform built in Python to analyze multi-aspect university student feedback.

---

## 1. Project Overview & Dataset Scope

The platform analyzes `data/raw_student_feedback.xlsx` (sheet `finalDataset0.2`), which contains **185 student survey submissions** across **6 university feedback pillars**, each recorded as a `(polarity_label, open_ended_comment)` pair:

1. **Teaching** (`teaching`) — lecture delivery, punctuality, faculty interaction
2. **Course Content** (`coursecontent`) — syllabus depth, practical relevance, study materials
3. **Examination** (`examination`) — exam pattern, marks distribution, OMR/MCQ transparency, paper checking
4. **Lab Work** (`labwork`) — practical sessions, equipment, lab duration, grading
5. **Library Facilities** (`library_facilities`) — book stock, loan duration, study rules, digital PCs
6. **Extracurricular** (`extracurricular`) — campus events, sports, attendance clash, participation

### Dataset Fidelity Note
The source survey records these 6 aspect pillars **without** Faculty Name, Subject Name, Department, Semester, Academic Year, or Date columns. Accordingly, all analytics, ML pipelines, and the 6 Streamlit dashboard pages are structured around the **verified 6-aspect schema** rather than fabricating missing metadata.

---

## 2. Project Architecture

```text
StudentFeedbackAnalytics/
├── app.py                              # Platform home & pipeline summary
├── config.py                           # Paths, aspect definitions & warm theme constants
├── data_cleaning.py                    # Phase 2: Data cleaning & feature engineering
├── eda_analysis.py                     # Phase 3: EDA metrics & static/interactive charts
├── train_models.py                     # Phase 4: Leakage-safe model training & evaluation
├── requirements.txt
├── .streamlit/config.toml              # Native Streamlit warm beige/brown configuration
├── assets/style.css                    # Editorial UI styling, KPI cards & hover effects
├── data/
│   ├── raw_student_feedback.xlsx       # Unmodified source Excel dataset
│   ├── raw_student_feedback.csv        # Unmodified raw CSV export
│   ├── cleaned_student_feedback.csv    # Deduplicated student-level dataset (171 rows)
│   ├── cleaned_aspect_feedback.csv     # Long-format aspect dataset (1,026 rows)
│   └── cleaning_summary.json           # Auditable cleaning log
├── ml/
│   ├── preprocessing.py                # Shared NLP normalization & leakage-safe splits
│   ├── evaluation.py                   # Metrics computation & evaluation plots
│   ├── predict.py                      # Unified Joblib inference & missing-label scoring
│   └── saved_models/                   # Pre-trained Joblib models & report JSON
├── outputs/
│   ├── eda_summary.json
│   ├── charts/                         # Saved Matplotlib PNG & Plotly HTML EDA charts
│   └── model_evaluation/               # Model comparison plots & confusion matrices
├── pages/
│   ├── 01_Executive_Overview.py
│   ├── 02_Teaching_and_Course_Content.py
│   ├── 03_Exams_Labs_and_Campus.py
│   ├── 04_Cross_Aspect_Comparison.py
│   ├── 05_Predictive_and_Sentiment_Analytics.py
│   ├── 06_Feedback_Explorer.py
│   └── 07_Story_Slideshow.py
├── utils/
│   ├── data_loader.py                  # Cached CSV & Joblib resource loaders
│   ├── charts.py                       # Reusable themed Plotly charts
│   ├── filter_navbar.py                # Unified Top Navbar & synchronized multi-filter bar
│   └── page_helpers.py                 # Sidebar branding, KPI cards, quote cards
└── tests/
    ├── test_pipeline.py                # Data cleaning, EDA & ML pipeline tests
    ├── test_filter_navbar.py           # Filter controls, checkboxes, reset & cross-page sync tests
    └── test_streamlit_pages.py         # AppTest rendering & Story Slideshow tests
```

---

## 3. Setup & Execution Instructions

### Step 1: Create and activate virtual environment (if not already created)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### Step 2: Run the offline pipeline (Phase 2 -> Phase 3 -> Phase 4)
```powershell
python data_cleaning.py
python eda_analysis.py
python train_models.py
```

### Step 3: Run automated verification tests
```powershell
pytest -v
```

### Step 4: Launch the Streamlit Dashboard
```powershell
streamlit run app.py
```
Models are loaded once from `ml/saved_models/` via `@st.cache_resource` and are never retrained on page refresh.
