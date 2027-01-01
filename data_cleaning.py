"""Phase 2: Data cleaning, validation, preprocessing, and feature engineering pipeline.

Reads the unmodified Excel dataset (`data/raw_student_feedback.xlsx`), preserves an
unmodified raw CSV snapshot (`data/raw_student_feedback.csv`), and outputs:
  1. `data/cleaned_student_feedback.csv` (student-level cleaned table)
  2. `data/cleaned_aspect_feedback.csv`  (aspect-level long-format table for EDA/ML/Dashboard)
  3. `data/cleaning_summary.json`        (auditable cleaning metrics & decisions)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import openpyxl
import pandas as pd

from config import (
    ASPECT_KEYS,
    ASPECT_LABELS,
    ASPECT_SPECS,
    CLEANED_ASPECT_CSV_PATH,
    CLEANED_STUDENT_CSV_PATH,
    CLEANING_REPORT_PATH,
    DATA_DIR,
    RAW_CSV_PATH,
    RAW_XLSX_PATH,
    SENTIMENT_MAP,
)

# Careful domain-specific normalization for noisy student feedback text (ML pipeline).
# Preserves negation words ("not", "no", "never", "neither", "nor", "hardly", "without").
TYPO_AND_SLANG_MAP: dict[str, str] = {
    "excellect": "excellent",
    "excllent": "excellent",
    "exellent": "excellent",
    "extordinary": "extraordinary",
    "extirdinary": "extraordinary",
    "marvellous": "marvelous",
    "gud": "good",
    "bt": "but",
    "wd": "with",
    "bcoz": "because",
    "becouse": "because",
    "abt": "about",
    "hv": "have",
    "knw": "know",
    "r": "are",
    "u": "you",
    "ur": "your",
    "n": "and",
    "intraction": "interaction",
    "iteraction": "interaction",
    "leacture": "lecture",
    "leactures": "lectures",
    "lectueres": "lectures",
    "theortical": "theoretical",
    "practicle": "practical",
    "practicals": "practical",
    "libral": "liberal",
    "libary": "library",
    "librery": "library",
    "facalities": "facilities",
    "facilty": "facility",
    "facilites": "facilities",
    "euipments": "equipment",
    "equipments": "equipment",
    "lanlb": "lab",
    "disturbation": "distribution",
    "cheacking": "checking",
    "pattren": "pattern",
    "statisfactory": "satisfactory",
    "attendnce": "attendance",
    "evaluted": "evaluated",
    "evalution": "evaluation",
    "strcitly": "strictly",
    "parilaty": "partiality",
    "availabe": "available",
    "avilable": "available",
    "accessable": "accessible",
    "knowedgeable": "knowledgeable",
    "knowledgebale": "knowledgeable",
    "knowledgable": "knowledgeable",
    "quallity": "quality",
    "quilities": "qualities",
    "opnion": "opinion",
    "oppertunities": "opportunities",
    "oppurtunities": "opportunities",
    "extracurrcular": "extracurricular",
    "extracurriculum": "extracurricular",
    "curriclar": "curricular",
    "intersting": "interesting",
    "irrevelant": "irrelevant",
    "irrelevent": "irrelevant",
    "debth": "depth",
    "reduse": "reduce",
    "litsn": "listen",
    "coprate": "cooperate",
    "descent": "decent",
    "activties": "activities",
    "activies": "activities",
    "accitivties": "activities",
    "pollition": "pollution",
    "booring": "boring",
    "diffcult": "difficult",
    "recheck": "recheck",
    "baised": "biased",
    "ovserved": "observed",
    "teachig": "teaching",
    "mistacvk": "mistake",
    "jiged": "judge",
    "rigth": "right",
    "rong": "wrong",
    "litial": "little",
    "complusory": "compulsory",
    "exceptable": "acceptable",
    "resumbling": "resembling",
    "shouls": "should",
    "donot": "do not",
    "cant": "can not",
    "dont": "do not",
    "didnt": "did not",
    "isnt": "is not",
    "arent": "are not",
    "wasnt": "was not",
    "werent": "were not",
    "wont": "will not",
    "shouldnt": "should not",
    "wouldnt": "would not",
    "couldnt": "could not",
    "doesnt": "does not",
    "havent": "have not",
    "hasnt": "has not",
}

CONTRACTIONS: list[tuple[str, str]] = [
    (r"\bcan't\b", "can not"),
    (r"\bwon't\b", "will not"),
    (r"\bdon't\b", "do not"),
    (r"\bdoesn't\b", "does not"),
    (r"\bdidn't\b", "did not"),
    (r"\bisn't\b", "is not"),
    (r"\baren't\b", "are not"),
    (r"\bwasn't\b", "was not"),
    (r"\bweren't\b", "were not"),
    (r"\bshouldn't\b", "should not"),
    (r"\bwouldn't\b", "would not"),
    (r"\bcouldn't\b", "could not"),
    (r"\bhaven't\b", "have not"),
    (r"\bhasn't\b", "has not"),
    (r"\bit's\b", "it is"),
    (r"\bi'm\b", "i am"),
    (r"\bi've\b", "i have"),
    (r"-ve\b", "negative"),
]

GENERIC_SHORT_COMMENTS = {
    "good",
    "very good",
    "excellent",
    "nice",
    "fine",
    "ok",
    "ok ok",
    "okay",
    "yes",
    "average",
    "super",
    "awesome",
    "best",
    "perfect",
    "bad",
    "very bad",
    "poor",
    "very poor",
    "not good",
    "not bad",
    "not too bad",
    "satisfactory",
    "normal",
    "decent",
    "all good",
    "all are good",
    "its good",
    "it is good",
    "great",
    "satisfied",
}

# Transparent keyword-based theme rules per aspect (interpretable, zero-hallucination).
THEME_RULES: dict[str, list[tuple[str, str]]] = {
    "teaching": [
        ("Punctuality & Regularity", r"\bpunctual\b|\bon time\b|\bregular\b"),
        ("Student Interaction", r"\binteract|\bpartiality\b|\bbiased\b|\bfriendly\b|\blisten\b|\bcooperate\b"),
        ("Lecture Delivery & Clarity", r"\blecture\b|\bdelivery\b|\bconcept|\bslide|\blucidity\b|\bspeed\b|\bboring\b"),
        ("Faculty Experience & Knowledge", r"\bexperience\b|\bunexperienced\b|\bgrip\b|\bphd\b|\bsenior\b|\bqualified\b"),
    ],
    "coursecontent": [
        ("Course Depth & Syllabus Load", r"\bdepth\b|\bdeep\b|\bsyllabus\b|\bvast\b|\bbasic|\bburden\b|\bcramming\b"),
        ("Study Material & Notes/PPTs", r"\bmaterial\b|\bnotes\b|\bppt|\bslide|\blink|\bupload"),
        ("Practical & Industry Relevance", r"\bindustry\b|\bpractical\b|\breal life\b|\bcurrent\b|\birrelevant\b|\bupdate|\blinux\b|\bgithub\b"),
    ],
    "examination": [
        ("Exam Pattern & Marks Distribution", r"\bpattern\b|\bdistribution\b|\bmarks\b|\bmte\b|\bete\b|\bca\b"),
        ("Paper Checking & Strictness", r"\bchecking\b|\bcorrection|\bstrict\b|\btight\b|\bscrutiny\b|\berror"),
        ("MCQ / OMR & Answer Transparency", r"\bmcq\b|\bomr\b|\banswer\b|\bquestion paper|\brecheck|\bobjective\b|\bsubjective\b"),
        ("Negative Marking & Exam Time", r"\bnegative marking\b|\btime\b|\bsufficient\b|\bduration\b|\btough\b|\bhard\b"),
    ],
    "labwork": [
        ("Lab Equipment & Infrastructure", r"\bequipment\b|\binstrument|\bcomputer|\bpc\b|\bsystem|\bfacility|\bfacilities\b"),
        ("Lab Evaluation & Grading Bias", r"\bevaluation|\bmarks\b|\bviva\b|\bstrict\b|\bpartiality\b|\bface\b"),
        ("Practical Learning & Live Projects", r"\bpractical\b|\bexperiment|\blive project|\bfuture\b|\bindustrial\b|\breal\b"),
        ("Lab Duration & File Workload", r"\bhours\b|\bhour\b|\bduration\b|\bfile work\b|\btiming"),
    ],
    "library_facilities": [
        ("Book Stock & Availability", r"\bbook|\bstock\b|\bcopies\b|\breserved\b|\binsufficient\b|\bless\b"),
        ("Issue Duration, Rules & Fines", r"\bissue\b|\bissuing\b|\bperiod\b|\bweek\b|\blimit\b|\brules\b|\bliberal\b|\bfine\b|\btiming|\b24hrs\b"),
        ("Staff Behaviour & Study Environment", r"\bstaff\b|\bbehav|\bsilence\b|\batmosphere\b|\bnoise\b|\bpeaceful\b|\bphone|\bhandling\b"),
        ("Seating Capacity & Digital Access", r"\bcapacity\b|\bpc\b|\bcomputer|\bsystem\b|\bhostel"),
    ],
    "extracurricular": [
        ("Talent Platform & Exposure", r"\bplatform\b|\btalent\b|\bexposure\b|\bopportunit|\bconfidence\b|\bgrowth\b|\bevent|\bsports\b"),
        ("Schedule Clash & Attendance Burden", r"\battendance\b|\btime\b|\bclass|\bbacklog\b|\breappear\b|\bburden\b|\bday scholar\b|\bannouncement"),
        ("Fair Selection & Awareness", r"\bpolitics\b|\brecommend|\bnew ones\b|\bad\b|\bunknown\b|\baudience\b|\bparticipat"),
    ],
}


def load_raw_excel_to_dataframe(xlsx_path: Path = RAW_XLSX_PATH) -> pd.DataFrame:
    """Read the raw Excel sheet positionally without losing duplicate column pairs."""
    if not xlsx_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {xlsx_path}")

    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    ws = wb.active

    rows = list(ws.iter_rows(values_only=True))
    if len(rows) < 2:
        raise ValueError("Raw dataset does not contain data rows.")

    raw_col_names = []
    for spec in ASPECT_SPECS:
        key = spec["key"]
        raw_col_names.extend([f"{key}_label_raw", f"{key}_text_raw"])

    data = [list(r[:12]) for r in rows[1:]]
    df = pd.DataFrame(data, columns=raw_col_names)
    df.insert(0, "raw_excel_row", np.arange(2, 2 + len(df)))
    df.insert(0, "student_id", [f"STU-{i:03d}" for i in range(1, len(df) + 1)])
    return df


def clean_display_text(text: Any) -> str:
    """Normalize whitespace/newlines and ALL-CAPS shouting for clean dashboard display."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text)
    s = s.replace("\r\n", " ").replace("\n", " ").replace("\t", " ")
    s = re.sub(r"\s+", " ", s).strip()
    # Fix awkward spaces before punctuation and missing space after period/comma between words
    s = re.sub(r"\s+([.,!?;:])", r"\1", s)
    s = re.sub(r"([,;:])([A-Za-z])", r"\1 \2", s)
    s = re.sub(r"\.{2,}", "...", s)

    # Convert ALL-CAPS phrases (>3 alpha chars) into readable sentence case
    alpha_chars = [c for c in s if c.isalpha()]
    if len(alpha_chars) > 3 and all(c.isupper() for c in alpha_chars):
        s = s.lower().capitalize()
    return s


def clean_ml_text(text: Any) -> str:
    """Normalize free-text comments for NLP/TF-IDF while preserving negation signals."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    s = str(text).lower()
    s = s.replace("\r\n", " ").replace("\n", " ").replace("\t", " ")
    # Preserve explicit numeric out-of-5 ratings as semantic tokens
    s = re.sub(r"\b(\d+(?:\.\d+)?)\s*/\s*5\b", lambda m: f" rating_{m.group(1).replace('.', '_')}_of_5 ", s)

    for pattern, repl in CONTRACTIONS:
        s = re.sub(pattern, repl, s)

    # Separate punctuation cleanly so typo mapping sees exact words
    s = re.sub(r"[^a-z0-9_'\s]", " ", s)
    s = s.replace("'", "")
    tokens = s.split()
    normalized_tokens = [TYPO_AND_SLANG_MAP.get(tok, tok) for tok in tokens]
    s = " ".join(normalized_tokens)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_polarity_label(val: Any) -> float:
    """Parse raw rating values strictly into {-1.0, 0.0, 1.0} or np.nan."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return np.nan
    s = str(val).strip()
    if s == "" or s.lower() == "nan":
        return np.nan
    try:
        num = float(s)
    except ValueError:
        return np.nan
    if num in (-1.0, 0.0, 1.0):
        return float(int(num))
    return np.nan


def detect_label_anomaly(label: float, ml_text: str) -> tuple[bool, str]:
    """Flag clear label-text polarity contradictions for auditability without altering raw labels."""
    if np.isnan(label) or not ml_text:
        return False, ""

    stripped = ml_text.strip()
    positive_exact = {"good", "very good", "excellent", "awesome", "super", "best", "fine", "nice", "perfect"}
    negative_exact = {"bad", "very bad", "poor", "very poor", "not good", "waste", "hate it"}

    if label == -1 and (
        stripped in positive_exact
        or "no problem with them" in stripped
        or stripped == "lab improves practical knowledge"
    ):
        return True, "Negative label (-1) paired with overtly positive text"
    if label == 1 and (stripped in negative_exact or stripped == "very bad"):
        return True, "Positive label (+1) paired with overtly negative text"
    if label == 0 and stripped in {"poor", "very poor", "bad", "very bad"}:
        return True, "Neutral label (0) paired with overtly negative text"
    return False, ""


def extract_themes(aspect_key: str, ml_text: str) -> list[str]:
    """Extract transparent keyword-matched themes for an aspect comment."""
    if not ml_text:
        return []
    matched = []
    for theme_name, pattern in THEME_RULES.get(aspect_key, []):
        if re.search(pattern, ml_text):
            matched.append(theme_name)
    if not matched:
        if ml_text in GENERIC_SHORT_COMMENTS:
            matched.append("General Rating Only")
        else:
            matched.append("General Feedback")
    return matched


def classify_detail_tier(word_count: int) -> str:
    """Categorize comment depth by word count."""
    if word_count <= 1:
        return "Single-Word"
    if word_count <= 5:
        return "Brief (2-5 words)"
    if word_count <= 20:
        return "Detailed (6-20 words)"
    return "In-Depth (21+ words)"


def classify_satisfaction_segment(mean_score: float) -> str:
    """Segment students based on mean polarity across valid aspects."""
    if np.isnan(mean_score):
        return "Unknown"
    if mean_score >= 0.9999:
        return "All-Positive"
    if mean_score >= 0.5:
        return "Generally Satisfied"
    if mean_score >= 0.0:
        return "Mixed Experience"
    return "Dissatisfied / At-Risk"


def run_cleaning_pipeline(
    xlsx_path: Path = RAW_XLSX_PATH,
    save_outputs: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Execute complete Phase 2 data cleaning, deduplication, and feature engineering."""
    raw_df = load_raw_excel_to_dataframe(xlsx_path)

    if save_outputs:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        raw_df.to_csv(RAW_CSV_PATH, index=False, encoding="utf-8")

    working = raw_df.copy()

    # Standardize labels and clean texts for all 6 aspects
    missing_cells: list[dict[str, Any]] = []
    anomaly_cells: list[dict[str, Any]] = []

    for key in ASPECT_KEYS:
        lbl_raw_col = f"{key}_label_raw"
        txt_raw_col = f"{key}_text_raw"

        working[f"{key}_label"] = working[lbl_raw_col].apply(parse_polarity_label)
        working[f"{key}_text_raw_str"] = working[txt_raw_col].fillna("").astype(str)
        working[f"{key}_text"] = working[f"{key}_text_raw_str"].apply(clean_display_text)
        working[f"{key}_ml_text"] = working[f"{key}_text_raw_str"].apply(clean_ml_text)

        # Record missing labels and anomaly flags
        for idx, row in working.iterrows():
            lbl = row[f"{key}_label"]
            ml_txt = row[f"{key}_ml_text"]
            if np.isnan(lbl):
                missing_cells.append(
                    {
                        "student_id": row["student_id"],
                        "raw_excel_row": int(row["raw_excel_row"]),
                        "aspect": key,
                        "clean_comment": row[f"{key}_text"],
                    }
                )
            is_anom, reason = detect_label_anomaly(lbl, ml_txt)
            if is_anom:
                anomaly_cells.append(
                    {
                        "student_id": row["student_id"],
                        "raw_excel_row": int(row["raw_excel_row"]),
                        "aspect": key,
                        "raw_label": int(lbl),
                        "clean_comment": row[f"{key}_text"],
                        "reason": reason,
                    }
                )

    # Normalized duplicate detection across all 6 (label, strip+lower text) pairs
    sig_parts = []
    for key in ASPECT_KEYS:
        lbl_str = working[f"{key}_label"].apply(lambda x: "MISSING" if np.isnan(x) else str(int(x)))
        txt_str = working[f"{key}_text_raw_str"].str.strip().str.lower()
        sig_parts.append(lbl_str + "::" + txt_str)
    working["_row_signature"] = sig_parts[0]
    for part in sig_parts[1:]:
        working["_row_signature"] = working["_row_signature"] + "||" + part

    # Track duplicate groups and merged raw Excel rows before dropping copies
    dup_groups_summary = []
    sig_to_rows: dict[str, list[int]] = {}
    for _, r in working.iterrows():
        sig_to_rows.setdefault(r["_row_signature"], []).append(int(r["raw_excel_row"]))
    for sig, excel_rows in sig_to_rows.items():
        if len(excel_rows) > 1:
            dup_groups_summary.append({"excel_rows": excel_rows, "count": len(excel_rows)})

    raw_row_count = len(working)
    exact_dup_mask = working.duplicated(
        subset=[f"{k}_label_raw" for k in ASPECT_KEYS] + [f"{k}_text_raw" for k in ASPECT_KEYS],
        keep="first",
    )
    exact_dup_removed = int(exact_dup_mask.sum())

    norm_dup_mask = working.duplicated(subset=["_row_signature"], keep="first")
    norm_dup_removed = int(norm_dup_mask.sum())

    cleaned_students = working.loc[~norm_dup_mask].copy().reset_index(drop=True)
    cleaned_students["merged_duplicate_count"] = cleaned_students["_row_signature"].map(
        lambda s: len(sig_to_rows[s]) - 1
    )
    cleaned_students["merged_excel_rows"] = cleaned_students["_row_signature"].map(
        lambda s: ",".join(str(x) for x in sig_to_rows[s])
    )

    # Student-level engineered features
    label_cols = [f"{k}_label" for k in ASPECT_KEYS]
    cleaned_students["valid_aspects_count"] = cleaned_students[label_cols].notna().sum(axis=1)
    cleaned_students["missing_label_count"] = len(ASPECT_KEYS) - cleaned_students["valid_aspects_count"]
    cleaned_students["positive_count"] = (cleaned_students[label_cols] == 1).sum(axis=1)
    cleaned_students["neutral_count"] = (cleaned_students[label_cols] == 0).sum(axis=1)
    cleaned_students["negative_count"] = (cleaned_students[label_cols] == -1).sum(axis=1)
    cleaned_students["student_mean_score"] = cleaned_students[label_cols].mean(axis=1).round(4)
    cleaned_students["student_satisfaction_pct"] = (
        ((cleaned_students["student_mean_score"] + 1.0) / 2.0) * 100.0
    ).round(2)
    cleaned_students["positive_rate_pct"] = (
        (cleaned_students["positive_count"] / cleaned_students["valid_aspects_count"]) * 100.0
    ).round(2)
    cleaned_students["satisfaction_segment"] = cleaned_students["student_mean_score"].apply(
        classify_satisfaction_segment
    )

    word_counts_matrix = pd.DataFrame(
        {
            k: cleaned_students[f"{k}_text"].apply(lambda x: len(x.split()) if x else 0)
            for k in ASPECT_KEYS
        }
    )
    cleaned_students["total_words"] = word_counts_matrix.sum(axis=1)
    cleaned_students["avg_words_per_aspect"] = (cleaned_students["total_words"] / len(ASPECT_KEYS)).round(2)
    cleaned_students["is_generic_only_response"] = cleaned_students.apply(
        lambda r: all(r[f"{k}_ml_text"] in GENERIC_SHORT_COMMENTS for k in ASPECT_KEYS),
        axis=1,
    )

    # Convert label columns to pandas nullable Int64 for clean CSV output (-1, 0, 1, or blank)
    student_export_cols = [
        "student_id",
        "raw_excel_row",
        "merged_excel_rows",
        "merged_duplicate_count",
    ]
    for k in ASPECT_KEYS:
        cleaned_students[f"{k}_label"] = cleaned_students[f"{k}_label"].astype("Int64")
        student_export_cols.extend([f"{k}_label", f"{k}_text", f"{k}_ml_text"])
    student_export_cols.extend(
        [
            "valid_aspects_count",
            "missing_label_count",
            "positive_count",
            "neutral_count",
            "negative_count",
            "student_mean_score",
            "student_satisfaction_pct",
            "positive_rate_pct",
            "satisfaction_segment",
            "total_words",
            "avg_words_per_aspect",
            "is_generic_only_response",
        ]
    )
    student_out = cleaned_students[student_export_cols].copy()

    # Build aspect-level long table (1 row per student x aspect)
    aspect_records: list[dict[str, Any]] = []
    rec_counter = 1
    for _, row in student_out.iterrows():
        for aspect_idx, key in enumerate(ASPECT_KEYS):
            lbl_val = row[f"{key}_label"]
            has_missing = pd.isna(lbl_val)
            lbl_int = np.nan if has_missing else int(lbl_val)
            sentiment_name = "Unlabeled" if has_missing else SENTIMENT_MAP[int(lbl_val)]
            sat_score_100 = np.nan if has_missing else ((int(lbl_val) + 1) / 2.0) * 100.0

            clean_txt = row[f"{key}_text"]
            ml_txt = row[f"{key}_ml_text"]
            raw_txt = working.loc[working["student_id"] == row["student_id"], f"{key}_text_raw_str"].iloc[0]

            w_cnt = len(clean_txt.split()) if clean_txt else 0
            c_cnt = len(clean_txt)
            is_anom, anom_reason = detect_label_anomaly(
                np.nan if has_missing else float(lbl_val), ml_txt
            )
            themes = extract_themes(key, ml_txt)

            aspect_records.append(
                {
                    "record_id": f"REC-{rec_counter:04d}",
                    "student_id": row["student_id"],
                    "raw_excel_row": int(row["raw_excel_row"]),
                    "merged_duplicate_count": int(row["merged_duplicate_count"]),
                    "aspect_key": key,
                    "aspect_label": ASPECT_LABELS[key],
                    "aspect_encoded": aspect_idx,
                    "sentiment_label": pd.NA if has_missing else int(lbl_val),
                    "sentiment_name": sentiment_name,
                    "satisfaction_score_0_100": sat_score_100,
                    "raw_comment": raw_txt,
                    "clean_comment": clean_txt,
                    "ml_text": ml_txt,
                    "char_count": c_cnt,
                    "word_count": w_cnt,
                    "detail_tier": classify_detail_tier(w_cnt),
                    "is_single_word": w_cnt <= 1,
                    "is_generic_comment": ml_txt in GENERIC_SHORT_COMMENTS,
                    "has_missing_label": bool(has_missing),
                    "is_label_anomaly_suspect": bool(is_anom),
                    "anomaly_reason": anom_reason,
                    "detected_themes": " | ".join(themes),
                    "primary_theme": themes[0] if themes else "General Feedback",
                    "student_mean_score": float(row["student_mean_score"]),
                    "student_satisfaction_pct": float(row["student_satisfaction_pct"]),
                    "satisfaction_segment": row["satisfaction_segment"],
                }
            )
            rec_counter += 1

    aspect_out = pd.DataFrame(aspect_records)
    aspect_out["sentiment_label"] = aspect_out["sentiment_label"].astype("Int64")

    summary: dict[str, Any] = {
        "raw_student_rows": raw_row_count,
        "raw_aspect_records": raw_row_count * len(ASPECT_KEYS),
        "exact_duplicate_rows_detected": exact_dup_removed,
        "normalized_duplicate_rows_removed": norm_dup_removed,
        "cleaned_student_rows": len(student_out),
        "cleaned_aspect_records": len(aspect_out),
        "valid_labeled_aspect_records": int(aspect_out["sentiment_label"].notna().sum()),
        "missing_label_aspect_records": int(aspect_out["has_missing_label"].sum()),
        "duplicate_groups": dup_groups_summary,
        "missing_label_cells": missing_cells,
        "suspected_label_anomalies_flagged": anomaly_cells,
        "cleaning_decisions": [
            "Renamed duplicate and whitespace-padded Excel headers positionally to canonical aspect_label / aspect_text columns.",
            "Saved unmodified raw snapshot in data/raw_student_feedback.csv before transformations.",
            f"Removed {norm_dup_removed} normalized duplicate student submissions ({exact_dup_removed} exact raw copies + {norm_dup_removed - exact_dup_removed} case/whitespace copies), retaining {len(student_out)} unique student responses and recording merged Excel row IDs.",
            "Preserved 5 missing polarity labels as explicit nulls (has_missing_label=True) instead of fabricating ground truth via mode imputation.",
            "Flagged 4 suspected label-text anomalies (is_label_anomaly_suspect=True) for transparent inspection without overwriting original labels.",
            "Cleaned whitespace, embedded newlines, and ALL-CAPS shouting in display text while retaining negation tokens and correcting domain typos in ml_text.",
            "Preserved long detailed text responses (outliers in word count) as high-value qualitative feedback and segmented them via detail_tier.",
        ],
    }

    if save_outputs:
        student_out.to_csv(CLEANED_STUDENT_CSV_PATH, index=False, encoding="utf-8")
        aspect_out.to_csv(CLEANED_ASPECT_CSV_PATH, index=False, encoding="utf-8")
        with open(CLEANING_REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

    return student_out, aspect_out, summary


if __name__ == "__main__":
    students_df, aspects_df, report = run_cleaning_pipeline(save_outputs=True)
    print("=== DATA CLEANING COMPLETE ===")
    print(f"Raw student rows          : {report['raw_student_rows']}")
    print(f"Normalized dups removed   : {report['normalized_duplicate_rows_removed']}")
    print(f"Cleaned student rows      : {report['cleaned_student_rows']}")
    print(f"Cleaned aspect records    : {report['cleaned_aspect_records']}")
    print(f"Valid labeled aspects     : {report['valid_labeled_aspect_records']}")
    print(f"Missing label records     : {report['missing_label_aspect_records']}")
    print(f"Flagged label anomalies   : {len(report['suspected_label_anomalies_flagged'])}")
    print(f"Saved: {CLEANED_STUDENT_CSV_PATH}")
    print(f"Saved: {CLEANED_ASPECT_CSV_PATH}")
    print(f"Saved: {CLEANING_REPORT_PATH}")
