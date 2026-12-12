"""Общий код: схема данных, признаки, сборка пайплайна. Используется Jupyter Notebook и сервисом."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
CAT = ["gender", "program"]
GENDERS = ["Female", "Male", "Non-binary"]
PROGRAMS = ["Arts & Humanities", "Business", "Computer Science", "Education",
            "Engineering", "Health Sciences", "Law", "Natural Sciences"]
RAW_NUM = ["age_at_enrollment", "international", "first_generation", "scholarship",
           "high_school_gpa", "admission_score", "attendance_pct", "study_hours_week",
           "part_time_job_hours", "lms_logins_week", "ai_tool_hours_week", "stress_index",
           "commute_km", "financial_aid_usd_k", "tuition_debt", "sem1_gpa",
           "sem1_credits_passed_pct"]
RAW_COLS = RAW_NUM[:5] + ["gender", "program"] + RAW_NUM[5:]  # порядок не важен, берём по именам


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Новые признаки; каждый считается, только если есть его исходные колонки."""
    d = df.copy()
    has = lambda *c: all(x in d.columns for x in c)
    if has("sem1_gpa", "high_school_gpa"):
        d["gpa_change"] = d["sem1_gpa"] - d["high_school_gpa"]            # динамика успеваемости школа -> вуз
    if has("part_time_job_hours", "study_hours_week"):
        d["work_to_study"] = d["part_time_job_hours"] / (d["study_hours_week"] + 1)  # баланс работа/учёба
    if has("attendance_pct", "sem1_credits_passed_pct"):
        d["engagement"] = d["attendance_pct"] * d["sem1_credits_passed_pct"] / 100   # совместная вовлечённость
    if has("commute_km"):
        d["log_commute"] = np.log1p(d["commute_km"])                      # длинный хвост
    if has("lms_logins_week"):
        d["log_lms"] = np.log1p(d["lms_logins_week"])                     # длинный хвост (до 40 входов)
    return d


ENGINEERED = ["gpa_change", "work_to_study", "engagement", "log_commute", "log_lms"]
ALL_NUM = RAW_NUM + ENGINEERED
# Итог отбора признаков (см. раздел 4 Jupyter Notebook); заполняется после эксперимента
SELECTED_NUM = ["sem1_gpa", "sem1_credits_passed_pct", "attendance_pct", "study_hours_week",
                "admission_score", "high_school_gpa", "lms_logins_week", "scholarship", "stress_index",
                "part_time_job_hours", "tuition_debt", "first_generation", "log_lms"]
SELECTED_CAT = []
SERVICE_COLS = [c for c in SELECTED_NUM if c in RAW_NUM] + [c for c in SELECTED_CAT]  # вход сервиса


class Winsorizer(BaseEstimator, TransformerMixin):
    """Обрезает числовые колонки по квантилям, найденным на train (выбросы). Одинаково для train/test."""
    def __init__(self, columns=None, lower=0.005, upper=0.995):
        self.columns, self.lower, self.upper = columns, lower, upper

    def fit(self, X, y=None):
        cols = self.columns or list(X.columns)
        self.cols_ = [c for c in cols if c in X.columns]
        self.lo_ = X[self.cols_].quantile(self.lower)
        self.hi_ = X[self.cols_].quantile(self.upper)
        return self

    def transform(self, X):
        X = X.copy()
        X[self.cols_] = X[self.cols_].clip(self.lo_, self.hi_, axis=1)
        return X


CONT = ["age_at_enrollment", "high_school_gpa", "admission_score", "attendance_pct", "study_hours_week",
        "part_time_job_hours", "lms_logins_week", "ai_tool_hours_week", "stress_index", "commute_km",
        "financial_aid_usd_k", "sem1_gpa", "sem1_credits_passed_pct"]


def build_preprocessor(num=None, cat=None) -> ColumnTransformer:
    num = SELECTED_NUM if num is None else num
    cat = SELECTED_CAT if cat is None else cat
    parts = [("num", StandardScaler(), list(num))]
    if cat:
        parts.append(("cat", OneHotEncoder(categories=[{"gender": GENDERS, "program": PROGRAMS}[c] for c in cat],
                                           handle_unknown="ignore"), list(cat)))
    return ColumnTransformer(parts)


def build_final_model(C: float = 1.0, num=None, cat=None, clip=True) -> Pipeline:
    steps = []
    if clip:
        steps.append(("clip", Winsorizer(columns=CONT)))   # выбросы: обрезка по 0.5/99.5 перцентилям train
    steps += [("fe", FunctionTransformer(add_features)),
              ("prep", build_preprocessor(num, cat)),
              ("clf", LogisticRegression(C=C, max_iter=3000, random_state=SEED))]
    return Pipeline(steps)


def build_baseline() -> Pipeline:
    """Базовая модель: логрегрессия на исходных признаках без инженерии."""
    prep = ColumnTransformer([
        ("num", StandardScaler(), RAW_NUM),
        ("cat", OneHotEncoder(categories=[GENDERS, PROGRAMS], handle_unknown="ignore"), CAT),
    ])
    return make_pipeline(prep, LogisticRegression(max_iter=3000, random_state=SEED))
