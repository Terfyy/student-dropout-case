"""Прототип сервиса: проверяет ввод и возвращает класс риска прекращения обучения.
Запуск: uvicorn app:app --port 8000   (форма: http://localhost:8000/, документация API: /docs)
"""
import io
from collections import Counter
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

import dropout_model as dm  # нужен для распаковки пайплайна (add_features)

bundle = joblib.load(Path(__file__).parent / "models" / "dropout_model.joblib")
MODEL, THR, COLUMNS = bundle["model"], bundle["threshold"], bundle["columns"]
LOW_THR = 0.25  # ниже - «низкий» уровень; от LOW_THR до порога модели THR - «средний»; от THR - «высокий»
LEVELS = {"low": "низкий риск", "medium": "средний риск", "high": "высокий риск"}

DESCRIPTION = """
Сервис оценивает риск прекращения обучения по данным на конец первого семестра.
Данные синтетические; прогноз нельзя использовать для решений об отчислении реальных студентов.

* `POST /predict` - прогноз для одного студента (JSON с 12 признаками).
* `POST /predict_csv` - прогноз для файла CSV со многими студентами и сводка по группе.
* `GET /template.csv` - шаблон CSV-файла.

Ответ содержит класс риска (`1` - группа риска), уровень риска (низкий, средний, высокий), вероятность отсева,
факторы, которые повысили или снизили оценку, и меры поддержки под эти факторы.
Класс определяется сравнением вероятности с порогом, выбранным при обучении модели;
уровень «средний» - вероятность между 25 % и порогом (студент не в группе риска, но за ним стоит понаблюдать).
"""
TAGS = [
    {"name": "Прогноз", "description": "Оценка риска для одного студента или для файла со студентами."},
    {"name": "Сервис", "description": "Вспомогательные адреса."},
]
app = FastAPI(title="Риск прекращения обучения", description=DESCRIPTION, version="1.0",
              openapi_tags=TAGS, docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")


# Поля, единицы измерения и подписи (используются в валидации, форме и ответе)
UNITS = {
    "sem1_gpa": ("Средний балл 1-го семестра", "балл GPA, 0–4"),
    "sem1_credits_passed_pct": ("Сдано кредитов 1-го семестра", "%"),
    "attendance_pct": ("Посещаемость", "%"),
    "study_hours_week": ("Самостоятельная учёба", "ч/неделю"),
    "admission_score": ("Балл вступительного испытания", "баллов, 0–100"),
    "high_school_gpa": ("Школьный балл", "балл GPA, 0–4"),
    "lms_logins_week": ("Входы в систему обучения", "раз/неделю"),
    "scholarship": ("Стипендия", "0 — нет, 1 — да"),
    "stress_index": ("Индекс стресса", "шкала 1–10"),
    "part_time_job_hours": ("Оплачиваемая работа", "ч/неделю"),
    "tuition_debt": ("Просрочка оплаты обучения", "0 — нет, 1 — да"),
    "first_generation": ("Первый в семье студент", "0 — нет, 1 — да"),
}


class Student(BaseModel):
    """Признаки студента на конец первого семестра."""
    model_config = {"json_schema_extra": {"example": {
        "sem1_gpa": 2.7, "sem1_credits_passed_pct": 80, "attendance_pct": 80, "study_hours_week": 10,
        "admission_score": 70, "high_school_gpa": 3.0, "lms_logins_week": 5, "scholarship": 0,
        "stress_index": 5, "part_time_job_hours": 8, "tuition_debt": 0, "first_generation": 0}}}

    sem1_gpa: float = Field(ge=0, le=4, title="Средний балл 1-го семестра", description="Единицы: GPA, от 0 до 4")
    sem1_credits_passed_pct: float = Field(ge=0, le=100, title="Сдано кредитов", description="Единицы: %, от 0 до 100")
    attendance_pct: float = Field(ge=0, le=100, title="Посещаемость", description="Единицы: %, от 0 до 100")
    study_hours_week: float = Field(ge=0, le=100, title="Самостоятельная учёба", description="Единицы: часов в неделю")
    admission_score: float = Field(ge=0, le=100, title="Балл вступительного испытания", description="Единицы: баллы, от 0 до 100")
    high_school_gpa: float = Field(ge=0, le=4, title="Школьный балл", description="Единицы: GPA, от 0 до 4")
    lms_logins_week: float = Field(ge=0, le=200, title="Входы в систему обучения", description="Единицы: раз в неделю")
    scholarship: Literal[0, 1] = Field(title="Стипендия", description="0 - нет, 1 - да")
    stress_index: float = Field(ge=1, le=10, title="Индекс стресса", description="Шкала от 1 до 10")
    part_time_job_hours: float = Field(ge=0, le=100, title="Оплачиваемая работа", description="Единицы: часов в неделю")
    tuition_debt: Literal[0, 1] = Field(title="Просрочка оплаты обучения", description="0 - нет, 1 - да")
    first_generation: Literal[0, 1] = Field(title="Первый в семье студент", description="0 - нет, 1 - да")


class Factor(BaseModel):
    """Вклад одного признака в оценку риска относительно среднего студента."""
    key: str = Field(description="Имя признака")
    label: str = Field(description="Название признака")
    value: str = Field(description="Введённое значение с единицами измерения")
    phrase: str = Field(description="Что именно наблюдается (например, «низкая посещаемость»)")
    effect: Literal["повышает риск", "снижает риск"]
    weight: float = Field(description="Вклад в логит вероятности: больше нуля - повышает риск, меньше - снижает")


class Measure(BaseModel):
    """Мера поддержки и причина, по которой она предложена."""
    measure: str
    reason: str = Field(description="Факторы, из-за которых предложена мера")


class Prediction(BaseModel):
    """Результат оценки риска для одного студента."""
    risk_class: Literal[0, 1] = Field(description="1 - группа риска, 0 - риск не выявлен")
    risk_label: str = Field(description="Текстовая метка класса")
    risk_level: Literal["low", "medium", "high"] = Field(description="Уровень риска: low < 25 % <= medium < порог <= high")
    risk_level_label: str = Field(description="Уровень риска словами")
    probability: float = Field(description="Вероятность отсева, от 0 до 1")
    probability_pct: str = Field(description="Вероятность отсева в процентах")
    threshold: float = Field(description="Порог классификации (от 0 до 1)")
    threshold_pct: str = Field(description="Порог классификации в процентах")
    inputs: dict[str, str] = Field(description="Введённые значения с единицами измерения")
    factors: list[Factor] = Field(description="Главные факторы: до 3 повышающих и до 2 снижающих риск")
    support_suggestions: list[str] = Field(description="Рекомендации по поддержке (для высокого и среднего уровня)")
    support_plan: list[Measure] = Field(description="Те же меры с указанием причин, самые важные первыми")


CSV_EXAMPLE = ("id,sem1_gpa,sem1_credits_passed_pct,attendance_pct,study_hours_week,admission_score,high_school_gpa,"
               "lms_logins_week,scholarship,stress_index,part_time_job_hours,tuition_debt,first_generation\n"
               "S001,2.7,80,80,10,70,3.0,5,0,5,8,0,0\n"
               "S002,1.2,40,55,3,70,3.0,5,0,5,8,0,0\n")


# ---------- объяснение прогноза и меры поддержки ----------
# Модель линейная: логит = b0 + sum(w_i * x_i'), где x_i' - стандартизованный признак. Вклад признака в оценку
# относительно «среднего студента» равен w_i * x_i'. Больше нуля - повышает риск, меньше - снижает.
KEYS = list(UNITS)
assert len(MODEL[-1].coef_[0]) == len(dm.SELECTED_NUM), "модель не соответствует списку признаков"
MIN_WEIGHT = 0.05      # вклады слабее этого не показываем
MEASURE_MIN = 0.30     # мера предлагается, если суммарный вклад связанных с ней факторов не меньше этого значения
MEASURE_SHARE = 0.15   # ... и не меньше этой доли всего повышающего риск вклада (иначе слабые факторы тянут все меры)

# Фраза для значения ниже среднего и выше среднего (для 0/1 признаков: нет и да)
PHRASES = {
    "sem1_gpa": ("низкий средний балл 1-го семестра", "высокий средний балл 1-го семестра"),
    "sem1_credits_passed_pct": ("малая доля сданных кредитов", "большая доля сданных кредитов"),
    "attendance_pct": ("низкая посещаемость", "высокая посещаемость"),
    "study_hours_week": ("мало самостоятельной учёбы", "много самостоятельной учёбы"),
    "admission_score": ("невысокий вступительный балл", "высокий вступительный балл"),
    "high_school_gpa": ("невысокий школьный балл", "высокий школьный балл"),
    "lms_logins_week": ("редкие входы в систему обучения", "частые входы в систему обучения"),
    "scholarship": ("нет стипендии", "есть стипендия"),
    "stress_index": ("невысокий стресс", "высокий стресс"),
    "part_time_job_hours": ("небольшая занятость", "высокая занятость"),
    "tuition_debt": ("нет просрочки оплаты", "просрочка оплаты обучения"),
    "first_generation": ("не первый в семье студент", "первый в семье студент"),
}
# Три меры поддержки и признаки, которые к ним ведут
MEASURES = [
    ("Академическое наставничество: тьютор и план пересдач до второго семестра",
     ["sem1_gpa", "sem1_credits_passed_pct", "admission_score", "high_school_gpa", "first_generation"]),
    ("Куратор: работа с посещаемостью и режимом самостоятельной учёбы",
     ["attendance_pct", "study_hours_week", "lms_logins_week"]),
    ("Снижение нагрузки: гибкий график, финансовая консультация, психологическая служба",
     ["part_time_job_hours", "stress_index", "tuition_debt", "scholarship"]),
]
MEASURE_OF = {k: i for i, (_, ks) in enumerate(MEASURES) for k in ks}


def contributions(df: pd.DataFrame):
    """Вклады признаков в логит и стандартизованные значения: два массива (строк, 12), столбцы в порядке UNITS.
    log_lms складывается с lms_logins_week: для пользователя это один признак."""
    z = np.asarray(MODEL[:-1].transform(df[COLUMNS]))
    contrib = z * MODEL[-1].coef_[0]
    C, S = np.zeros((len(df), len(KEYS))), np.zeros((len(df), len(KEYS)))
    for j, name in enumerate(dm.SELECTED_NUM):
        k = KEYS.index("lms_logins_week" if name == "log_lms" else name)
        C[:, k] += contrib[:, j]
        if name in KEYS:
            S[:, k] = z[:, j]
    return C, S


SHORT_UNITS = {"sem1_gpa": "GPA", "sem1_credits_passed_pct": "%", "attendance_pct": "%", "study_hours_week": "ч/нед.",
               "admission_score": "баллов", "high_school_gpa": "GPA", "lms_logins_week": "раз/нед.",
               "stress_index": "из 10", "part_time_job_hours": "ч/нед."}


def show_value(key: str, v) -> str:
    """Значение для вывода: 0/1 словами, числа без лишних нулей и с короткой единицей."""
    if key in BINARY:
        return "да" if v else "нет"
    return f"{v:g} {SHORT_UNITS[key]}"


def phrase(key: str, scaled: float) -> str:
    return PHRASES[key][1] if scaled > 0 else PHRASES[key][0]


def measure_scores(c: np.ndarray) -> np.ndarray:
    """Суммарный вклад повышающих риск факторов по каждой из трёх мер; c - вклады одной строки."""
    out = np.zeros(len(MEASURES))
    for k, key in enumerate(KEYS):
        if c[k] > 0:
            out[MEASURE_OF[key]] += c[k]
    return out


def pick_measures(c: np.ndarray, level: str) -> list[int]:
    """Номера мер для студента, самые важные первыми. Для низкого уровня мер нет."""
    if level == "low":
        return []
    scores = measure_scores(c)
    picked = [int(m) for m in np.argsort(-scores) if scores[m] >= MEASURE_MIN and scores[m] >= MEASURE_SHARE * scores.sum()]
    if not picked and level == "high":
        picked = [int(np.argmax(scores))]              # высокий риск без явного лидера - предлагаем главную меру
    return picked


def explain(values: dict, c: np.ndarray, s: np.ndarray, level: str):
    """Факторы (до 3 повышающих и до 2 снижающих риск) и план мер поддержки для одного студента."""
    order = np.argsort(-c)
    pos = [k for k in order if c[k] >= MIN_WEIGHT][:3]
    neg = [k for k in order[::-1] if c[k] <= -MIN_WEIGHT][:2]
    factors = [{"key": KEYS[k], "label": UNITS[KEYS[k]][0], "value": show_value(KEYS[k], values[KEYS[k]]),
                "phrase": phrase(KEYS[k], s[k]), "effect": "повышает риск" if c[k] > 0 else "снижает риск",
                "weight": round(float(c[k]), 3)} for k in pos + neg]
    plan = []
    for m in pick_measures(c, level):
        why = [phrase(KEYS[k], s[k]) for k in order if c[k] >= MIN_WEIGHT and MEASURE_OF[KEYS[k]] == m][:2]
        plan.append({"measure": MEASURES[m][0], "reason": ", ".join(why) if why else "суммарный риск"})
    return factors, plan


def level_of(p: float) -> str:
    return "high" if p >= THR else ("medium" if p >= LOW_THR else "low")


@app.post("/predict", response_model=Prediction, tags=["Прогноз"], summary="Прогноз для одного студента",
          description="Принимает 12 признаков (единицы измерения указаны в описании полей), проверяет значения и "
                      "возвращает класс риска, уровень риска (низкий, средний, высокий), вероятность отсева, "
                      "главные факторы и меры поддержки под них. "
                      "При недопустимых значениях возвращается ошибка 422 с указанием поля.")
def predict(s: Student):
    values = s.model_dump()
    row = pd.DataFrame([values])[COLUMNS]
    p = float(MODEL.predict_proba(row)[0, 1])
    risk, level = int(p >= THR), level_of(p)
    C, S = contributions(row)
    factors, plan = explain(values, C[0], S[0], level)
    return {"risk_class": risk, "risk_label": "группа риска" if risk else "риск не выявлен",
            "risk_level": level, "risk_level_label": LEVELS[level],
            "probability": round(p, 4), "probability_pct": f"{p * 100:.1f} %",
            "threshold": round(THR, 2), "threshold_pct": f"{THR * 100:.0f} %",
            "inputs": {UNITS[k][0]: f"{v} ({UNITS[k][1]})" for k, v in values.items()},
            "factors": factors, "support_suggestions": [m["measure"] for m in plan], "support_plan": plan}


@app.get("/health", tags=["Сервис"], summary="Проверка работы сервиса")
def health():
    return {"status": "ok"}


DEFAULTS = {"sem1_gpa": 2.7, "sem1_credits_passed_pct": 80, "attendance_pct": 80, "study_hours_week": 10,
            "admission_score": 70, "high_school_gpa": 3.0, "lms_logins_week": 5, "scholarship": 0,
            "stress_index": 5, "part_time_job_hours": 8, "tuition_debt": 0, "first_generation": 0}
BINARY = ("scholarship", "tuition_debt", "first_generation")
MAX_ROWS, MAX_BYTES = 20000, 5_000_000
CATS_DIR = Path(__file__).parent / "static" / "cats"


# ---------- загрузка CSV со многими студентами ----------
@app.get("/template.csv", tags=["Прогноз"], summary="Шаблон CSV-файла",
         description="Возвращает пример файла со всеми нужными колонками и двумя строками.",
         response_class=PlainTextResponse)
def template():
    cols = ["id"] + list(DEFAULTS)
    rows = [",".join(["S001"] + [str(v) for v in DEFAULTS.values()]),
            ",".join(["S002"] + [str(v) for v in {**DEFAULTS, "sem1_gpa": 1.2, "attendance_pct": 55,
                                                  "study_hours_week": 3, "sem1_credits_passed_pct": 40}.values()])]
    return PlainTextResponse("\n".join([",".join(cols)] + rows) + "\n", media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=students_template.csv"})


@app.post("/predict_csv", tags=["Прогноз"], summary="Прогноз для файла CSV",
          description="Тело запроса - текст CSV (`Content-Type: text/csv`). Обязательны 12 колонок признаков; `id` "
                      "необязателен, лишние колонки игнорируются, разделитель - запятая или точка с запятой. "
                      "Строки с недопустимыми значениями не попадают в прогноз и перечисляются в поле `errors`. "
                      "Ограничения: до 20 000 строк и 5 МБ.",
          openapi_extra={"requestBody": {"required": True, "content": {"text/csv": {
              "schema": {"type": "string"}, "example": CSV_EXAMPLE}}}})
async def predict_csv(request: Request):
    """Принимает текст CSV (колонки как в шаблоне; лишние колонки игнорируются), возвращает прогноз по каждой строке."""
    raw = await request.body()
    if len(raw) > MAX_BYTES:
        return JSONResponse({"error": "Файл больше 5 МБ"}, status_code=413)
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1251", errors="replace")
    try:
        df = pd.read_csv(io.StringIO(text), sep=None, engine="python")  # запятая или точка с запятой
    except Exception:
        return JSONResponse({"error": "Не удалось прочитать файл как CSV"}, status_code=400)
    df.columns = [str(c).strip() for c in df.columns]
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        return JSONResponse({"error": "В файле нет колонок: " + ", ".join(missing)}, status_code=400)
    if len(df) == 0:
        return JSONResponse({"error": "В файле нет строк с данными"}, status_code=400)
    if len(df) > MAX_ROWS:
        return JSONResponse({"error": f"Слишком много строк (максимум {MAX_ROWS})"}, status_code=413)

    id_col = next((c for c in ("id", "student_id") if c in df.columns), None)
    ids = df[id_col].astype(str).tolist() if id_col else [str(i + 1) for i in range(len(df))]
    ok, errors = [], []
    for i, rec in enumerate(df[COLUMNS].to_dict("records")):
        try:
            Student(**rec)
            ok.append(i)
        except ValidationError as e:
            problems = "; ".join(f"{UNITS[x['loc'][0]][0]}: {x['msg']}" for x in e.errors() if x["loc"])
            errors.append({"row": i + 2, "id": ids[i], "problem": problems})  # +2: заголовок и нумерация с 1
    rows, summary = [], None
    if ok:
        sub = df.loc[ok, COLUMNS]
        proba = MODEL.predict_proba(sub)[:, 1]
        C, S = contributions(sub)
        high_main, measure_n, levels = Counter(), [0] * len(MEASURES), Counter({"low": 0, "medium": 0, "high": 0})
        for n, (i, p) in enumerate(zip(ok, proba)):
            level = level_of(float(p))
            levels[level] += 1
            top = int(np.argmax(C[n]))
            main = phrase(KEYS[top], S[n, top]) if C[n, top] >= MIN_WEIGHT else ""
            rows.append({"id": ids[i], "probability": round(float(p), 4), "risk_class": int(p >= THR),
                         "risk_level": level, "main_factor": main})
            if level == "high":
                high_main[main or "нет выраженного фактора"] += 1
                for m in pick_measures(C[n], level):
                    measure_n[m] += 1
        hist = np.histogram(proba, bins=10, range=(0, 1))[0].tolist()
        summary = {"levels": dict(levels), "mean_probability": round(float(proba.mean()), 4), "histogram": hist,
                   "low_threshold": LOW_THR,
                   "top_factors": [{"factor": f, "count": c} for f, c in high_main.most_common(5)],
                   "measures": [{"measure": MEASURES[m][0], "count": measure_n[m]} for m in range(len(MEASURES))]}
    return {"total": len(df), "valid": len(ok), "risk_count": sum(r["risk_class"] for r in rows),
            "threshold": round(THR, 2), "errors": errors[:100], "errors_total": len(errors), "rows": rows,
            "summary": summary}


# ---------- документация API ----------
DOCS_CSS = """<link href="https://fonts.googleapis.com/css2?family=Unbounded:wght@500;700&family=Manrope:wght@400;600&display=swap" rel="stylesheet">
<style>
body{background:#f6f5f1;font-family:Manrope,system-ui,sans-serif}
.swagger-ui,.swagger-ui .opblock .opblock-summary-description,.swagger-ui .opblock-description-wrapper p,.swagger-ui table thead tr td,
.swagger-ui table thead tr th,.swagger-ui .parameter__name,.swagger-ui .response-col_description,.swagger-ui .tab li{font-family:Manrope,system-ui,sans-serif!important;color:#141414}
.swagger-ui .info .title{font-family:Unbounded,sans-serif;text-transform:uppercase;font-size:34px;padding:14px 0;border-top:2px solid #141414;border-bottom:2px solid #141414}
.swagger-ui .info .title small{display:none}
.swagger-ui .info{margin:40px 0 24px}
.swagger-ui .opblock-tag{font-family:Unbounded,sans-serif;font-size:20px;border-bottom:1px solid #141414}
.swagger-ui .opblock{border:1px solid #141414;border-radius:24px;box-shadow:none;background:#fff;overflow:hidden}
.swagger-ui .opblock.opblock-post{background:#fff8d6}
.swagger-ui .opblock .opblock-summary{border:0}
.swagger-ui .opblock .opblock-summary-method{background:#141414;border-radius:999px;min-width:76px}
.swagger-ui .opblock.opblock-post .opblock-summary-method{background:#141414}
.swagger-ui .btn{border-radius:999px;box-shadow:none;border:1px solid #141414;font-family:Manrope,sans-serif;font-weight:600}
.swagger-ui .btn.execute{background:#141414;border-color:#141414;color:#fff}
.swagger-ui .btn.execute:hover{background:#ffd21f;color:#141414}
.swagger-ui select,.swagger-ui input[type=text]{border-radius:18px;border:1px solid #141414}
.swagger-ui section.models{border:1px solid #141414;border-radius:24px}
.swagger-ui .scheme-container{background:transparent;box-shadow:none;padding:0}
</style>"""


@app.get("/docs", include_in_schema=False)
def docs():
    page = get_swagger_ui_html(openapi_url="/openapi.json", title="Риск прекращения обучения - API",
                               swagger_ui_parameters={"docExpansion": "list", "defaultModelsExpandDepth": 0,
                                                      "displayRequestDuration": True, "tryItOutEnabled": True})
    return HTMLResponse(page.body.decode().replace("</head>", DOCS_CSS + "</head>"))


# ---------- страница ----------
PAGE = r"""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Риск прекращения обучения</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Unbounded:wght@500;700&family=Manrope:wght@400;600&display=swap" rel="stylesheet">
<style>
:root{--bg:#f6f5f1;--ink:#141414;--mute:#6b6a66;--acc:#ffd21f;--line:#141414;color-scheme:light}
*{box-sizing:border-box}
body{margin:0;background:var(--bg) url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='160' height='160'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.8' numOctaves='2' stitchTiles='stitch'/%3E%3CfeColorMatrix values='0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 .06 0'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)'/%3E%3C/svg%3E");color:var(--ink);font:15px/1.45 Manrope,system-ui,sans-serif}
.wrap{max-width:1360px;margin:0 auto;padding:20px 20px 56px;display:grid;grid-template-columns:230px minmax(0,840px) 230px;gap:28px;justify-content:center;align-items:start}
.side{display:flex;flex-direction:column;gap:18px;margin-top:20px}
.side img{width:100%;height:auto;display:block;border:2px solid var(--line);border-radius:28px}
.main{min-width:0}
@media(max-width:1180px){.wrap{grid-template-columns:1fr;max-width:880px}.side{flex-direction:row;flex-wrap:wrap;justify-content:center;margin:0}.side img{width:auto;height:clamp(90px,22vw,170px)}.side.l{order:1}.side.r{order:2}.main{order:3}}
.hero{margin:20px 0 28px;text-align:center}
.team{text-align:center;font:700 clamp(16px,3.5vw,22px) Unbounded,sans-serif;margin:8px 0 26px}
h1{font:700 clamp(28px,6vw,54px)/1.05 Unbounded,sans-serif;text-transform:uppercase;margin:0;padding:18px 0;border-top:2px solid var(--line);border-bottom:2px solid var(--line)}
.sub{margin:16px 0 0;color:var(--mute)}
h2{font:500 22px Unbounded,sans-serif;margin:0 0 18px;text-align:center}
.tabs{display:flex;justify-content:center;gap:10px;margin:0 0 28px;flex-wrap:wrap}
.tab{font:600 14px Manrope,sans-serif;padding:10px 22px;border:1px solid var(--line);border-radius:999px;background:transparent;color:var(--ink);cursor:pointer}
.tab.on{background:var(--ink);color:#fff}
.tab:not(.on):hover{background:var(--acc)}
section.pane[hidden]{display:none}
form{display:grid;grid-template-columns:1fr 1fr;gap:12px 20px}
@media(max-width:640px){form{grid-template-columns:1fr}}
label{display:flex;flex-direction:column;gap:6px;font-weight:600}
label .u{font-weight:400;font-size:12px;color:var(--mute)}
input,select{font:inherit;padding:10px 16px;border:1px solid var(--line);border-radius:999px;background:#fff;color:var(--ink);width:100%}
input:focus,select:focus{outline:3px solid var(--acc);outline-offset:1px}
.btn{font:600 15px Manrope,sans-serif;padding:14px 36px;border:0;border-radius:999px;background:var(--ink);color:#fff;cursor:pointer;display:inline-block;text-decoration:none}
.btn:hover{background:var(--acc);color:var(--ink)}
.btn.ghost{background:transparent;color:var(--ink);border:1px solid var(--line)}
.btn.ghost:hover{background:var(--acc)}
form .btn{grid-column:1/-1;justify-self:center;margin-top:12px}
#r,#br{margin-top:28px;border:2px solid var(--line);border-radius:28px;padding:24px;background:#fff}
#r.high{background:var(--acc)}
#r.medium{background:#fff3b8}
.big{font:700 clamp(22px,4vw,34px) Unbounded,sans-serif;text-transform:uppercase;margin-top:10px}
.meta{margin:6px 0 14px}
.lvl{font:700 12px Unbounded,sans-serif;text-transform:uppercase;border:2px solid var(--line);border-radius:999px;padding:6px 16px;display:inline-block;transform:rotate(-2deg);background:#fff}
#r.high .lvl{background:var(--ink);color:var(--acc)}
h3{font:500 15px Unbounded,sans-serif;margin:26px 0 10px;padding-top:14px;border-top:1px solid var(--line)}
.fac{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr);gap:6px 16px;align-items:center;padding:7px 0;border-bottom:1px solid rgba(20,20,20,.15)}
.fac small,.plan small{display:block;color:var(--mute);font-size:12px}
.bar{height:12px;border:1px solid var(--line);border-radius:999px;background:#fff;overflow:hidden;margin-bottom:3px}
.bar i{display:block;height:100%;background:var(--ink)}
.bar.dn i{background:var(--acc)}
.plan{list-style:none;padding:0;margin:0;display:flex;flex-direction:column;gap:10px}
.plan li{border:1px solid var(--line);border-radius:22px;padding:10px 18px;background:#fff}
.plan li:nth-child(odd){transform:rotate(-.6deg)}
.plan li:nth-child(even){transform:rotate(.5deg)}
.hist{display:flex;align-items:flex-end;gap:4px;height:110px;margin:8px 0 4px;border-bottom:1px solid var(--line)}
.hist div{flex:1;background:var(--ink);min-height:2px;border-radius:6px 6px 0 0}
.hist div.hi{background:var(--acc);border:1px solid var(--line)}
.axis{display:flex;justify-content:space-between;font-size:12px;color:var(--mute)}
.cols2{display:grid;grid-template-columns:1fr 1fr;gap:0 28px}
@media(max-width:640px){.cols2{grid-template-columns:1fr}}
.cnt{display:flex;justify-content:space-between;gap:12px;padding:6px 0;border-bottom:1px solid rgba(20,20,20,.15)}
.cnt b{white-space:nowrap}
.tools{display:flex;gap:10px;flex-wrap:wrap;margin-top:16px}
.note{margin:40px auto 0;text-align:center;font-size:12px;color:var(--mute);max-width:560px;border-top:1px solid var(--line);padding-top:12px}
.drop{border:2px dashed var(--line);border-radius:28px;padding:34px 20px;text-align:center;background:#fff}
.drop.over{background:var(--acc)}
.drop p{margin:0 0 14px}
.drop small{color:var(--mute);display:block;margin-top:14px}
.drop a{color:var(--ink)}
.row{display:flex;gap:10px;justify-content:center;flex-wrap:wrap;margin-top:6px}
.pills{display:flex;gap:8px;flex-wrap:wrap;margin:0 0 16px}
.pill{border:1px solid var(--line);border-radius:999px;padding:4px 14px;background:#fff;font-weight:600}
.pill.y{background:var(--acc)}
.pill.d{background:var(--ink);color:var(--acc)}
.pill:nth-child(odd){transform:rotate(-1.2deg)}
.pill:nth-child(even){transform:rotate(1deg)}
.tw{max-height:420px;overflow:auto;border:1px solid var(--line);border-radius:18px;margin-top:14px}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{padding:8px 14px;text-align:left;border-bottom:1px solid #e3e1da}
th{position:sticky;top:0;background:#fff;font-weight:600}
tr.risk td{background:#ffd21f}
tr.med td{background:#fff3b8}
.err{margin-top:14px;color:#8a1c1c;font-size:14px}
</style>
<div class="wrap">
<aside class="side l">__LEFT__</aside>
<main class="main">
<section class="hero"><div class="team">Команда: MegaUltraPRO100++</div>
<h1>Риск прекращения обучения</h1>
<p class="sub">Введите показатели студента на конец первого семестра или загрузите файл</p></section>
<div class="tabs"><button class="tab on" data-t="single">Один студент</button><button class="tab" data-t="batch">Файл CSV</button></div>

<section class="pane" id="single">
<h2>(данные студента)</h2>
<form id="f">__ROWS__<button class="btn">Оценить риск</button></form>
<div id="r" hidden></div>
</section>

<section class="pane" id="batch" hidden>
<h2>(файл со студентами)</h2>
<div class="drop" id="drop">
<p><b>Перетащите CSV-файл сюда</b> или выберите на компьютере</p>
<div class="row"><label class="btn ghost" for="file">Выбрать файл</label><input id="file" type="file" accept=".csv,text/csv" hidden>
<button class="btn" id="go" type="button" disabled>Оценить файл</button></div>
<p id="fname" style="margin-top:12px;color:var(--mute)">файл не выбран</p>
<small>Нужные колонки: __COLS__. Колонка id необязательна, лишние колонки игнорируются.<br><a href="/template.csv">Скачать шаблон</a></small>
</div>
<div id="br" hidden></div>
</section>
<p class="note">Данные синтетические. Прогноз - повод для разговора куратора со студентом о поддержке, а не основание для решения об отчислении. Факторы показывают вклад признаков в оценку модели, а не причины отсева.</p>
</main>
<aside class="side r">__RIGHT__</aside>
</div>
<script>
const $=id=>document.getElementById(id);
const el=(t,txt,cls)=>{const x=document.createElement(t);if(txt!==undefined)x.textContent=txt;if(cls)x.className=cls;return x};
document.querySelectorAll('.tab').forEach(b=>b.onclick=()=>{
  document.querySelectorAll('.tab').forEach(x=>x.classList.toggle('on',x===b));
  document.querySelectorAll('.pane').forEach(p=>p.hidden=p.id!==b.dataset.t)});

// ---- один студент
const f=$('f'),R=$('r');
f.onsubmit=async e=>{e.preventDefault();const d={};
for(const [k,v] of new FormData(f)){d[k]=v===''?null:Number(v)}
const r=await fetch('/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(d)});
const j=await r.json();R.hidden=false;R.className='';
if(r.status==422){R.textContent='Ошибка ввода: '+j.detail.map(x=>x.loc.slice(-1)+' — '+x.msg).join('; ');return}
R.className=j.risk_level;
const meta=el('div','Вероятность отсева: ','meta');meta.append(el('b',j.probability_pct),document.createTextNode(' · порог группы риска '+j.threshold_pct));
R.replaceChildren(el('span',j.risk_level_label,'lvl'),el('div',j.risk_level=='medium'?'стоит понаблюдать':j.risk_label,'big'),meta);
if(j.factors.length){
  R.append(el('h3','(почему такая оценка)'));
  const mx=Math.max(...j.factors.map(x=>Math.abs(x.weight)));
  j.factors.forEach(x=>{
    const row=el('div',undefined,'fac'),t=el('div');t.append(el('b',x.phrase),el('small',x.label+': '+x.value));
    const bar=el('div',undefined,'bar'+(x.weight<0?' dn':'')),i=el('i');i.style.width=Math.max(4,Math.abs(x.weight)/mx*100)+'%';bar.append(i);
    const w=el('div');w.append(bar,el('small',x.effect));row.append(t,w);R.append(row)})}
R.append(el('h3','(что можно предложить)'));
if(j.support_plan.length){
  const ul=el('ul',undefined,'plan');
  j.support_plan.forEach(m=>{const li=el('li');li.append(el('b',m.measure),el('small','Почему: '+m.reason));ul.append(li)});R.append(ul)}
else R.append(el('p','Дополнительных мер не требуется.','meta'));
R.scrollIntoView({behavior:'smooth',block:'nearest'})};

// ---- файл CSV
let chosen=null,last=null;
const setFile=fl=>{chosen=fl;$('fname').textContent=fl?fl.name+' ('+Math.round(fl.size/1024)+' КБ)':'файл не выбран';$('go').disabled=!fl};
$('file').onchange=e=>setFile(e.target.files[0]||null);
const dz=$('drop');
['dragover','dragenter'].forEach(ev=>dz.addEventListener(ev,e=>{e.preventDefault();dz.classList.add('over')}));
['dragleave','drop'].forEach(ev=>dz.addEventListener(ev,e=>{e.preventDefault();dz.classList.remove('over')}));
dz.addEventListener('drop',e=>setFile(e.dataTransfer.files[0]||null));
$('go').onclick=async()=>{
  if(!chosen)return;const B=$('br');B.hidden=false;B.replaceChildren(el('div','Считаю…'));
  let j,ok;
  try{const r=await fetch('/predict_csv',{method:'POST',headers:{'Content-Type':'text/csv'},body:await chosen.arrayBuffer()});ok=r.ok;j=await r.json()}
  catch(e){B.replaceChildren(el('div','Не удалось отправить файл','err'));return}
  if(!ok){B.replaceChildren(el('div',j.error||'Ошибка','err'));return}
  last=j;B.replaceChildren();
  const sm=j.summary,pills=el('div',undefined,'pills');
  pills.append(el('span','Всего строк: '+j.total,'pill'));
  if(sm)pills.append(el('span','Высокий риск: '+sm.levels.high,'pill d'),el('span','Средний: '+sm.levels.medium,'pill y'),el('span','Низкий: '+sm.levels.low,'pill'));
  if(j.errors_total)pills.append(el('span','С ошибками: '+j.errors_total,'pill'));
  B.append(pills);
  if(sm){
    B.append(el('h3','(распределение вероятностей отсева)'));
    const mx=Math.max(...sm.histogram),hist=el('div',undefined,'hist');
    sm.histogram.forEach((n,i)=>{const d=el('div',undefined,i/10>=j.threshold?'hi':'');d.style.height=Math.max(2,Math.sqrt(n/mx)*100)+'%';d.title=(i*10)+'–'+(i*10+10)+' %: '+n+' студентов';hist.append(d)});
    B.append(hist);const ax=el('div',undefined,'axis');ax.append(el('span','0 %'),el('span','жёлтое — выше порога '+Math.round(j.threshold*100)+' %'),el('span','100 %'));B.append(ax);
    B.append(el('p','Средняя вероятность отсева по файлу: '+(sm.mean_probability*100).toFixed(1)+' %. Высота столбца — корень из числа студентов (точное число при наведении).','meta'));
    if(sm.levels.high){
      const c2=el('div',undefined,'cols2'),a=el('div'),b=el('div');
      a.append(el('h3','(главные причины высокого риска)'));
      sm.top_factors.forEach(x=>{const r=el('div',undefined,'cnt');r.append(el('span',x.factor),el('b',x.count+' чел.'));a.append(r)});
      b.append(el('h3','(кому какая мера нужна)'));
      sm.measures.forEach(x=>{const r=el('div',undefined,'cnt');r.append(el('span',x.measure.split(':')[0]),el('b',x.count+' чел.'));r.title=x.measure;b.append(r)});
      c2.append(a,b);B.append(c2)}
  }
  if(j.rows.length){
    const rows=[...j.rows].sort((a,b)=>b.probability-a.probability),LIM=500;
    B.append(el('h3','(студенты по убыванию риска)'));
    const tb=el('table'),th=el('thead'),hr=el('tr');
    ['id','Вероятность','Уровень','Главный фактор'].forEach(h=>hr.append(el('th',h)));th.append(hr);tb.append(th);
    const bd=el('tbody'),LV={high:'высокий',medium:'средний',low:'низкий'};
    rows.slice(0,LIM).forEach(x=>{const tr=el('tr');if(x.risk_level=='high')tr.className='risk';else if(x.risk_level=='medium')tr.className='med';
      tr.append(el('td',x.id),el('td',(x.probability*100).toFixed(1)+' %'),el('td',LV[x.risk_level]),el('td',x.main_factor||'—'));bd.append(tr)});
    tb.append(bd);const w=el('div',undefined,'tw');w.append(tb);B.append(w);
    if(rows.length>LIM)B.append(el('p','Показаны '+LIM+' студентов с самым высоким риском из '+rows.length+'. Полный результат в файле.','meta'));
    const tools=el('div',undefined,'tools');
    const dl=el('button','Скачать результат (CSV)','btn');dl.type='button';dl.onclick=()=>download(false);
    const dh=el('button','Только высокий риск (CSV)','btn ghost');dh.type='button';dh.onclick=()=>download(true);
    tools.append(dl,dh);B.append(tools);
  }
  if(j.errors_total){
    const e=el('div',undefined,'err');e.append(el('b','Строки с ошибками (в прогноз не попали):'));
    j.errors.slice(0,20).forEach(x=>e.append(el('div','строка '+x.row+' (id '+x.id+'): '+x.problem)));
    if(j.errors_total>20)e.append(el('div','… и ещё '+(j.errors_total-20)));B.append(e)}
  B.scrollIntoView({behavior:'smooth',block:'nearest'})};
function download(onlyHigh){
  const q=s=>/[",;\n]/.test(s)?'"'+String(s).replace(/"/g,'""')+'"':String(s);
  const rows=onlyHigh?last.rows.filter(x=>x.risk_level=='high'):last.rows;
  const lines=['id,dropout,probability,risk_level,main_factor'].concat(rows.map(x=>[q(x.id),x.risk_class,x.probability,x.risk_level,q(x.main_factor)].join(',')));
  const a=document.createElement('a');a.href=URL.createObjectURL(new Blob(['\ufeff'+lines.join('\n')],{type:'text/csv'}));
  a.download=onlyHigh?'predictions_high_risk.csv':'predictions.csv';a.click();URL.revokeObjectURL(a.href)}
</script></html>"""


def cat_images():
    exts = {".jpg", ".jpeg", ".png", ".webp", ".gif"}
    files = sorted(p.name for p in CATS_DIR.iterdir() if p.suffix.lower() in exts) if CATS_DIR.exists() else []
    return files[0::2], files[1::2]  # слева и справа по очереди


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def form():
    rows = []
    for k, (label, unit) in UNITS.items():
        if k in BINARY:
            inp = f'<select name="{k}"><option value="0">0 — нет</option><option value="1">1 — да</option></select>'
        else:
            inp = f'<input name="{k}" type="number" step="any" value="{DEFAULTS[k]}">'
        rows.append(f'<label>{label}<span class="u">{unit}</span>{inp}</label>')
    left, right = cat_images()
    img = lambda n: f'<img src="/static/cats/{n}" alt="Кот про учёбу">'
    return (PAGE.replace("__ROWS__", "".join(rows)).replace("__COLS__", ", ".join(COLUMNS))
            .replace("__LEFT__", "".join(img(n) for n in left)).replace("__RIGHT__", "".join(img(n) for n in right)))
