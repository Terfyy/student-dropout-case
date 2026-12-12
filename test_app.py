from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from app import app, DEFAULTS

c = TestClient(app)
HERE = Path(__file__).parent


def test_ok_low_and_high_risk():
    r = c.post("/predict", json=DEFAULTS); assert r.status_code == 200 and r.json()["risk_class"] == 0
    bad = {**DEFAULTS, "sem1_gpa": 1.0, "attendance_pct": 55, "study_hours_week": 3, "sem1_credits_passed_pct": 45,
           "admission_score": 50}
    j = c.post("/predict", json=bad).json(); assert j["risk_class"] == 1 and j["support_suggestions"]


def test_validation():
    assert c.post("/predict", json={**DEFAULTS, "sem1_gpa": 7}).status_code == 422
    assert "%" in c.post("/predict", json=DEFAULTS).json()["probability_pct"]
    assert c.post("/predict", json={**DEFAULTS, "scholarship": 2}).status_code == 422
    assert c.post("/predict", json={**DEFAULTS, "stress_index": None}).status_code == 422
    d = dict(DEFAULTS); d.pop("stress_index"); assert c.post("/predict", json=d).status_code == 422
    assert c.get("/").status_code == 200 and c.get("/health").json()["status"] == "ok"


def test_csv_matches_submission():
    """Файл test.csv через сервис даёт тот же ответ, что и submission.csv."""
    r = c.post("/predict_csv", content=(HERE / "data" / "test.csv").read_bytes(), headers={"Content-Type": "text/csv"})
    j = r.json(); assert r.status_code == 200 and j["total"] == 2400 and j["errors_total"] == 0
    got = pd.DataFrame(j["rows"]).assign(id=lambda d: d.id.astype(int)).set_index("id").risk_class
    sub = pd.read_csv(HERE / "submission.csv").set_index("id").dropout
    assert (got.loc[sub.index] == sub).all()


def test_csv_template_and_errors():
    t = c.get("/template.csv"); assert t.status_code == 200
    j = c.post("/predict_csv", content=t.content).json(); assert j["valid"] == 2 and j["risk_count"] >= 1
    bad = t.text.replace("2.7", "9.9", 1)                      # sem1_gpa вне диапазона в первой строке
    j = c.post("/predict_csv", content=bad.encode()).json(); assert j["errors_total"] == 1 and j["valid"] == 1
    semi = t.text.replace(",", ";")                              # разделитель «;» (Excel)
    assert c.post("/predict_csv", content=semi.encode()).json()["valid"] == 2
    assert c.post("/predict_csv", content=b"a,b\n1,2\n").status_code == 400
    assert c.post("/predict_csv", content=b"").status_code == 400


def test_levels_factors_and_plan():
    """Три уровня риска, объяснение прогноза и меры поддержки под факторы."""
    low = c.post("/predict", json=DEFAULTS).json()
    assert low["risk_level"] == "low" and low["risk_class"] == 0 and low["support_plan"] == []
    mid = c.post("/predict", json={**DEFAULTS, "sem1_gpa": 2.3, "attendance_pct": 72, "part_time_job_hours": 14}).json()
    assert mid["risk_level"] == "medium" and mid["risk_class"] == 0 and mid["support_plan"]
    bad = {**DEFAULTS, "sem1_gpa": 1.0, "attendance_pct": 55, "study_hours_week": 3,
           "sem1_credits_passed_pct": 45, "admission_score": 50}
    hi = c.post("/predict", json=bad).json()
    assert hi["risk_level"] == "high" and hi["risk_class"] == 1
    up = [f for f in hi["factors"] if f["effect"] == "повышает риск"]
    assert 1 <= len(up) <= 3 and up[0]["key"] == "sem1_gpa" and up[0]["weight"] > 0
    assert hi["support_suggestions"] == [m["measure"] for m in hi["support_plan"]]
    assert all(m["reason"] for m in hi["support_plan"])
    assert any("Академическое наставничество" in s for s in hi["support_suggestions"])


def test_factors_sum_to_logit():
    """Вклады признаков + свободный член дают логит модели (проверка, что объяснение честное)."""
    import numpy as np
    from app import MODEL, COLUMNS, contributions
    row = pd.DataFrame([{**DEFAULTS, "sem1_gpa": 1.9, "attendance_pct": 70}])[COLUMNS]
    C, _ = contributions(row)
    logit = C.sum() + MODEL[-1].intercept_[0]
    p = float(MODEL.predict_proba(row)[0, 1])
    assert abs(1 / (1 + np.exp(-logit)) - p) < 1e-9


def test_csv_summary():
    j = c.post("/predict_csv", content=(HERE / "data" / "test.csv").read_bytes(), headers={"Content-Type": "text/csv"}).json()
    s = j["summary"]
    assert sum(s["levels"].values()) == j["valid"] == sum(s["histogram"])
    assert s["levels"]["high"] == j["risk_count"]
    assert all(r["risk_level"] in ("low", "medium", "high") for r in j["rows"])
    assert s["top_factors"] and len(s["measures"]) == 3
    assert all(m["count"] <= s["levels"]["high"] for m in s["measures"])
