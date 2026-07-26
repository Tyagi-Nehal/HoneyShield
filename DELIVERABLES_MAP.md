# Deliverables Map — Question 4: AI-Powered Behavioral Anomaly Detection

This file maps each of the 7 required deliverables to its exact location in
this package, for quick verification.

---

### 1. Synthetic data generator (documented assumptions + injected attack taxonomy)
- **Code:** `src/data_gen/entities.py`, `normal_behavior.py`, `attack_patterns.py`, `generate_dataset.py`
- **Generated data:** `data_sample/access_log_labeled_SAMPLE.csv` (405-row stratified sample, all 7 attack types represented) -- full dataset (~46,000 sessions) excluded to stay under the 10MB upload limit, fully reproducible via the command in `data_sample/README.md`
- **Documented assumptions & taxonomy:** `README.md`, Section 2 ("Architecture Overview") and the "Behaviours to Simulate" table in the problem spec, implemented 1:1 in `attack_patterns.py`

### 2. Baseline profiling model (per-entity "normal" behavior representation)
- **Code:** `src/models/features.py` → `build_entity_baselines()`
- **Trained artifact:** `models_out/entity_baselines.joblib`

### 3. Detection model (sequence-aware, flags deviations)
- **Code:** `src/models/train.py` → IsolationForest + LightGBM, windowed burst features in `features.py`
- **Trained artifacts:** `models_out/iso_forest.joblib`, `models_out/lgb_classifier.joblib`

### 4. Anomaly classification (which attack category it resembles)
- **Code:** `src/models/train.py` (multi-class LightGBM + hybrid rule layer for rare classes)
- **Output:** `models_out/test_scored.csv` (per-session predicted type + risk score)
- **Trained artifact:** `models_out/label_encoder.joblib`

### 5. Explainability layer (feature attribution per alert)
- **Code:** `src/explainability/explain.py` (SHAP attribution → human-readable rationale), `precompute.py`
- **Output:** `models_out/dashboard_data.csv` (`rationale` and `top_features` columns)

### 6. Analyst-facing dashboard (ranked queue, risk score, contributing factors, entity history)
- **Code:** `src/dashboard/app.py` (Streamlit)
- **Visual proof:** `reports/figures/dashboard_screenshot.png`
- **Run it:** `streamlit run src/dashboard/app.py` (after running steps 1–5 per README)

### 7. Report (assumptions, metrics, known limitations)
- **`reports/System_Report.pdf`** (also see `README.md` — same content)
- Metrics detail: `models_out/metrics.json`

---

### Presentation
- **`reports/Honeywell_Hackathon_Q4_Presentation.pdf`** (on Honeywell's required template)

### Bonus: Real-Time Scoring API
- **Code:** `src/api/realtime_score.py` (FastAPI, demonstrates near-real-time scoring beyond the batch pipeline)
- Not one of the 7 required deliverables, but directly demonstrates the
  "System design & scalability (real-time streaming feasibility)" evaluation criterion.

### How to reproduce everything from scratch
See `README.md`, Section 7 ("How to Run").
