# DiagnoHer — User Acceptance Testing Log

- **Project:** AI-Powered Breast Cancer Detection Model Using Supervised Machine Learning (DiagnoHer)
- **Course Unit:** SCS 3307: Artificial Intelligence Application — University of Nairobi (Group 3)
- **UAT Owner:** Wayne Mitaki Omwoyo (SCS3/148500/2024) — UI/UX & Deployment Developer
- **Model Artifact Tested:** `best_model.joblib` (Logistic Regression pipeline, threshold `0.50`, held-out recall `0.9762`, ROC-AUC `0.9977`)
- **Live Deployment URL:** `<PASTE_STREAMLIT_CLOUD_URL_HERE>`
- **Test Environment:** Local (`streamlit run app.py`) & Streamlit Community Cloud (Desktop & Mobile browsers)

---

## 1. Functional & Clinical Safeguard Test Cases

| Test ID | Requirement (Proposal §7.2 / §10.2) | Test Scenario & Steps | Expected Result | Observed Result | Status | Tester | Date |
|---|---|---|---|---|---|---|---|
| **UAT-01** | App Startup & Model Loading | Launch `app.py` locally and on Streamlit Community Cloud without errors. | App loads cleanly; sidebar shows `Logistic Regression`, Test Recall `97.62%`, ROC-AUC `0.9977`, Threshold `0.50`. | _Pending live run_ | `[ ] Pass / [ ] Fail` | Wayne | |
| **UAT-02** | Prominent Clinical Disclaimer | Inspect landing page, sidebar, and prediction output panels. | Academic decision-support disclaimer and Wisconsin cohort generalizability notice are visibly displayed at all times. | _Pending live run_ | `[ ] Pass / [ ] Fail` | Liam | |
| **UAT-03** | Manual Input — Benign Preset | Click **Load Benign Sample** (row 0 of `data/test.csv`) and click **Run Diagnosis Prediction**. | Predicts **Benign (0)** with Malignant Probability `~0.80%` (`0.0080`), latency `< 2000 ms`, green probability gauge rendered. | _Pending live run_ | `[ ] Pass / [ ] Fail` | Wayne | |
| **UAT-04** | Manual Input — Malignant Preset | Click **Load Malignant Sample** (row 1 of `data/test.csv`) and click **Run Diagnosis Prediction**. | Predicts **Malignant (1)** with Malignant Probability `~100.00%`, latency `< 2000 ms`, red probability gauge rendered. | _Pending live run_ | `[ ] Pass / [ ] Fail` | Ahmed | |
| **UAT-05** | Manual Input — Borderline Case | Click **Load Borderline Case** (known held-out FN sample, row 16 of `data/test.csv`) and run prediction. | Predicts **Benign (0)** with Malignant Probability `~22.37%`; demonstrates why clinical review & biopsy remain mandatory. | _Pending live run_ | `[ ] Pass / [ ] Fail` | Shafi | |
| **UAT-06** | Input Controls & Parity | Switch between **Interactive Sliders** and **Exact Numeric Fields** across Mean, Error, and Worst tabs. | All 30 feature values persist accurately across both modes; decimals up to 5 places are accepted. | _Pending live run_ | `[ ] Pass / [ ] Fail` | Stephen | |
| **UAT-07** | Input Range Validation | Set `worst_area = 5000.0` (above train max `4254.0`) in Exact Numeric mode and run prediction; also verify negative values cannot be entered. | Non-negative constraint blocks `< 0`; non-blocking **Range Validation Notice** flags `worst_area` while still outputting prediction. | _Pending live run_ | `[ ] Pass / [ ] Fail` | Wayne | |
| **UAT-08** | Local Interpretability Output | Inspect **Top Contributing Features** chart and expandable 30-feature table after a single-case prediction. | Displays top 10 standardized log-odds feature contributions (`w_j * z_j`) with red (Malignant) / blue (Benign) bars and multicollinearity note. | _Pending live run_ | `[ ] Pass / [ ] Fail` | Shafi | |
| **UAT-09** | Batch CSV — Valid Features Only | Download the 10-row sample CSV from Tab 2 and upload it back. | Validates schema, predicts all 10 rows in `< 2000 ms`, displays summary metrics and downloadable predictions CSV. | _Pending live run_ | `[ ] Pass / [ ] Fail` | Stephen | |
| **UAT-10** | Batch CSV — Held-Out Test Parity | Upload `data/test.csv` (114 rows with `diagnosis` column). | Ground-truth check reports Accuracy `99.12%`, Recall `97.62%`, Specificity `100.00%`, Precision `100.00%` (`TN=72, FP=0, FN=1, TP=41`), matching `docs/best_model_metadata.json`. | _Pending live run_ | `[ ] Pass / [ ] Fail` | Ahmed | |
| **UAT-11** | Batch CSV — Shuffled Columns | Reverse column order of `data/test.csv` and upload. | App automatically aligns columns to exact 30-feature pipeline order and produces identical predictions. | _Pending live run_ | `[ ] Pass / [ ] Fail` | Wayne | |
| **UAT-12** | Batch CSV — Negative / Edge Cases | Upload CSVs with: (a) missing column, (b) NaN cell, (c) negative value, (d) text in numeric column, (e) 0 rows. | App rejects each invalid CSV gracefully with a clear error message and zero uncaught tracebacks. | _Pending live run_ | `[ ] Pass / [ ] Fail` | Liam | |
| **UAT-13** | Model Evaluation Tab | Open **Model Evaluation & Insights** tab. | Displays 4-model comparison table (`docs/model_comparison.csv`), LR feature weights, and saved confusion matrix / ROC / feature importance plots. | _Pending live run_ | `[ ] Pass / [ ] Fail` | Shafi | |
| **UAT-14** | Prediction Session Log & Export | Open **Session Log** tab after running manual & batch tests, export CSV, then click **Clear Session Log**. | Logs every run with timestamp, mode, reference, prediction, probability, and latency; CSV export downloads cleanly; Clear resets log. | _Pending live run_ | `[ ] Pass / [ ] Fail` | Wayne | |
| **UAT-15** | Mobile & Cross-Browser Layout | Open live Streamlit Cloud URL on Chrome, Edge/Firefox, and a smartphone screen. | Layout remains readable, sidebar collapses cleanly, buttons and charts resize without horizontal clipping. | _Pending live run_ | `[ ] Pass / [ ] Fail` | All | |

---

## 2. Signing off

| Team Member | Role | Tested On (Device / Browser) | Feedback / Issues Noted | Sign-Off |
|---|---|---|---|---|
| **Wayne Mitaki Omwoyo** | UI/UX & Deployment Developer | | | `[ ] Approved` |
| **Nessa Liam Nelson Wendoh** | Project Lead & Documentation | | | `[ ] Approved` |
| **Stephen Gichonge Chacha** | Data Engineer & EDA Specialist | | | `[ ] Approved` |
| **Ahmed Ziyad Ahmed** | ML Engineer (Baseline Models) | | | `[ ] Approved` |
| **Shafi Abdirahman** | ML Engineer (Ensemble & Evaluation) | | | `[ ] Approved` |
