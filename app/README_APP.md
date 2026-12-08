# Streamlit app

Run from the repo root (so `src/` can be imported):

    pip install streamlit plotly
    streamlit run app/Home.py

Pages: Home (about + limitations), Profile Explorer (interactive clustering), Customer Lookup (one customer -> profile + action).

Needs these files, created by `clustering/notebooks/05_profiler.ipynb`:
models/profiler.joblib, models/pca_2d.joblib, models/profiles.json,
results/profiler_scores.csv, results/profiler_assignments.csv

Adding the churn classifier later: save the chosen pipeline as `models/final_model.joblib`
(+ optional `models/final_model.json` with "model_name" and "threshold").
Customer Lookup and Home pick it up automatically; no code change needed.
