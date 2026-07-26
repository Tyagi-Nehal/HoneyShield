# Data Sample

The full generated dataset (`access_log_labeled.csv`, ~350 entities x 55
days, ~46,000 sessions) is **not bundled in this zip** to stay under the
10MB portal upload limit -- it's fully reproducible in seconds, not a
required artifact in itself.

`access_log_labeled_SAMPLE.csv` here is a 405-row stratified sample (300
normal sessions + 15 examples of each of the 7 attack types) so the
schema and data shape can be inspected without regenerating anything.

To reproduce the full dataset used to train the models in this
submission:

```bash
pip install -r requirements.txt
python -m src.data_gen.generate_dataset --n_entities 350 --n_days 55 --anomaly_rate 0.028 --out_dir data
```

The trained models (`models_out/*.joblib`), their evaluation output
(`models_out/test_scored.csv`, `models_out/dashboard_data.csv`), and all
reported metrics (`models_out/metrics.json`) **are** included in this zip
-- these are the actual results, not something that needs regenerating to
verify.
