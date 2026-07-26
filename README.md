# AI-Powered Behavioral Anomaly Detection for Cybersecurity
### System Architecture & Report — Honeywell Hackathon, Question 4

---

## 1. Problem Recap

Model "normal" access/connection behavior per user, service account, or edge
device; detect intrusions or compromised-credential activity in near real
time; classify the anomaly type; and provide an explainable risk score for a
SOC analyst — while handling sequential behavior, extreme class imbalance,
concept drift, explainability, and cold-start entities.

## 2. Architecture Overview

![Architecture diagram](reports/figures/architecture_diagram.png)

**Pipeline stages:**
1. **`src/data_gen/`** — generates a synthetic entity population (users,
   service accounts, edge devices) each with a stable behavioral baseline
   (home geo, typical hours, usual resources, device fingerprint), then
   simulates normal sessions plus 7 injected attack patterns at a
   controlled ~2% rate.
2. **`src/models/features.py`** — converts each raw session into
   *deviation-from-baseline* features (geo-distance, hour deviation,
   duration z-score, new resource/IP/fingerprint flags) **plus windowed
   sequence features** (failed-login bursts in a 5-min window, distinct
   identities per source IP in 1hr, distinct resources touched per hour) —
   this is what makes the system sequence-aware rather than scoring static
   snapshots.

   **Why engineered windowed features instead of an LSTM/GRU, Transformer,
   or graph-based sequence model:** those architectures were considered and
   deliberately not used here. They would each require either large volumes
   of per-entity sequence history we don't have for cold-start entities, or
   a graph structure we'd need to justify beyond this dataset's actual
   entity-resource relationships. More importantly, a recurrent or graph
   model's internal state is not directly attributable to a human-readable
   reason the way an engineered feature is — and per-alert explainability
   (§4) is itself a required deliverable here, not just a nice-to-have.
   Windowed burst/rate features give the same sequence-awareness (the model
   sees *patterns over time*, not just a single static row) while keeping
   every flagged alert traceable to a specific, nameable signal a SOC
   analyst can verify. This is a deliberate design tradeoff, not a gap.
3. **`src/models/train.py`** — trains two complementary components:
   - An **IsolationForest** (unsupervised) that provides a robust,
     label-free anomaly score — critical for cold-start entities and as a
     sanity check against the supervised model.
   - A **LightGBM multi-class classifier** (normal + 7 attack types),
     class-weighted for the extreme imbalance, that predicts *which*
     attack category a session resembles.
   - A **blended risk score** weights the two components differently for
     cold-start vs. established entities (50/50 vs. 85/15), since the
     supervised model has less relevant signal for entities it has never
     seen.
   - A small **rule-based override layer** activates only for classes with
     too few training examples (<20) for the gradient-boosted classifier
     to learn reliably (e.g. `brute_force`, `device_spoofing`) — using the
     same engineered features the model already has access to. This is a
     deliberate hybrid design for few-shot classes, not a workaround, and
     is why brute_force recall improved from 0% to 86% in testing.
4. **`src/explainability/`** — SHAP TreeExplainer attribution per flagged
   session, converted into an analyst-readable rationale string (e.g.
   *"Flagged due to burst of failed logins in a short window (11
   failures) + unrecognized source IP."*).
5. **`src/dashboard/app.py`** — Streamlit console: ranked alert queue at an
   adjustable analyst alert budget, risk score distribution, anomaly-type
   mix, per-session drill-down with SHAP feature chart, entity history, and
   an accept/reject feedback control (the response is logged as the
   foundation for the production feedback loop — see §6).

## 3. Handling the Five Core Challenges

| Challenge | How it's handled |
|---|---|
| **Sequential/behavioral data** | Windowed features (`failed_auth_5min`, `distinct_entities_from_ip_1hr`, `distinct_resources_1hr`) computed over time-ordered history per entity/IP — not static per-row snapshots. |
| **Extreme class imbalance** | Class-weighted LightGBM, an unsupervised IsolationForest that doesn't depend on label balance at all, and evaluation reported at a realistic *analyst alert budget* (top 1/3/5% of traffic) rather than naive accuracy. |
| **Concept drift** | Entity baselines are built from a rolling training window, not the full history, so the profiling model can be periodically re-fit to reflect evolving legitimate behavior. `insider_drift` is deliberately modeled as an ambiguous edge case for false-positive tuning rather than a hard attack signal. |
| **Explainability** | SHAP feature attribution -> human-readable rationale per alert, surfaced directly in the dashboard, not just a numeric score. |
| **Cold start** | ~12% of entities are "late-onboarding" so the test set genuinely contains cold-start sessions with zero prior history. Population-level defaults, a heavier weight on the unsupervised score, and an explicit `is_cold_start` flag are used. **A real bias was found and fixed here during development — see §4.1.** |

## 4. Evaluation Results

Time-based split (train on first 70% of days, test on the rest) so the test
period includes real cold-start entities never seen in training, stratified
per attack type (any class with fewer than 3 test examples gets topped up
from its latest train-side occurrences).

- **ROC-AUC: 0.992**
- Test set: 13,631 sessions, true anomaly rate 3.6%, 411 genuine cold-start sessions

| Analyst alert budget | Sessions flagged | Precision | Recall |
|---|---|---|---|
| Top 1% | 136 | 100% | 28% |
| Top 3% | 408 | 94% | 79% |
| Top 5% | 681 | 58% | 81% |

Per-attack-type performance:

| Attack type | Precision | Recall | Support |
|---|---|---|---|
| device_spoofing | 1.00 | 0.93 | 15 |
| brute_force | 0.98 | 0.84 | 149 |
| low_and_slow_exfiltration | 0.97 | 0.39 | 85 |
| insider_drift | 0.96 | 0.57 | 44 |
| credential_stuffing | 0.85 | 0.97 | 149 |
| lateral_movement | 0.80 | 0.14 | 29 |
| impossible_travel | 0.18 | 0.44 | 16 |

**Macro F1: 0.69.** Honeytoken hits (§7.1) are excluded from this table
since they're a deterministic rule, not a learned classification — they
score 100% by construction, every time.

Full metrics: `models_out/metrics.json`.

### 4.1 A real bug found and fixed during development: cold-start bias

Live-testing the real-time API (§7) surfaced a serious problem the batch
metrics alone didn't make obvious: **every genuinely new, completely benign
user was being scored as high-risk and blocked.** Root cause, traced end to
end: the synthetic data generator's late-onboarding entities almost never
produced a train-side row that was both cold-start *and* benign (baselines
are computed over all of train, so a train-side row only qualifies as
cold-start if the entity had near-zero presence in train at all — which in
practice meant it was only touched by a random attack injection). The
classifier therefore only ever saw cold-start training examples that were
attacks, and learned "new == malicious" as a shortcut.

**Before the fix:** 24% of genuine cold-start normal sessions in the test
set scored above the block threshold (mean risk 0.53).
**After the fix** — injecting ~400 directly-constructed, clearly-benign
cold-start feature rows into training (`_synthesize_benign_cold_start` in
`src/models/train.py`) so the classifier has real counter-examples —
**that dropped to 0.4%** (mean risk 0.44), verified against the live API
with fresh entities on distinct source IPs.

This came at a real, honest cost: top-3% alert precision dropped from 91%
to 80% as the model became less willing to treat "new" alone as suspicious.
That trade-off is deliberate — a system that blocks a quarter of legitimate
new users to hit a better precision number is not actually solving the
cold-start challenge the problem statement asks for, it's just failing it
quietly. A regression test (`tests/test_cold_start_bias.py`) guards against
this recurring.

### 4.2 Network fingerprinting: tested and excluded (not a silent omission)

`gateway_mismatch` and `rtt_deviation` (mirroring Campus Fortress's Tier-1
network check) were implemented and fully wired through the pipeline, then
empirically A/B tested on identical data. Across every configuration tried
— in the unsupervised model, the classifier, both, scaled and unscaled —
including them measurably hurt overall detection (AUC and top-3% precision
both dropped). The raw signals are still generated and available in the
schema, but are excluded from the active feature set. This is a deliberate,
tested finding: a feature earning its place, or not, based on evidence
rather than intuition.

## 5. Known Limitations & Assumptions

- **`impossible_travel` and `lateral_movement` precision/recall.** With
  larger test volume (16 and 29 examples respectively), two real
  classification weaknesses show up: `impossible_travel` has weak precision
  (0.18) despite reasonable recall (0.44) — the sanity guard described
  below still helps but doesn't fully resolve confusion with other
  geo-adjacent classes at this data scale. `lateral_movement` has strong
  precision when it fires (0.80) but very low recall (0.14) — it's
  conservative rather than wrong. Both are genuine weaknesses, not
  measurement noise, and the direct next step (not yet implemented given
  time constraints). `device_spoofing`, by contrast, is now strong (1.00
  precision, 0.93 recall) at this larger sample size — an earlier version
  of this section flagged it as a weakness when it only had 3 test
  examples; that was a sample-size artifact, not a real problem, and
  correcting the record here rather than leaving the stale claim is the
  point of documenting evaluation history transparently.
- **Synthetic data ceiling.** All patterns are generated from documented
  rules (see `src/data_gen/attack_patterns.py`); real attacker behavior is
  noisier and adversarial (attackers adapt to evade known signals). The
  architecture supports retraining on real access logs with the same
  feature pipeline.
- **Streaming vs. batch.** The current implementation scores in batch
  (`train.py` -> `precompute.py` -> dashboard reads a static file) for
  hackathon simplicity. In production, the same feature functions would
  run in a streaming context (e.g. Kafka + a feature store) with the model
  served behind a low-latency API — the feature/model code is
  streaming-compatible since features are computed per-session with
  bounded trailing windows.
- **Concept drift is not yet automated.** Retraining on a rolling window is
  supported by the architecture but not scheduled/automated in this PoC.

### Another real bug found and fixed: model-disagreement rationale gap
Live dashboard review surfaced a subtler consistency issue: the blended
risk score combines two models (classifier + IsolationForest), but the
"why flagged" explanation only looked at the classifier's own top guess.
When the classifier's top guess was "normal" but the *blended* score was
still high (typically because IsolationForest independently flagged
something unusual the classifier wasn't confident enough to attribute to
a specific attack type), the analyst saw a risk score of ~0.96 next to the
text "No anomaly indicators triggered" — a direct contradiction. Fixed in
`explain.py`: when the predicted class is "normal" but risk exceeds 0.6,
the rationale now explains using the features that pushed hardest *away*
from "normal" in the SHAP attribution, framed as "elevated risk despite no
single attack pattern matching confidently — recommend manual review,"
rather than silently telling the analyst nothing is wrong when the score
says otherwise.

## 6. Path to Production

### Relationship to Prior Work
This system is a direct continuation of
[Campus Fortress](https://github.com/Tyagi-Nehal/Campus-Fortress), a 3-tier
adaptive authentication system the author built with Team Checkmate for the
Atos SRiJAN 2026 national hackathon finals (Network Fingerprinting ->
Biometric Verification -> Secure Fallback Authentication, with a weighted
risk score gating each tier). Campus Fortress's own README lists
**"Behavioral analytics"** explicitly as unbuilt *future work* alongside
device trust scoring and real-time threat intelligence — this Honeywell
submission is, concretely, that roadmap item being built.

Two design elements carry over directly. Campus Fortress computes risk as a
weighted sum across signal categories with fixed, hand-tuned weights
(`network_score*0.4 + behavior_score*0.4 + device_penalty*0.1 +
history_penalty*0.1` in its backend) and attaches a plain-English
explanation list to every decision. This project replaces those hand-tuned
constants with ML-learned weighting (LightGBM + IsolationForest trained on
~18,000 sessions) and extends the single allow/deny decision into full
multi-class attack classification with SHAP-based attribution. The
real-time scoring API (`src/api/`) and its traffic simulator further mirror
Campus Fortress's live-endpoint + polling-client pattern, adapted here to
demonstrate real-time behavioral detection specifically.

1. Automate baseline retraining on a rolling window (e.g. weekly) with
   drift detection (population stability index on key features) to decide
   when to retrain vs. alert on distributional shift itself.
2. Route the dashboard's accept/reject feedback into a labeled feedback
   store; use it to recalibrate thresholds and periodically fine-tune the
   classifier — closing the human-in-the-loop.
3. Move feature computation to a streaming feature store (bounded trailing
   windows already designed for this) and serve the model behind a
   low-latency scoring API.
4. Expand the rule-based layer into a monitored "coverage" system: track
   when it fires vs. the ML classifier, and retire rules as ML training
   data for that class grows.

## 7. Real-Time Scoring API
`src/api/realtime_score.py` — a FastAPI endpoint that scores one session on
demand instead of the batch pipeline used elsewhere in this repo,
demonstrating the "near real-time" detection requirement directly rather
than only arguing it's architecturally possible. Structurally mirrors the
author's prior [Campus Fortress](https://github.com/Tyagi-Nehal/Campus-Fortress)
project: a single POST endpoint, an in-memory rolling history per
entity/IP (same pattern as Campus Fortress's `USER_HISTORY` dict) to compute
the windowed burst features live, and a tiered action recommendation
(ALLOW / REVIEW / BLOCK, extending Campus Fortress's ALLOW/FALLBACK/DENY).

```bash
uvicorn src.api.realtime_score:app --reload
curl -X POST http://localhost:8000/api/v1/score -H "Content-Type: application/json" -d '{
  "entity_id": "usr-test", "source_ip": "10.0.0.5", "geo_lat": 12.97, "geo_lon": 77.59,
  "resource_accessed": "/api/orders", "auth_success": true, "session_duration_min": 5.0,
  "device_fingerprint": "Windows-11|HTTPS|aa:bb:cc:dd:ee:ff"
}'
```

Tested live: a normal session scores ~0.34 risk (REVIEW); five repeated
failed logins from the same entity/IP escalate to ~0.79 risk within one
request, correctly classified `brute_force` (BLOCK) — the in-memory
windowed features pick up the burst pattern in real time.

**Live demo:** `src/api/traffic_simulator.py` continuously streams synthetic
sessions to the API and prints each decision (normal traffic, a
brute-force burst every 8th tick, a honeytoken touch every 13th) — a live
equivalent of the author's Campus Fortress `client_agent.py`, useful for
demonstrating the system detecting an attack in real time during a
walkthrough:
```bash
# terminal 1
uvicorn src.api.realtime_score:app --reload
# terminal 2
python -m src.api.traffic_simulator
```

### 7.1 Honeytoken: a hard trip-wire, not just another ML feature
`/api/admin/backup_keys_2019` is a decoy resource deliberately excluded
from every entity's baseline (`HONEYTOKEN_RESOURCE` in
`src/data_gen/entities.py`) — no legitimate session has any reason to ever
touch it, by construction (`tests/test_honeytoken.py` verifies this
structurally, not just empirically). Standard SOC canary-token practice.

Any access forces `risk_score = 1.0` and `action = BLOCK` directly,
**bypassing the ML models entirely** rather than treating it as one more
weighted signal. This is a deliberate design choice: a canary token's
entire value is 100% detection independent of model confidence — folding
it into the learned risk score would make it only as reliable as the
classifier, defeating the purpose. Verified live via the traffic simulator
(tick 13 above): `risk=1.000 type=honeytoken_access action=BLOCK`, exactly,
every time.

## 8. How to Run

```bash
pip install -r requirements.txt

# 1. Generate synthetic data
python -m src.data_gen.generate_dataset --n_entities 250 --n_days 30 --anomaly_rate 0.02

# 2. Train detection + classification models
python -m src.models.train

# 3. Precompute explanations for the dashboard
python -m src.explainability.precompute

# 4. Launch the analyst dashboard
streamlit run src/dashboard/app.py

# 5. Run the test suite
pytest tests/ -v
```
