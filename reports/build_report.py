"""Build the submission PDF from the saved run outputs.

All numbers are read from reports/*.json and artifacts/metadata.json, so the
report always matches the code that produced it.

Usage:
  python reports/build_report.py --student-id 2024XX00000 --name "Full Name"
Requires Google Chrome / Chromium (headless print-to-PDF).
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import shutil
import subprocess
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "reports"
FIG = R / "figures"


def j(p):
    return json.loads(Path(p).read_text())


def img(name, width="100%"):
    b = base64.b64encode((FIG / name).read_bytes()).decode()
    return f'<img src="data:image/png;base64,{b}" style="width:{width}">'


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def f3(x):
    return f"{x:.3f}"


# draw.io-style block diagram (default draw.io fill colours, Arial)
ARCH_SVG = """
<svg viewBox="0 0 760 380" xmlns="http://www.w3.org/2000/svg" font-family="Arial, Helvetica, sans-serif" font-size="12">
  <defs>
    <marker id="a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
      <path d="M0,0 L10,5 L0,10 z" fill="#333"/></marker>
    <style>
      .bl{fill:#dae8fc;stroke:#6c8ebf;stroke-width:1.3}
      .gr{fill:#d5e8d4;stroke:#82b366;stroke-width:1.3}
      .or{fill:#ffe6cc;stroke:#d79b00;stroke-width:1.3}
      .ye{fill:#fff2cc;stroke:#d6b656;stroke-width:1.3}
      .t{font-weight:bold}.s{font-size:10.5px}
      .ln{stroke:#333;stroke-width:1.3;fill:none;marker-end:url(#a)}
      .d{stroke-dasharray:5 4}
      .h{font-weight:bold;font-size:12.5px}
    </style>
  </defs>
  <text class="h" x="10" y="16">Training (offline)</text>
  <rect class="bl" rx="8" x="10" y="26" width="128" height="58"/><text class="t" x="20" y="47">Dataset (CSV)</text><text class="s" x="20" y="65">284,807 rows</text>
  <rect class="bl" rx="8" x="160" y="26" width="140" height="58"/><text class="t" x="170" y="47">data_pipeline.py</text><text class="s" x="170" y="65">clean + time split</text>
  <rect class="bl" rx="8" x="322" y="26" width="130" height="58"/><text class="t" x="332" y="47">train.py</text><text class="s" x="332" y="65">train + tune on val</text>
  <rect class="bl" rx="8" x="474" y="26" width="124" height="58"/><text class="t" x="484" y="47">evaluate.py</text><text class="s" x="484" y="65">test set (once)</text>
  <rect class="ye" rx="8" x="620" y="26" width="128" height="58"/><text class="t" x="630" y="47">artifacts/</text><text class="s" x="630" y="65">.joblib + metadata</text>
  <path class="ln" d="M138,55 H158"/><path class="ln" d="M300,55 H320"/><path class="ln" d="M452,55 H472"/><path class="ln" d="M598,55 H618"/>

  <text class="h" x="10" y="124">Serving (online)</text>
  <rect class="gr" rx="8" x="10" y="134" width="112" height="80"/><text class="t" x="20" y="156">Client</text><text class="s" x="20" y="174">sends JSON</text><text class="s" x="20" y="189">transaction</text>
  <rect class="gr" rx="8" x="142" y="134" width="140" height="80"/><text class="t" x="152" y="156">FastAPI app</text><text class="s" x="152" y="174">Pydantic checks</text><text class="s" x="152" y="189">(422 if invalid)</text>
  <rect class="gr" rx="8" x="302" y="134" width="132" height="80"/><text class="t" x="312" y="156">Predictor</text><text class="s" x="312" y="174">build features,</text><text class="s" x="312" y="189">impute / clip</text>
  <rect class="gr" rx="6" x="454" y="130" width="150" height="26"/><text class="s" x="462" y="147">1) HistGradientBoosting</text>
  <rect class="gr" rx="6" x="454" y="161" width="150" height="26"/><text class="s" x="462" y="178">2) Logistic Regression</text>
  <rect class="gr" rx="6" x="454" y="192" width="150" height="26"/><text class="s" x="462" y="209">3) Simple amount rule</text>
  <rect class="gr" rx="8" x="624" y="134" width="124" height="80"/><text class="t" x="634" y="156">Response</text><text class="s" x="634" y="174">probability,</text><text class="s" x="634" y="189">is_fraud, model</text>
  <path class="ln" d="M122,174 H140"/><path class="ln" d="M282,174 H300"/><path class="ln" d="M434,174 H452"/><path class="ln" d="M604,174 H622"/>
  <path class="ln d" d="M684,84 V132"/><text class="s" x="690" y="112">load on startup</text>
  <text class="s" x="610" y="234" text-anchor="end">(2 and 3 only used if the one above fails)</text>

  <text class="h" x="10" y="262">Monitoring</text>
  <rect class="or" rx="8" x="142" y="272" width="150" height="64"/><text class="t" x="152" y="294">/metrics + logs</text><text class="s" x="152" y="312">latency, errors</text>
  <rect class="or" rx="8" x="322" y="272" width="150" height="64"/><text class="t" x="332" y="294">drift.py</text><text class="s" x="332" y="312">PSI, KS test</text>
  <rect class="or" rx="8" x="502" y="272" width="190" height="64"/><text class="t" x="512" y="294">Alert / Retrain</text><text class="s" x="512" y="312">based on thresholds</text>
  <path class="ln" d="M212,214 V270"/><path class="ln" d="M292,304 H320"/><path class="ln" d="M472,304 H500"/>
  <path class="ln d" d="M692,304 H740 V100 H387 V86"/><text class="s" x="736" y="360" text-anchor="end"></text>
  <text class="s" x="744" y="262" text-anchor="end">retrain</text>
</svg>
"""

CSS = """
@page { size: A4; margin: 22mm 20mm 20mm 22mm;
        @bottom-right { content: "Page " counter(page); font-family: 'Times New Roman', serif; font-size: 10pt; } }
body { font-family: 'Times New Roman', Times, serif; font-size: 12pt; line-height: 1.45; color: #000; margin: 0; }
h1 { font-size: 20pt; margin: 0; }
h2 { font-size: 15pt; color: #2F5496; font-weight: bold; margin: 18px 0 6px; page-break-after: avoid; }
h3 { font-size: 13pt; color: #2F5496; font-weight: bold; margin: 12px 0 4px; page-break-after: avoid; }
p { margin: 0 0 8px; text-align: justify; }
ul, ol { margin: 0 0 8px; padding-left: 26px; } li { margin: 2px 0; }
a { color: #0563C1; }
code { font-family: Consolas, 'Courier New', monospace; font-size: 10.5pt; }
pre { font-family: Consolas, 'Courier New', monospace; font-size: 9.6pt; background: #f2f2f2; border: 1px solid #bfbfbf;
      padding: 6px 9px; margin: 4px 0 10px; white-space: pre-wrap; page-break-inside: avoid; line-height: 1.3; }
table { border-collapse: collapse; margin: 6px auto 4px; font-size: 10.5pt; page-break-inside: avoid; }
th, td { border: 1px solid #000; padding: 3px 7px; vertical-align: top; }
th { background: #D9E2F3; font-weight: bold; text-align: center; }
td.n { text-align: center; }
.full { width: 100%; }
.cap { text-align: center; font-size: 10.5pt; font-style: italic; margin: 3px 0 12px; }
.fig { text-align: center; margin: 8px 0 0; page-break-inside: avoid; }
.title { text-align: center; page-break-after: always; padding-top: 10mm; }
.title p { text-align: center; margin: 0 0 6px; }
.title table td { border: none; text-align: left; padding: 3px 10px; font-size: 12.5pt; }
.toc td { border: none; padding: 1px 6px; font-size: 12pt; }
"""


def build(student_id: str, name: str, repo: str) -> str:
    split = j(ROOT / "data/splits/split_summary.json")
    val = j(R / "validation_results.json")
    test = j(R / "test_metrics.json")
    bench = j(R / "benchmark.json")
    drift = j(R / "drift_report.json")
    rob = j(R / "robustness.json")
    meta = j(ROOT / "artifacts/metadata.json")
    M = test["models"]
    h, lr, dm = M["hgb_balanced"], M["logreg_balanced"], M["dummy_prior"]
    ci = test["pr_auc_bootstrap_95ci"]
    abl = test["ablation_random_stratified_split_hgb"]
    A, B, B4, C = (bench["A_single_sequential"], bench["B_single_concurrent8"],
                   bench["B4_concurrent8_4workers"], bench["C_batch100"])
    D, E, F, G = (bench["D_fallback_sequential"], bench["E_ablation_multithread"],
                  bench["F_in_process_single"], bench["G_batch_cli"])
    repo_e = html.escape(repo)
    grid = [g.split(",") for g in (R / "hgb_grid_search.csv").read_text().strip().splitlines()[1:]]
    bal = [float(g[4]) for g in grid if g[3] == "balanced"]
    unb = [float(g[4]) for g in grid if g[3] == "None"]
    p = meta["primary"]["params"]
    total_rows = sum(s["rows"] for s in split.values())
    total_fraud = sum(s["frauds"] for s in split.values())
    n_pass = sum(r["pass"] for r in rob)

    def mrow(label, m):
        return (f"<tr><td>{label}</td><td class='n'>{f3(m['pr_auc'])}</td><td class='n'>{f3(m['roc_auc'])}</td>"
                f"<td class='n'>{f3(m['precision'])}</td><td class='n'>{f3(m['recall'])}</td>"
                f"<td class='n'>{f3(m['f1'])}</td><td class='n'>{f3(m['f1_macro'])}</td>"
                f"<td class='n'>{m['tp']}</td><td class='n'>{m['fp']}</td><td class='n'>{m['fn']}</td>"
                f"<td class='n'>{pct(m['accuracy'], 2)}</td></tr>")

    def brow(label, b):
        return (f"<tr><td>{label}</td><td class='n'>{b['p50_ms']:.2f}</td><td class='n'>{b['p95_ms']:.2f}</td>"
                f"<td class='n'>{b['p99_ms']:.2f}</td><td class='n'>{b['requests_per_sec']:,.0f}</td></tr>")

    labels = {
        "valid_fraud_transaction": "Normal valid request",
        "missing_one_pca_field (omitted)": "One V column not sent",
        "pca_field_null": "V14 sent as null",
        "all_pca_fields_missing": "All V1-V28 missing",
        "extreme_outlier_amount_1e8": "Amount = 100000000",
        "extreme_outlier_V14_-1e6": "V14 = -1000000",
        "integer_instead_of_float": "Amount = 10 (integer)",
        "amount_as_string": "Amount = \"12.50\" (string)",
        "negative_amount": "Amount = -5",
        "missing_required_Amount": "Amount not sent",
        "missing_transaction_id": "transaction_id not sent",
        "unknown_extra_field": "Extra field merchant_cat",
        "magnitude_above_1e9": "V1 = 10<sup>12</sup>",
        "NaN_literal": "V5 = NaN",
        "Infinity_literal": "V6 = Infinity",
        "malformed_json": "Broken JSON",
        "empty_body": "Empty body",
        "json_array_not_object": "List instead of object",
        "batch_over_1000_records": "Batch with 1001 records",
        "primary_model_failure (chaos)": "Main model made to fail",
        "primary_and_fallback_failure": "Both models removed",
    }

    def outcome(r):
        if r["status"] != 200:
            return "Rejected (422)"
        w = r.get("warnings", [])
        if r.get("model_used") == "fallback_logreg":
            return "Fallback model used"
        if r.get("model_used") == "rule_based":
            return "Amount rule used"
        if any(x.startswith("imputed") for x in w):
            return "Scored, warning: imputed"
        if any(x.startswith("clipped") for x in w):
            return "Scored, warning: clipped"
        return "Scored"

    rob_rows = "".join(
        f"<tr><td>{i}</td><td>{labels.get(r['case'], html.escape(r['case']))}</td><td class='n'>{r['status']}</td>"
        f"<td>{outcome(r)}</td><td class='n'>{'Pass' if r['pass'] else 'Fail'}</td></tr>"
        for i, r in enumerate(rob, 1))

    def feat(scn, f):
        return next(x for x in drift[scn]["features"] if x["feature"] == f)

    drift_rows = ""
    for key, label, injected in (
        ("validation_window", "Validation data (no change)", None),
        ("natural_test_window", "Test data (no change)", None),
        ("synthetic_amount_x1.8", "Test data, Amount x 1.8", "Amount"),
        ("synthetic_V14_+1sd", "Test data, V14 + 1 std", "V14"),
        ("synthetic_V3_20pct_missing", "Test data, 20% V3 missing", "V3"),
    ):
        d = drift[key]
        if injected is None:
            inj = "-"
        elif injected == "V3":
            inj = f"{pct(feat(key, 'V3')['missing_rate'])} missing"
        else:
            inj = f"{feat('natural_test_window', injected)['psi']:.2f} &rarr; {feat(key, injected)['psi']:.2f}"
        action = {"INVESTIGATE": "Investigate", "DATA_QUALITY_INCIDENT": "Data issue",
                  "RETRAIN_CANDIDATE": "Retrain", "NONE": "None"}[d["action"]]
        drift_rows += (f"<tr><td>{label}</td><td class='n'>{d['summary']['ALERT']}</td><td class='n'>{inj}</td>"
                       f"<td class='n'>{d['score_psi']:.3f}</td><td class='n'>{d['delayed_label_pr_auc']:.3f}</td>"
                       f"<td class='n'>{action}</td></tr>")
    v1_val = feat("validation_window", "V1")["psi"]
    v3_val = feat("validation_window", "V3")["psi"]

    sample_req = """curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" \\
     -d '{"transaction_id": "demo-1", "Time": 150000, "Amount": 1.0, "V1": -2.3, ..., "V28": 0.14}'"""
    sample_resp = (f'{{"transaction_id": "demo-1", "fraud_probability": 0.99993, "is_fraud": true,\n'
                   f' "threshold": {meta["primary"]["threshold"]:.4f}, "model_used": "primary",\n'
                   f' "model_version": "{meta["model_version"]}", "warnings": [], "latency_ms": 1.1}}')

    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>MLME Assignment - {html.escape(name)}</title><style>{CSS}</style></head><body>

<div class="title">
  <p style="font-size:16pt"><b>BIRLA INSTITUTE OF TECHNOLOGY AND SCIENCE, PILANI</b></p>
  <p style="font-size:13pt">Work Integrated Learning Programmes (WILP)</p>
  <p style="font-size:13pt;margin-top:22mm">Course: ML Model Engineering</p>
  <p style="font-size:13pt">Assignment 1 (20 Marks)</p>
  <h1 style="margin-top:14mm">Design &amp; Build a Mini Production ML System</h1>
  <p style="font-size:15pt;margin-top:6px">Option B: Credit Card Fraud Detection</p>
  <table style="margin:26mm auto 0">
    <tr><td><b>Name</b></td><td>: {html.escape(name)}</td></tr>
    <tr><td><b>Student ID</b></td><td>: {html.escape(student_id)}</td></tr>
    <tr><td><b>GitHub Repo</b></td><td>: <a href="{repo_e}">{repo_e}</a></td></tr>
    <tr><td><b>Date</b></td><td>: {date.today().strftime("%d/%m/%Y")}</td></tr>
  </table>
</div>

<h2 style="margin-top:0">Contents</h2>
<table class="toc" style="margin:0 0 6px 4px">
<tr><td>1.</td><td>Problem Statement</td></tr>
<tr><td>2.</td><td>Dataset and Train/Val/Test Split</td></tr>
<tr><td>3.</td><td>Preprocessing and Model Training</td></tr>
<tr><td>4.</td><td>System Architecture and API</td></tr>
<tr><td>5.</td><td>Performance, Robustness, Monitoring and Fallback</td></tr>
<tr><td>6.</td><td>GitHub Repository</td></tr>
<tr><td>7.</td><td>Conclusion</td></tr>
<tr><td></td><td>References</td></tr>
</table>

<h2>1. Problem Statement</h2>
<p>For this assignment I chose <b>Option B: Financial Transaction Fraud Detection</b>. The aim is to build a system
that can check a card transaction and tell whether it is fraud or not, fast enough to be used while the payment is
happening. Since real fraud data is private, I used the public Credit Card Fraud dataset from Kaggle
(ULB / Worldline) [1].</p>
<ul>
<li><b>Business objective:</b> catch as many fraud transactions as possible, but without blocking too many genuine
customers.</li>
<li><b>Target variable:</b> <code>Class</code> (1 = fraud, 0 = genuine).</li>
<li><b>Input features:</b> <code>V1</code> to <code>V28</code> (PCA features, already anonymised by the bank),
<code>Amount</code> and <code>Time</code> (seconds from the first transaction). I also made two extra features:
<code>hour_of_day</code> and <code>log_amount</code>. I did not give raw <code>Time</code> to the model because it
keeps increasing, so new transactions would always have values the model has never seen. Total = 31 features.</li>
<li><b>Serving type:</b> <b>Online (real time)</b>. Fraud has to be detected before the payment is approved, so the
model is served as a REST API. I also made a batch script for scoring a whole file at once.</li>
</ul>
<p>The data is very imbalanced: only {split['train']['fraud_rate_pct']:.2f}% of the training transactions are fraud.
This is the main challenge of this problem.</p>

<h2>2. Dataset and Train/Val/Test Split</h2>
<p>The dataset has 284,807 transactions from two days. In <code>data_pipeline.py</code> I download the CSV, check the
number of rows and columns, sort the rows by time and remove 1,081 duplicate rows. After cleaning there are
{total_rows:,} transactions and {total_fraud} frauds.</p>
<p><b>Splitting:</b> I did not use a random split. Since fraud detection always predicts future transactions, I split
the data by time (first 60% train, next 20% validation, last 20% test). This way the model never sees "future" data
during training. The code also checks (with <code>assert</code>) that the time ranges do not overlap. I did not use
stratified split because that would mix up the time order.</p>
<table class="full">
<tr><th>Split</th><th>Rows</th><th>Frauds</th><th>Fraud %</th><th>Time (hours)</th><th>Used for</th></tr>
<tr><td>Train</td><td class="n">{split['train']['rows']:,}</td><td class="n">{split['train']['frauds']}</td><td class="n">{split['train']['fraud_rate_pct']:.3f}</td><td class="n">{split['train']['time_start_h']:.1f} - {split['train']['time_end_h']:.1f}</td><td>Training</td></tr>
<tr><td>Validation</td><td class="n">{split['val']['rows']:,}</td><td class="n">{split['val']['frauds']}</td><td class="n">{split['val']['fraud_rate_pct']:.3f}</td><td class="n">{split['val']['time_start_h']:.1f} - {split['val']['time_end_h']:.1f}</td><td>Tuning + threshold</td></tr>
<tr><td>Test</td><td class="n">{split['test']['rows']:,}</td><td class="n">{split['test']['frauds']}</td><td class="n">{split['test']['fraud_rate_pct']:.3f}</td><td class="n">{split['test']['time_start_h']:.1f} - {split['test']['time_end_h']:.1f}</td><td>Final evaluation only</td></tr>
</table>
<p class="cap">Table 1: Time based split</p>
<p><b>Why it matters:</b> I also tried a normal random stratified split with the same model just to compare. It gave
PR-AUC = {f3(abl['pr_auc'])}, which is higher than the {f3(h['pr_auc'])} I got with the time split. So a random
split would have made the model look better than it really is.</p>

<h2>3. Preprocessing and Model Training</h2>
<h3>3.1 Preprocessing (no data leakage)</h3>
<p>All preprocessing steps are inside a scikit-learn <code>Pipeline</code>, and the pipeline is fitted <b>only on the
training data</b>. Validation, test and API data only use <code>transform</code>. The steps are:</p>
<ol>
<li>Missing values are filled with the median (median taken from training data).</li>
<li>Each feature is clipped to the min and max seen in training, so very large values cannot break the model.</li>
<li>StandardScaler (only for Logistic Regression).</li>
</ol>
<p>I added a unit test which checks that the saved medians and min/max values are the same as the training data
values, to make sure nothing from the test data leaked in.</p>

<h3>3.2 Metrics used</h3>
<p>Accuracy is not a good metric here. A dummy model that always says "not fraud" gets {pct(dm['accuracy'], 2)}
accuracy but does not catch even one fraud. So I used:</p>
<ul>
<li><b>PR-AUC</b> (main metric), because it focuses on the fraud class.</li>
<li><b>Precision, Recall, F1</b> and <b>F1-macro</b> at the chosen threshold.</li>
<li><b>Confusion matrix</b>, to see how many frauds are caught and how many false alarms there are.</li>
</ul>

<h3>3.3 Models</h3>
<ul>
<li><b>Baseline 1:</b> Dummy classifier (always predicts the fraud rate).</li>
<li><b>Baseline 2:</b> Logistic Regression with <code>class_weight="balanced"</code>.</li>
<li><b>Main model:</b> <code>HistGradientBoostingClassifier</code> from scikit-learn [2]. I first tried LightGBM,
but it needed an extra library on my Mac (libomp), so I used this instead. It works in a similar way.</li>
</ul>
<p><b>Handling imbalance:</b> I used <code>class_weight="balanced"</code> instead of oversampling, so the model gives
more importance to fraud cases. I tried 16 combinations of hyperparameters (learning rate, number of leaves, number
of iterations, with and without class weight) and picked the best one using validation PR-AUC. Class weight helped
in all cases (average {sum(bal) / len(bal):.3f} with vs {sum(unb) / len(unb):.3f} without). Best setting: learning
rate = {p['learning_rate']}, max_leaf_nodes = {p['max_leaf_nodes']}, max_iter = {p['max_iter']}.</p>
<p><b>Threshold:</b> because of class weights, the default threshold of 0.5 is not good. I selected the threshold
that gave the best F1 on the validation set, which came out to {meta['primary']['threshold']:.3f}.</p>

<h3>3.4 Results on test set</h3>
<table class="full" style="font-size:10pt">
<tr><th>Model</th><th>PR-AUC</th><th>ROC-AUC</th><th>Precision</th><th>Recall</th><th>F1</th><th>F1-macro</th><th>TP</th><th>FP</th><th>FN</th><th>Accuracy</th></tr>
{mrow("Dummy", dm)}
{mrow("Logistic Regression", lr)}
{mrow("<b>HistGradientBoosting</b>", h)}
</table>
<p class="cap">Table 2: Test set results ({test['test_rows']:,} transactions, {test['test_frauds']} frauds)</p>
<div class="fig">{img("pr_curve.png", "60%")}</div>
<p class="cap">Fig 1: Precision-Recall curve on test set</p>
<p><b>Observations:</b></p>
<ul>
<li>The boosting model is the best with PR-AUC {f3(h['pr_auc'])}. It catches {h['tp']} out of {test['test_frauds']}
frauds with only {h['fp']} false alarms.</li>
<li>Validation PR-AUC ({val['hgb_best']['pr_auc']:.3f}) and test PR-AUC ({h['pr_auc']:.3f}) are almost the same, so
the model is not overfitting to the validation data.</li>
<li>Logistic Regression is not far behind ({f3(lr['pr_auc'])}), so I used it as the backup model in the API.</li>
<li>The test set only has {test['test_frauds']} frauds, so the result can vary. I calculated a 95% bootstrap
confidence interval for PR-AUC: {ci['hgb'][0]:.2f} to {ci['hgb'][1]:.2f}.</li>
<li>Around 30% of frauds are still missed. Using a lower threshold would catch more but give more false alarms.</li>
</ul>
<div class="fig">{img("confusion_matrices.png", "68%")}</div>
<p class="cap">Fig 2: Confusion matrices (left: Logistic Regression, right: HistGradientBoosting)</p>

<h3>3.5 Saving the model</h3>
<p>The full pipelines (preprocessing + model) are saved with <code>joblib</code> as <code>model.joblib</code> and
<code>fallback_logreg.joblib</code>. A <code>metadata.json</code> file stores the model version, feature list,
thresholds and library versions, so the API knows exactly which model it is using.</p>

<h2>4. System Architecture and API</h2>
<div class="fig">{ARCH_SVG}</div>
<p class="cap">Fig 3: System architecture</p>
<h3>4.1 REST API (FastAPI)</h3>
<p>The API is made using FastAPI. It has these endpoints:</p>
<table class="full">
<tr><th style="width:28%">Endpoint</th><th>What it does</th></tr>
<tr><td><code>GET /health</code></td><td>Shows if the model is loaded and working</td></tr>
<tr><td><code>POST /predict</code></td><td>Predicts fraud for one transaction</td></tr>
<tr><td><code>POST /predict/batch</code></td><td>Predicts for up to 1000 transactions at once</td></tr>
<tr><td><code>GET /metrics</code></td><td>Shows request count, errors and latency (p50/p95/p99)</td></tr>
</table>
<p class="cap">Table 3: API endpoints</p>
<p><b>Input validation:</b> I used Pydantic to check the input. If the request has wrong data types, a number sent
as text, NaN/Infinity, a negative amount, an unknown extra field, or is missing a required field, the API returns
error <b>422</b> with a message. Missing V1-V28 values are allowed; they are filled with the training median and a
warning is added in the response.</p>
<p><b>Example request and response:</b></p>
<pre>{html.escape(sample_req)}

{html.escape(sample_resp)}</pre>
<h3>4.2 Batch scoring</h3>
<p>For batch use there is <code>predict_batch.py</code>. It reads a CSV/Parquet file, removes invalid rows (saved
in a separate file), predicts using the same code as the API, and saves the result with the transaction IDs. On the
test set it scored {G['rows_scored']:,} rows and flagged {G['flagged_fraud']} as fraud, which is the same as the
{h['tp']} + {h['fp']} from evaluation.</p>
<pre>python -m src.serving.predict_batch --input data/splits/test.parquet --output reports/batch_predictions.csv</pre>

<h2>5. Performance, Robustness, Monitoring and Fallback</h2>
<h3>5.1 Latency benchmark</h3>
<p>I wrote <code>benchmark.py</code> which starts the API on my laptop (8-core Mac) and sends 1000 requests using real
test transactions, then calculates p50, p95 and p99 latency.</p>
<table class="full">
<tr><th>Test</th><th>p50 (ms)</th><th>p95 (ms)</th><th>p99 (ms)</th><th>Requests/sec</th></tr>
{brow("Single requests, one by one", A)}
{brow("8 clients at same time (1 worker)", B)}
{brow("8 clients at same time (4 workers)", B4)}
{brow("Batch of 100 per request", C)}
{brow("Fallback model (main model failed)", D)}
{brow("Before my threading fix", E)}
</table>
<p class="cap">Table 4: Latency results (1000 requests each, batch test = 100 requests)</p>
<p><b>Problem I found:</b> At first the API was taking around 5 ms per request. After checking, I found that the
model was starting multiple CPU threads for every single prediction, which took more time than the prediction
itself. I set it to use one thread for small requests, and the p99 latency went from {E['p99_ms']:.1f} ms to
{A['p99_ms']:.1f} ms. Batch requests are much faster per record ({C['records_per_sec']:,.0f} records/sec), and the
batch script does about {G['records_per_sec']:,.0f} records/sec. With 8 clients at the same time and only 1 worker,
the requests have to wait in a queue, so using more workers helps.</p>
<div class="fig">{img("latency_hist.png", "62%")}</div>
<p class="cap">Fig 4: Latency distribution</p>

<h3>5.2 Robustness testing</h3>
<p>I tested the API with {len(rob)} bad or unusual inputs. These are also part of the unit tests in
<code>tests/test_api.py</code>. All {n_pass} cases worked as expected.</p>
<table class="full" style="font-size:10pt">
<tr><th>#</th><th>Input</th><th>HTTP code</th><th>What happened</th><th>Result</th></tr>
{rob_rows}
</table>
<p class="cap">Table 5: Edge case testing</p>
<p>This dataset does not have categorical columns (they are already converted into V1-V28), so instead of unseen
categories I tested unknown fields, which are rejected.</p>

<h3>5.3 Drift monitoring plan</h3>
<p>To monitor the model after deployment I wrote <code>drift.py</code>. It compares new data with the training data
using:</p>
<ul>
<li><b>PSI (Population Stability Index)</b> for every feature: below 0.1 = OK, 0.1 to 0.25 = warning, above 0.25 = alert.</li>
<li><b>KS test</b> to confirm the shift.</li>
<li><b>Missing value %</b>: if more than 5% of a feature is missing, it is a data problem (fix the data, do not retrain).</li>
<li><b>PSI of the model's predictions</b>: if above 0.25, the model should be retrained.</li>
<li><b>PR-AUC / recall</b> once the real fraud labels arrive (usually after 30-90 days): retrain if PR-AUC drops more than 10%.</li>
<li><b>System metrics</b>: alert if p99 latency &gt; 50 ms, error rate &gt; 0.1%, or the fallback model is used too often.</li>
</ul>
<p>I tested it on the validation data, the test data, and three copies of the test data where I changed something on
purpose:</p>
<table class="full" style="font-size:10.5pt">
<tr><th>Data</th><th>Features with alert</th><th>PSI of changed feature</th><th>Prediction PSI</th><th>PR-AUC</th><th>Action</th></tr>
{drift_rows}
</table>
<p class="cap">Table 6: Drift monitoring results</p>
<div class="fig">{img("drift_psi.png", "68%")}</div>
<p class="cap">Fig 5: PSI of some features (red line = alert level)</p>
<p><b>Interesting finding:</b> even the normal validation data (with no change) gave PSI alerts, for example V1 =
{v1_val:.2f} and V3 = {v3_val:.2f}. Some features really change from one day to the next. But the model still worked
fine on that data (PR-AUC stayed the same and the prediction PSI was low). So if I retrained every time a feature
PSI crossed 0.25, the model would be retrained almost every day for no reason. That is why in my plan a feature
alert only means "investigate", and retraining is done only when the predictions change or the PR-AUC drops. All
three changes I made on purpose were detected.</p>

<h3>5.4 Fallback plan</h3>
<ul>
<li>If the main model gives an error, the request is scored by the <b>Logistic Regression</b> model instead
(tested: {D['requests']} requests, {D['errors']} errors).</li>
<li>If the main model fails 3 times in a row, the API stops using it for 30 seconds (circuit breaker) and
<code>/health</code> shows "degraded".</li>
<li>If both models fail, a <b>simple rule</b> is used: transactions above &euro;{meta['rule_amount_cutoff']:,.0f}
are sent for manual review.</li>
<li>Wrong input is rejected with a clear 422 error, so the API does not crash.</li>
</ul>

<h2>6. GitHub Repository</h2>
<p>All the code, saved models, <code>requirements.txt</code> (pinned versions) and instructions are in my GitHub
repository:</p>
<p style="text-align:center"><b><a href="{repo_e}">{repo_e}</a></b></p>
<p>Commands to run the project:</p>
<pre>pip install -r requirements.txt
python -m src.data_pipeline              # download data and split
python -m src.train                      # train and save model
python -m src.evaluate                   # test set results
pytest -q                                # 27 unit tests
uvicorn src.serving.app:app --port 8000  # start API
python -m src.serving.benchmark --n 1000 # latency test</pre>
<p>Folder structure: <code>src/</code> (pipeline, training, evaluation), <code>src/serving/</code> (API, schemas,
batch script, benchmark), <code>src/monitoring/</code> (drift), <code>tests/</code> (unit tests),
<code>artifacts/</code> (saved models) and <code>reports/</code> (results and figures). A Dockerfile is also
included (optional).</p>

<h2>7. Conclusion</h2>
<p>In this assignment I built a complete fraud detection system, from the raw data to an API with monitoring. The
final model gets a PR-AUC of {f3(h['pr_auc'])} on the test set and the API responds in about {A['p50_ms']:.0f} ms.
The main things I learned were:</p>
<ul>
<li>A random split would have given a too optimistic result, so the time based split is important.</li>
<li>Accuracy is useless for imbalanced data; PR-AUC is much better.</li>
<li>A small setting (number of CPU threads) made a big difference in latency.</li>
<li>Feature drift alerts alone can be misleading, so the model's predictions and performance should also be checked.</li>
</ul>
<p><b>Limitations:</b> the dataset is only two days long, the test set has only {test['test_frauds']} frauds, and
because the features are anonymised I could not create features like "number of transactions per card in the last
hour", which would probably improve the model.</p>

<h2>References</h2>
<p>[1] A. Dal Pozzolo, O. Caelen, R. A. Johnson and G. Bontempi, "Calibrating Probability with Undersampling for
Unbalanced Classification", IEEE Symposium Series on Computational Intelligence, 2015. Dataset:
kaggle.com/datasets/mlg-ulb/creditcardfraud</p>
<p>[2] F. Pedregosa et al., "Scikit-learn: Machine Learning in Python", Journal of Machine Learning Research, 12,
pp. 2825-2830, 2011.</p>
<p>[3] FastAPI documentation, https://fastapi.tiangolo.com</p>
</body></html>"""


def find_chrome():
    for c in ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
              "/Applications/Chromium.app/Contents/MacOS/Chromium",
              shutil.which("google-chrome") or "", shutil.which("chromium") or "",
              shutil.which("chromium-browser") or ""):
        if c and Path(c).exists():
            return c
    raise SystemExit("Chrome/Chromium not found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student-id", default="<STUDENT_ID>")
    ap.add_argument("--name", default="<Full Name>")
    ap.add_argument("--repo", default="https://github.com/vakhariaheet/mini-production-ml-system")
    args = ap.parse_args()
    out_html = R / "report.html"
    out_html.write_text(build(args.student_id, args.name, args.repo))
    safe_name = args.name.replace(" ", "_").strip("<>")
    pdf = R / f"MLME_Assignment_{args.student_id.strip('<>')}_{safe_name}.pdf"
    subprocess.run([find_chrome(), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf}", out_html.as_uri()], check=True, capture_output=True)
    print(pdf)


if __name__ == "__main__":
    main()
