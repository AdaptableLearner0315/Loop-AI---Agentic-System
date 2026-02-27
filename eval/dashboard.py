"""Eval dashboard — generates an HTML report from evaluation results.

Renders score trends, per-category breakdowns, latency distribution,
and failure drill-down into a self-contained HTML file.

Usage:
    python eval/dashboard.py                        # Generate from latest results
    python eval/dashboard.py --output report.html   # Custom output path
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

RESULTS_DIR = Path(__file__).parent / "results"


def load_reports(results_dir: Path = RESULTS_DIR) -> List[Dict[str, Any]]:
    """Load all eval and weekly reports."""
    reports = []

    for pattern in ["eval_report.json", "weekly_report_*.json"]:
        for path in sorted(results_dir.glob(pattern)):
            try:
                with open(path) as f:
                    data = json.load(f)
                    data["_source"] = path.name
                    reports.append(data)
            except Exception:
                pass

    return reports


def generate_html(reports: List[Dict[str, Any]]) -> str:
    """Generate a self-contained HTML dashboard from reports."""
    # Extract latest eval report
    eval_reports = [r for r in reports if r.get("_source", "").startswith("eval_")]
    weekly_reports = [r for r in reports if r.get("_source", "").startswith("weekly_")]

    latest_eval = eval_reports[-1] if eval_reports else None
    latest_weekly = weekly_reports[-1] if weekly_reports else None

    now = datetime.now().strftime("%Y-%m-%d %H:%M")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Voice Agent Eval Dashboard</title>
<style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
           margin: 0; padding: 20px; background: #f5f5f5; color: #333; }}
    h1 {{ color: #1a1a2e; border-bottom: 2px solid #16213e; padding-bottom: 10px; }}
    h2 {{ color: #16213e; margin-top: 30px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
             gap: 16px; margin: 16px 0; }}
    .card {{ background: white; border-radius: 8px; padding: 20px;
             box-shadow: 0 1px 3px rgba(0,0,0,0.12); }}
    .card .label {{ font-size: 12px; color: #666; text-transform: uppercase; letter-spacing: 1px; }}
    .card .value {{ font-size: 28px; font-weight: 700; margin: 4px 0; }}
    .card .subtext {{ font-size: 13px; color: #888; }}
    .pass {{ color: #27ae60; }}
    .fail {{ color: #e74c3c; }}
    .warn {{ color: #f39c12; }}
    table {{ width: 100%; border-collapse: collapse; background: white;
             border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.12); }}
    th {{ background: #16213e; color: white; padding: 10px 12px; text-align: left; font-size: 13px; }}
    td {{ padding: 8px 12px; border-bottom: 1px solid #eee; font-size: 13px; }}
    tr:hover {{ background: #f8f9fa; }}
    .alert {{ padding: 10px 16px; border-radius: 6px; margin: 8px 0; font-size: 13px; }}
    .alert-critical {{ background: #ffeaea; border-left: 4px solid #e74c3c; }}
    .alert-warning {{ background: #fff8e1; border-left: 4px solid #f39c12; }}
    .bar {{ height: 18px; border-radius: 4px; display: inline-block; }}
    .bar-fill {{ background: #3498db; height: 100%; border-radius: 4px; }}
    .section {{ margin-bottom: 32px; }}
    .footer {{ text-align: center; color: #999; font-size: 12px; margin-top: 40px; }}
</style>
</head>
<body>
<h1>Voice Agent Evaluation Dashboard</h1>
<p style="color:#666">Generated: {now}</p>
"""

    # --- CI/CD Eval Summary ---
    if latest_eval:
        passed = latest_eval.get("passed", False)
        total = latest_eval.get("total_cases", 0)
        status_class = "pass" if passed else "fail"
        status_text = "PASSED" if passed else "FAILED"

        html += f"""
<div class="section">
<h2>CI/CD Evaluation Gate</h2>
<div class="grid">
    <div class="card">
        <div class="label">Status</div>
        <div class="value {status_class}">{status_text}</div>
        <div class="subtext">{total} test cases</div>
    </div>
"""
        # Score cards
        agg = latest_eval.get("aggregate_scores", {})
        for key, label in [
            ("tc_tool_selection", "Tool Selection"),
            ("tc_parameter_accuracy", "Param Accuracy"),
            ("tj_answer_correctness", "Correctness"),
            ("tj_overall_satisfaction", "Satisfaction"),
        ]:
            val = agg.get(key, 0)
            cls = "pass" if val >= 4.0 else ("warn" if val >= 3.5 else "fail")
            html += f"""
    <div class="card">
        <div class="label">{label}</div>
        <div class="value {cls}">{val:.2f}</div>
        <div class="subtext">Target: ≥4.0</div>
    </div>
"""
        html += "</div>\n"

        # Threshold checks
        thresholds = latest_eval.get("threshold_results", {})
        if thresholds:
            html += "<h3>Threshold Checks</h3>\n<table><tr><th>Check</th><th>Result</th></tr>\n"
            for check, passed in thresholds.items():
                cls = "pass" if passed else "fail"
                icon = "PASS" if passed else "FAIL"
                html += f'<tr><td>{check}</td><td class="{cls}">{icon}</td></tr>\n'
            html += "</table>\n"

        # Latency
        lat = latest_eval.get("latency_stats", {})
        if lat:
            html += """<h3>Latency</h3><div class="grid">\n"""
            for key in ["p50_ms", "p90_ms", "p99_ms", "mean_ms"]:
                val = lat.get(key, 0)
                html += f"""
    <div class="card">
        <div class="label">{key.replace('_', ' ').upper()}</div>
        <div class="value">{val:.0f}</div>
        <div class="subtext">milliseconds</div>
    </div>
"""
            html += "</div>\n"

        # Failures
        failures = latest_eval.get("failures", [])
        if failures:
            html += f"<h3>Critical Failures ({len(failures)})</h3>\n"
            for f in failures:
                html += f'<div class="alert alert-critical">{f}</div>\n'

        # Per-case table
        cases = latest_eval.get("case_results", [])
        if cases:
            html += """<h3>Per-Case Results</h3>
<table>
<tr><th>ID</th><th>Utterance</th><th>Tier</th><th>Topic</th><th>Latency</th><th>Response</th></tr>
"""
            for c in cases[:50]:
                tier = c.get("tier_actual", "")
                tier_match = "pass" if c.get("tier_actual") == c.get("tier_expected") else "warn"
                resp = c.get("response", "")[:80]
                lat = c.get("latency_ms", 0)
                html += f"""<tr>
    <td>{c.get('case_id', '')}</td>
    <td>{c.get('utterance', '')[:50]}</td>
    <td class="{tier_match}">{tier}</td>
    <td>{c.get('topic_actual', '')}</td>
    <td>{lat:.0f}ms</td>
    <td>{resp}</td>
</tr>\n"""
            html += "</table>\n"

        html += "</div>\n"

    # --- Weekly Monitoring ---
    if latest_weekly:
        html += """<div class="section"><h2>Weekly Monitoring</h2>\n"""

        alerts = latest_weekly.get("alerts", [])
        if alerts:
            html += f"<h3>Alerts ({len(alerts)})</h3>\n"
            for a in alerts:
                cls = "alert-critical" if a["level"] == "critical" else "alert-warning"
                html += f'<div class="alert {cls}">{a["message"]}</div>\n'
        else:
            html += '<div class="alert" style="background:#e8f5e9;border-left:4px solid #27ae60">No alerts — all metrics within thresholds.</div>\n'

        # Scores
        tj = latest_weekly.get("trajectory_scores", {})
        if tj:
            html += '<div class="grid">\n'
            for key, val in tj.items():
                cls = "pass" if val >= 4.0 else ("warn" if val >= 3.5 else "fail")
                html += f"""
    <div class="card">
        <div class="label">{key.replace('_', ' ').title()}</div>
        <div class="value {cls}">{val:.2f}</div>
    </div>
"""
            html += "</div>\n"

        html += "</div>\n"

    # No data
    if not latest_eval and not latest_weekly:
        html += """
<div class="card" style="text-align:center;padding:40px">
    <div class="label">No Data</div>
    <div class="value" style="font-size:18px;color:#999">Run eval/run_eval.py to generate evaluation data</div>
</div>
"""

    html += f"""
<div class="footer">Voice Agent Eval Dashboard | {now}</div>
</body>
</html>"""

    return html


def main():
    parser = argparse.ArgumentParser(description="Generate eval dashboard HTML")
    parser.add_argument("--output", type=str, default=None, help="Output HTML path")
    args = parser.parse_args()

    reports = load_reports()
    print(f"Loaded {len(reports)} report files")

    html = generate_html(reports)

    output_path = args.output or str(RESULTS_DIR / "dashboard.html")
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(html)
    print(f"Dashboard saved: {output_path}")
    print(f"Open in browser: file://{Path(output_path).resolve()}")


if __name__ == "__main__":
    main()
