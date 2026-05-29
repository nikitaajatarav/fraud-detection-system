"""
reporter.py — Generate a text/HTML summary report of the AutoML run.
"""

import os
import datetime
import pandas as pd

from fraud_detection_automl.config import REPORT_DIR
from fraud_detection_automl.logger import get_logger

logger = get_logger("reporter")


def generate_report(
    leaderboard: pd.DataFrame,
    best_model_name: str,
    test_metrics: dict,
    plot_paths: list[str],
) -> str:
    """
    Write an HTML report summarising the AutoML run.

    Returns
    -------
    Path to the generated HTML file.
    """
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # ── Leaderboard HTML ──────────────────────────────────────────────────────
    lb_html = leaderboard.to_html(index=False, border=1, classes="table")

    # ── Metrics table ─────────────────────────────────────────────────────────
    metrics_rows = "".join(
        f"<tr><td>{k}</td><td><b>{v}</b></td></tr>"
        for k, v in test_metrics.items()
    )

    # ── Embedded images ───────────────────────────────────────────────────────
    img_tags = ""
    for path in plot_paths:
        if os.path.exists(path):
            fname = os.path.basename(path)
            img_tags += (
                f'<div style="margin:10px 0;">'
                f'<p><b>{fname}</b></p>'
                f'<img src="{path}" style="max-width:700px;"/>'
                f'</div>'
            )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <title>Fraud Detection AutoML Report</title>
  <style>
    body  {{ font-family: Arial, sans-serif; margin: 40px; color: #222; }}
    h1    {{ color: #1a237e; }}
    h2    {{ color: #283593; border-bottom: 1px solid #ccc; padding-bottom: 4px; }}
    table {{ border-collapse: collapse; width: 100%; margin-bottom: 20px; }}
    th, td{{ border: 1px solid #bbb; padding: 6px 12px; text-align: left; }}
    th    {{ background: #e8eaf6; }}
    .badge{{ background:#1a237e; color:#fff; padding:2px 8px; border-radius:4px; }}
  </style>
</head>
<body>
  <h1>🔍 Fraud Detection AutoML — Summary Report</h1>
  <p>Generated: {timestamp}</p>

  <h2>Best Model</h2>
  <p><span class="badge">{best_model_name}</span></p>

  <h2>Test Set Metrics</h2>
  <table>
    <tr><th>Metric</th><th>Value</th></tr>
    {metrics_rows}
  </table>

  <h2>AutoML Leaderboard</h2>
  {lb_html}

  <h2>Visualisations</h2>
  {img_tags}
</body>
</html>"""

    path = os.path.join(REPORT_DIR, "automl_report.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(html)

    logger.info("Report saved → %s", path)
    return path
