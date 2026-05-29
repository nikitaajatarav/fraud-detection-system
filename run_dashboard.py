"""
run_dashboard.py
Writes Streamlit credentials (suppresses email prompt) then launches the dashboard.
"""
import os
import pathlib
import subprocess
import sys

# ── Write credentials to suppress the email prompt ───────────────────────────
creds_dir = pathlib.Path.home() / ".streamlit"
creds_dir.mkdir(parents=True, exist_ok=True)
creds_file = creds_dir / "credentials.toml"
if not creds_file.exists():
    creds_file.write_text('[general]\nemail = ""\n')
    print(f"Created {creds_file}")

# ── Launch Streamlit ──────────────────────────────────────────────────────────
dashboard = os.path.join(os.path.dirname(__file__),
                         "fraud_detection_automl", "dashboard.py")

cmd = [
    sys.executable, "-m", "streamlit", "run", dashboard,
    "--server.port", "8501",
    "--server.headless", "true",
    "--browser.gatherUsageStats", "false",
]

print("Starting dashboard at http://localhost:8501 ...")
subprocess.run(cmd)
