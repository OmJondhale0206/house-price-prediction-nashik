"""
run_all.py — One-command bootstrap: generate data → train models → test inference → launch dashboard
"""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parent
SRC = ROOT / "src"

steps = [
    ("Generate Housing Dataset", [sys.executable, str(SRC / "generate_data.py")]),
    ("Train Regression Models",  [sys.executable, str(SRC / "train_models.py")]),
    ("Sample Property Valuation", [sys.executable, str(SRC / "predict.py")]),
]

for label, cmd in steps:
    print(f"\n{'━'*55}\n  ▶  {label}\n{'━'*55}")
    res = subprocess.run(cmd, cwd=ROOT)
    if res.returncode != 0:
        print(f"  ✗ Failed: {label}")
        sys.exit(1)
    print(f"  ✓ Done: {label}")

print(f"\n{'━'*55}")
print("  ▶  Launching Dashboard  →  http://127.0.0.1:8050")
print(f"{'━'*55}\n")
subprocess.run([sys.executable, str(SRC / "dashboard.py")], cwd=ROOT)
