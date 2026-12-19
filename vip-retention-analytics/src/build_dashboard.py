"""
Build dashboard/index.html from reports/kpi_summary.json (data is embedded, so the
page works offline and on GitHub Pages).

Run:  python src/build_dashboard.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
data = json.loads((ROOT / "reports" / "kpi_summary.json").read_text())
template = (ROOT / "src" / "dashboard_template.html").read_text()
out = ROOT / "dashboard" / "index.html"
out.parent.mkdir(exist_ok=True)
out.write_text(template.replace("/*__DATA__*/null", json.dumps(data)))
print(f"wrote {out}")
