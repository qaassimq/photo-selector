"""Run the real scoring pipeline against a folder and print a ranked report.

Usage: python tools/run_folder.py <folder> [criteria_set_id]
Uses default settings (real OpenCLIP backend, project data/cache DB) so the run
is also visible in the web UI afterward.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from app.config import settings
from app.persistence.db import connect
from app.jobs.manager import JobManager
from app.export.export import load_run_results
from app.jobs.device import select_device
from app.scoring.semantic_scorer import _openclip_available

folder = sys.argv[1]
set_id = sys.argv[2] if len(sys.argv) > 2 else None

settings.ensure_dirs()
print(f"device={select_device(settings.device)}  openclip_available={_openclip_available()}  "
      f"backend={settings.clip_backend}  model={settings.clip_model}/{settings.clip_pretrained}",
      flush=True)

db = connect(settings.db_path)
mgr = JobManager(db)

t0 = time.time()
run_id = mgr.run_sync(folder, set_id)
dt = time.time() - t0

data = load_run_results(db, run_id)
meta = db.conn.execute("SELECT status, total, processed, message FROM runs WHERE id=?", (run_id,)).fetchone()
print(f"\nrun_id={run_id}  status={meta['status']}  processed={meta['processed']}/{meta['total']}  "
      f"elapsed={dt:.1f}s  ({(meta['processed'] or 1)/dt:.1f} img/s)", flush=True)
print(f"counts: total={data['counts']['total']}  shortlisted={data['counts']['shortlisted']}  "
      f"gated={data['counts']['gated']}\n", flush=True)

# criterion id -> short label
labels = {c["id"]: c["name"] for c in data["criteria"]["criteria"]}

def cell(im, cid):
    for c in im["criteria"]:
        if c["criterion_id"] == cid:
            return c["effective_sub"]
    return None

crit_ids = [c["id"] for c in data["criteria"]["criteria"] if c["enabled"]]
header = "rank  overall  " + "  ".join(f"{labels[c][:10]:>10}" for c in crit_ids) + "   filename"
print("TOP 20 SHORTLIST")
print(header)
print("-" * len(header))
shown = [im for im in data["images"] if im["shortlisted"]][:20]
for im in shown:
    subs = "  ".join(f"{(cell(im,c) if cell(im,c) is not None else 0):>10.1f}" for c in crit_ids)
    print(f"{im['rank']:>4}  {im['overall']:>7.1f}  {subs}   {im['filename']}")

print("\nBOTTOM 5 (lowest overall, incl. gated)")
for im in sorted(data["images"], key=lambda x: x["overall"])[:5]:
    flag = " [GATED]" if im["gated"] else ""
    print(f"  {im['overall']:>6.1f}  {im['filename']}{flag}")
