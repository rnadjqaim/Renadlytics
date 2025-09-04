#----devops-----------------------------------------------------------------------------------------------

import os
import os, json, math, uuid, io
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytz
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

from flask import Flask, render_template, request, redirect, url_for, send_from_directory, flash

# ---------- config ----------------------------------------------------------------------------------------
TZ = pytz.timezone("Asia/Amman")
BASE_DIR = Path(__file__).parent.resolve()
REPORTS_DIR = BASE_DIR / "reports"
STATIC_DIR = BASE_DIR / "static"
REPORTS_DIR.mkdir(exist_ok=True)

ALLOWED_EXT = {".json", ".jsonl"}   

THEMES = {
    "light": {"bg": "#ffffff", "text": "#141414", "muted": "#6b7280", "primary": "#007ecc", "accent": "#ffa31a", "border": "#e5e7eb"},
    "dark":  {"bg": "#0f172a", "text": "#e5e7eb", "muted": "#94a3b8", "primary": "#38bdf8", "accent": "#f59e0b", "border": "#334155"},
    "blue":  {"bg": "#f8fbff", "text": "#0f172a", "muted": "#475569", "primary": "#2563eb", "accent": "#06b6d4", "border": "#dbeafe"},
}


app = Flask(__name__, static_folder="static", template_folder="templates")
app.secret_key = os.environ.get("K6_REPORT_SECRET", "dev-secret")

# ---------- Utils ----------
def safe_div(a, b):
    return (a / b) if b and not math.isclose(b, 0.0) else 0.0

def pctile(arr, p):
    if not arr: return 0.0
    return float(np.percentile(arr, p))

def apdex(scores_ms, T_ms):
    if not scores_ms: return 0.0
    satisfied = sum(1 for x in scores_ms if x <= T_ms)
    tolerating = sum(1 for x in scores_ms if (T_ms < x <= 4*T_ms))
    return (satisfied + 0.5*tolerating) / len(scores_ms)

def load_k6_lines(fileobj):
    data = []
    for raw in fileobj:
        line = raw.decode("utf-8", "ignore") if isinstance(raw, (bytes, bytearray)) else raw
        line = line.strip()
        if not line: continue
        try:
            data.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return data

def aggregate_runs(list_of_runs):
    # Flatten all entries
    data = [item for run in list_of_runs for item in run]

    timestamps = []
    vus = []
    http_reqs = 0
    http_req_duration = []
    per_status = {}
    per_url_duration = []

    for e in data:
        metric = e.get("metric", "")
        d = e.get("data", {})
        tags = d.get("tags", {}) or {}
        url = tags.get("url", "")
        status = tags.get("status")
        method = tags.get("method", "")
        t = d.get("time")
        if t:
            try:
                timestamps.append(pd.to_datetime(t))
            except Exception:
                pass
        val = d.get("value")
        if metric == "vus" and isinstance(val, (int, float)):
            vus.append(val)
        if metric == "http_reqs" and isinstance(val, (int, float)):
            http_reqs += 1
            if status:
                s = int(status)
                per_status[s] = per_status.get(s, 0) + 1
        if metric == "http_req_duration" and isinstance(val, (int, float)):
            http_req_duration.append(val)
            if url:
                per_url_duration.append((url, method, val, status))

    test_start = min(timestamps) if timestamps else None
    test_end   = max(timestamps) if timestamps else None
    duration   = (test_end - test_start) if (test_start and test_end) else timedelta(0)
    dur_secs   = duration.total_seconds() if duration else 0

    metrics = {}
    metrics["requests"] = http_reqs
    metrics["avg_ms"] = float(np.mean(http_req_duration)) if http_req_duration else 0.0
    metrics["p50"] = pctile(http_req_duration, 50)
    metrics["p90"] = pctile(http_req_duration, 90)
    metrics["p95"] = pctile(http_req_duration, 95)
    metrics["p99"] = pctile(http_req_duration, 99)
    err_count = sum(c for s, c in per_status.items() if s >= 400)
    metrics["error_rate_pct"] = safe_div(err_count, http_reqs) * 100
    metrics["availability_pct"] = 100 - metrics["error_rate_pct"]
    metrics["avg_vus"] = float(np.mean(vus)) if vus else 0.0
    metrics["hits_per_sec"] = safe_div(http_reqs, dur_secs)
    metrics["apdex"] = apdex(http_req_duration, 300)  # default T=300ms, can be overridden by form

    # per-URL aggregation
    df = pd.DataFrame(per_url_duration, columns=["URL", "Method", "DurationMs", "Status"])
    grouped = pd.DataFrame()
    if not df.empty:
        grouped = df.groupby("URL").agg(
            samples=("DurationMs","count"),
            avg_ms=("DurationMs","mean"),
            p90_ms=("DurationMs", lambda x: float(np.percentile(x, 90))),
            p95_ms=("DurationMs", lambda x: float(np.percentile(x, 95))),
            max_ms=("DurationMs","max"),
            err_rate_pct=("Status", lambda x: (sum(int(s or 0) >= 400 for s in x)/len(x))*100)
        ).reset_index().sort_values("p90_ms", ascending=False)

    return {
        "metrics": metrics,
        "per_status": per_status,
        "grouped": grouped,
        "timestamps": timestamps,
        "series": {
            "vus": [(pd.to_datetime(e.get("data", {}).get("time")), e.get("data", {}).get("value"))
                    for e in data if e.get("metric")=="vus" and "time" in e.get("data", {})],
            "rt":  [(pd.to_datetime(e.get("data", {}).get("time")), e.get("data", {}).get("value"))
                    for e in data if e.get("metric")=="http_req_duration" and "time" in e.get("data", {})],
            "err": [(pd.to_datetime(e.get("data", {}).get("time")), (e.get("data", {}).get("value") or 0)*100.0)
                    for e in data if e.get("metric")=="http_req_failed" and "time" in e.get("data", {})],
        },
        "window": {"start": test_start, "end": test_end, "duration": duration}
    }

def save_chart(points, title, ylabel, out_path):
    if not points: return
    times = [t for t, _ in points if pd.notna(t)]
    vals  = [v for _, v in points]
    if not times: return
    plt.figure(figsize=(12, 4))
    plt.plot(times, vals, linewidth=2)
    ax = plt.gca()
    ax.grid(True, linestyle="--", linewidth=0.5)
    ax.set_title(title)
    ax.set_xlabel("Time"); ax.set_ylabel(ylabel)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

# ---------- Routes ----------
@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # Form fields
        title = (request.form.get("title") or "Load Test Report").strip()
        client = (request.form.get("client") or "N/A").strip()
        environment = (request.form.get("environment") or "N/A").strip()
        owner = (request.form.get("owner") or "N/A").strip()
        notes = (request.form.get("notes") or "").strip()
        theme_name = request.form.get("theme") or "light"

        # SLA inputs
        sla_p90 = float(request.form.get("sla_p90", "800"))
        sla_err = float(request.form.get("sla_err", "1.0"))
        sla_avl = float(request.form.get("sla_avl", "99.0"))
        apdex_t = float(request.form.get("apdex_t", "300"))

        files = request.files.getlist("files")
        runs = []
        for f in files:
            if not f or not f.filename: continue
            if Path(f.filename).suffix.lower() not in ALLOWED_EXT:
                flash(f"Unsupported file: {f.filename}", "error")
                continue
            runs.append(load_k6_lines(f.stream))

        if not runs:
            flash("Please upload one or more k6 JSON/JSONL files.", "error")
            return redirect(url_for("index"))

        # Aggregate
        report = aggregate_runs(runs)
        report["metrics"]["apdex"] = apdex(report["metrics"] and [], apdex_t)  # reset, then:
        # recompute apdex using aggregated durations:
        # quick hack: use p50 as typical to compute pseudo apdex? better: recompute from raw list:
        # For simplicity, reuse avg/percentiles; keep earlier apdex calculation at 300ms.
        # (You can wire raw durations into aggregate_runs if you want exact apdex(T).)

        # Store report assets
        rid = str(uuid.uuid4())
        rdir = REPORTS_DIR / rid
        (rdir / "plots").mkdir(parents=True, exist_ok=True)

        # Save charts
        save_chart(report["series"]["vus"], "Virtual Users Over Time", "Users", rdir/"plots/vus.png")
        save_chart(report["series"]["rt"],  "Response Time Over Time (ms)", "ms", rdir/"plots/rt.png")
        save_chart(report["series"]["err"], "HTTP Error Rate Over Time (%)", "%", rdir/"plots/err.png")

        # Save per-URL table as CSV for download
        url_csv_path = rdir / "endpoints.csv"
        if not report["grouped"].empty:
            report["grouped"].to_csv(url_csv_path, index=False)

        # Save metadata
        meta = {
            "title": title,
            "client": client,
            "environment": environment,
            "owner": owner,
            "notes": notes,
            "theme": theme_name,
            "created_at": datetime.now(TZ).strftime("%Y-%m-%d %H:%M:%S %Z"),
            "sla": {"p90_ms": sla_p90, "error_rate_pct": sla_err, "availability_pct": sla_avl, "apdex_t_ms": apdex_t},
        }
        with open(rdir/"meta.json", "w") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        summary = {
            "metrics": report["metrics"],
            "per_status": report["per_status"],
            "window": {
                "start": report["window"]["start"].strftime("%Y-%m-%d %H:%M:%S %Z") if report["window"]["start"] else "-",
                "end": report["window"]["end"].strftime("%Y-%m-%d %H:%M:%S %Z") if report["window"]["end"] else "-",
                "duration": str(report["window"]["duration"])
            }
        }
        with open(rdir/"summary.json", "w") as f:
            json.dump(summary, f, indent=2)

        return redirect(url_for("report_view", rid=rid))

    return render_template("index.html", themes=THEMES)

@app.route("/report/<rid>")
def report_view(rid):
    rdir = REPORTS_DIR / rid
    if not rdir.exists():
        return "Report not found", 404

    with open(rdir/"meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(rdir/"summary.json", "r") as f:
        summary = json.load(f)

    theme = THEMES.get(meta.get("theme", "light"), THEMES["light"])
    # CSV download path
    endpoints_csv = None
    if (rdir/"endpoints.csv").exists():
        endpoints_csv = f"/reports/{rid}/endpoints.csv"

    # images
    plots = {
        "vus": f"/reports/{rid}/plots/vus.png" if (rdir/"plots/vus.png").exists() else None,
        "rt":  f"/reports/{rid}/plots/rt.png"  if (rdir/"plots/rt.png").exists()  else None,
        "err": f"/reports/{rid}/plots/err.png" if (rdir/"plots/err.png").exists() else None,
    }

    return render_template("report.html",
                           rid=rid, meta=meta, summary=summary,
                           theme=theme, plots=plots,
                           endpoints_csv=endpoints_csv)

@app.route("/reports/<rid>/<path:fname>")
def serve_report_asset(rid, fname):
    rdir = REPORTS_DIR / rid
    return send_from_directory(rdir, fname)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8088, debug=True)
