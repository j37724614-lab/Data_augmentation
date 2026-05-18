#!/usr/bin/env python3
"""Serve a live dashboard for the PatchTST matrix experiment."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse


HTML = r"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>PatchTST Progress</title>
  <style>
    :root {
      color-scheme: light;
      font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      --bg: #f6f7f9;
      --panel: #ffffff;
      --line: #d7dce2;
      --text: #20252b;
      --muted: #66717f;
      --ok: #19734d;
      --warn: #a16207;
      --bad: #b42318;
      --accent: #155eef;
    }
    * { box-sizing: border-box; }
    body { margin: 0; background: var(--bg); color: var(--text); }
    main { max-width: 1360px; margin: 0 auto; padding: 20px; }
    header { display: flex; align-items: flex-start; justify-content: space-between; gap: 16px; margin-bottom: 16px; }
    h1 { margin: 0; font-size: 24px; font-weight: 700; letter-spacing: 0; }
    h2 { margin: 0 0 12px; font-size: 16px; font-weight: 700; letter-spacing: 0; }
    .sub { margin-top: 6px; color: var(--muted); font-size: 13px; }
    .grid { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-bottom: 12px; }
    .panel { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 14px; }
    .metric .label { color: var(--muted); font-size: 12px; text-transform: uppercase; }
    .metric .value { margin-top: 6px; font-size: 22px; font-weight: 700; overflow-wrap: anywhere; }
    .metric .detail { margin-top: 4px; color: var(--muted); font-size: 13px; }
    .bar { height: 10px; background: #e7eaf0; border-radius: 999px; overflow: hidden; margin-top: 10px; }
    .bar > span { display: block; height: 100%; width: 0%; background: var(--accent); transition: width 0.2s linear; }
    .row { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 12px; }
    table { width: 100%; border-collapse: collapse; font-size: 13px; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #edf0f3; white-space: nowrap; }
    th { color: var(--muted); font-size: 12px; font-weight: 700; background: #fafbfc; position: sticky; top: 0; }
    td.cmd { max-width: 420px; overflow: hidden; text-overflow: ellipsis; }
    .table-wrap { max-height: 520px; overflow: auto; border: 1px solid #edf0f3; border-radius: 8px; }
    .badge { display: inline-flex; align-items: center; min-height: 22px; padding: 2px 8px; border-radius: 999px; font-weight: 700; font-size: 12px; background: #eef4ff; color: #1849a9; }
    .badge.ok { background: #ecfdf3; color: var(--ok); }
    .badge.warn { background: #fffaeb; color: var(--warn); }
    .badge.bad { background: #fef3f2; color: var(--bad); }
    .muted { color: var(--muted); }
    .right { text-align: right; }
    .running { color: var(--ok); font-weight: 700; }
    .stale { color: var(--warn); font-weight: 700; }
    @media (max-width: 900px) {
      main { padding: 12px; }
      header, .row { display: block; }
      .grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
      .panel { margin-bottom: 12px; }
    }
  </style>
</head>
<body>
<main>
  <header>
    <div>
      <h1>PatchTST Matrix Progress</h1>
      <div class="sub" id="path">Loading...</div>
    </div>
    <div class="sub right">
      <div>Auto refresh: 2s</div>
      <div id="generated">-</div>
    </div>
  </header>

  <section class="grid">
    <div class="panel metric">
      <div class="label">Experiment</div>
      <div class="value" id="status">-</div>
      <div class="detail" id="completed">-</div>
      <div class="bar"><span id="overallBar"></span></div>
    </div>
    <div class="panel metric">
      <div class="label">Current Job</div>
      <div class="value" id="currentJob">-</div>
      <div class="detail" id="currentPhase">-</div>
    </div>
    <div class="panel metric">
      <div class="label">Augmentation</div>
      <div class="value" id="augPct">-</div>
      <div class="detail" id="augDetail">-</div>
      <div class="bar"><span id="augBar"></span></div>
    </div>
    <div class="panel metric">
      <div class="label">CPU Workers</div>
      <div class="value" id="workerSummary">-</div>
      <div class="detail" id="affinitySummary">-</div>
    </div>
  </section>

  <section class="row">
    <div class="panel">
      <h2>Worker Processes</h2>
      <div class="table-wrap">
        <table>
          <thead><tr><th>PID</th><th>PPID</th><th>State</th><th>PSR</th><th>CPU%</th><th>Affinity</th><th>Elapsed</th></tr></thead>
          <tbody id="processRows"></tbody>
        </table>
      </div>
    </div>
    <div class="panel">
      <h2>Current Job Detail</h2>
      <div class="table-wrap">
        <table>
          <tbody id="jobDetail"></tbody>
        </table>
      </div>
    </div>
  </section>

  <section class="panel">
    <h2>Job Matrix</h2>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Job</th><th>Method</th><th>Fold</th><th>Status</th><th>Phase</th><th>Epoch</th><th>Best Val F1</th><th>Test F1</th><th>Accuracy</th></tr></thead>
        <tbody id="jobRows"></tbody>
      </table>
    </div>
  </section>
</main>

<script>
const fmt = (v, digits = 4) => v === null || v === undefined ? "-" : (typeof v === "number" ? v.toFixed(digits) : String(v));
const pct = (done, total) => total > 0 ? Math.max(0, Math.min(100, done * 100 / total)) : 0;
const esc = (s) => String(s ?? "-").replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function badge(status) {
  const s = String(status ?? "-");
  const cls = s === "completed" || s === "running" || s === "cached" ? "ok" : (s === "failed" ? "bad" : "warn");
  return `<span class="badge ${cls}">${esc(s)}</span>`;
}
function secondsText(sec) {
  if (!Number.isFinite(sec) || sec < 0) return "-";
  const h = Math.floor(sec / 3600);
  const m = Math.floor((sec % 3600) / 60);
  const s = Math.floor(sec % 60);
  if (h > 0) return `${h}h ${m}m ${s}s`;
  if (m > 0) return `${m}m ${s}s`;
  return `${s}s`;
}
function render(data) {
  const p = data.progress || {};
  const jobs = p.jobs || [];
  const current = p.current_job_index === null || p.current_job_index === undefined ? null : jobs[p.current_job_index];
  document.getElementById("path").textContent = data.progress_path || "-";
  document.getElementById("generated").textContent = `Last update: ${data.generated_at || "-"}`;
  document.getElementById("status").innerHTML = badge(p.status);
  const completed = p.completed_jobs || 0, total = p.total_jobs || jobs.length || 0;
  document.getElementById("completed").textContent = `${completed} / ${total} jobs completed`;
  document.getElementById("overallBar").style.width = `${pct(completed, total)}%`;

  if (current) {
    document.getElementById("currentJob").textContent = `#${current.job_index} ${current.method} fold ${current.fold}`;
    document.getElementById("currentPhase").textContent = `${current.phase || "-"} | epoch ${current.epoch || 0}`;
    const done = current.augmentation_done || 0, augTotal = current.augmentation_total || 0;
    const augPercent = pct(done, augTotal);
    document.getElementById("augPct").textContent = augTotal ? `${augPercent.toFixed(2)}%` : "-";
    const eta = data.augmentation_rate_per_sec > 0 ? (augTotal - done) / data.augmentation_rate_per_sec : NaN;
    const rate = data.augmentation_rate_per_sec > 0 ? `${data.augmentation_rate_per_sec.toFixed(2)} samples/s` : "-";
    document.getElementById("augDetail").textContent = augTotal ? `${done} / ${augTotal} | ${rate} | ETA ${secondsText(eta)}` : "-";
    document.getElementById("augBar").style.width = `${augPercent}%`;
  } else {
    document.getElementById("currentJob").textContent = "-";
    document.getElementById("currentPhase").textContent = "-";
    document.getElementById("augPct").textContent = "-";
    document.getElementById("augDetail").textContent = "-";
    document.getElementById("augBar").style.width = "0%";
  }

  const processes = data.processes || [];
  const parentPids = new Set(processes.filter(pr => !processes.some(other => other.pid === pr.ppid)).map(pr => pr.pid));
  const workers = processes.filter(pr => !parentPids.has(pr.pid));
  const runningWorkers = workers.filter(pr => String(pr.stat || "").startsWith("R"));
  const cpuTotal = workers.reduce((sum, pr) => sum + (Number(pr.pcpu) || 0), 0);
  document.getElementById("workerSummary").textContent = `${runningWorkers.length} / ${workers.length || processes.length} running`;
  const narrow = workers.filter(pr => String(pr.affinity || "").indexOf("-") < 0 && String(pr.affinity || "").indexOf(",") < 0);
  document.getElementById("affinitySummary").innerHTML = `worker CPU total ${cpuTotal.toFixed(1)}% | ${narrow.length ? `<span class="stale">${narrow.length} narrow affinity</span>` : `<span class="running">affinity OK</span>`}`;
  document.getElementById("processRows").innerHTML = processes.map(pr => `
    <tr>
      <td>${pr.pid}</td><td>${pr.ppid}</td><td>${esc(pr.stat)}</td><td>${esc(pr.psr)}</td>
      <td>${fmt(Number(pr.pcpu), 1)}</td><td>${esc(pr.affinity)}</td><td>${esc(pr.etime)}</td>
    </tr>`).join("");

  const details = current ? Object.entries(current) : [];
  document.getElementById("jobDetail").innerHTML = details.map(([k, v]) => `<tr><th>${esc(k)}</th><td>${esc(typeof v === "number" ? fmt(v) : v)}</td></tr>`).join("");
  document.getElementById("jobRows").innerHTML = jobs.map(job => `
    <tr>
      <td>${job.job_index}</td><td>${esc(job.method)}</td><td>${job.fold}</td><td>${badge(job.status)}</td>
      <td>${esc(job.phase)}</td><td>${job.epoch || 0}</td><td>${fmt(job.best_val_f1)}</td>
      <td>${fmt(job.test_f1)}</td><td>${fmt(job.test_accuracy)}</td>
    </tr>`).join("");
}
async function refresh() {
  try {
    const res = await fetch("/api/status", {cache: "no-store"});
    render(await res.json());
  } catch (err) {
    document.getElementById("generated").textContent = `Refresh failed: ${err}`;
  }
}
refresh();
setInterval(refresh, 2000);
</script>
</body>
</html>
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--progress",
        type=Path,
        default=Path("outputs/patchtst_benchpress_matrix_experiment/progress.json"),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    return parser.parse_args()


def read_affinity(pid: int) -> str:
    status_path = Path(f"/proc/{pid}/status")
    try:
        for line in status_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("Cpus_allowed_list:"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return "-"


def patchtst_processes(fix_affinity: bool = True) -> list[dict[str, object]]:
    try:
        result = subprocess.run(
            ["ps", "-eo", "pid=,ppid=,stat=,psr=,pcpu=,pmem=,etime=,cmd="],
            check=True,
            text=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return []

    processes: list[dict[str, object]] = []
    for line in result.stdout.splitlines():
        if "patchtst_benchpress_matrix_experiment.py" not in line:
            continue
        parts = line.split(None, 7)
        if len(parts) < 8:
            continue
        try:
            tokens = shlex.split(parts[7])
        except ValueError:
            tokens = parts[7].split()
        if not tokens or "python" not in Path(tokens[0]).name:
            continue
        if not any(token.endswith("patchtst_benchpress_matrix_experiment.py") for token in tokens):
            continue
        pid = int(parts[0])
        processes.append(
            {
                "pid": pid,
                "ppid": int(parts[1]),
                "stat": parts[2],
                "psr": parts[3],
                "pcpu": float(parts[4]),
                "pmem": float(parts[5]),
                "etime": parts[6],
                "cmd": parts[7],
                "affinity": read_affinity(pid),
            }
        )
    if fix_affinity and hasattr(os, "sched_getaffinity") and hasattr(os, "sched_setaffinity"):
        known_pids = {int(process["pid"]) for process in processes}
        for process in processes:
            pid = int(process["pid"])
            ppid = int(process["ppid"])
            if ppid not in known_pids:
                continue
            try:
                parent_affinity = os.sched_getaffinity(ppid)
                worker_affinity = os.sched_getaffinity(pid)
                if parent_affinity and worker_affinity != parent_affinity:
                    os.sched_setaffinity(pid, parent_affinity)
                    process["affinity_fixed"] = True
                    process["affinity"] = read_affinity(pid)
            except OSError:
                continue

    return sorted(processes, key=lambda item: (int(item["ppid"]), int(item["pid"])))


def affinity_watchdog() -> None:
    while True:
        patchtst_processes(fix_affinity=True)
        time.sleep(5)


def load_progress(progress_path: Path) -> dict[str, object]:
    if not progress_path.exists():
        return {"error": f"progress file not found: {progress_path}"}
    return json.loads(progress_path.read_text(encoding="utf-8"))


class DashboardServer(ThreadingHTTPServer):
    def __init__(self, server_address, handler_class, progress_path: Path):
        super().__init__(server_address, handler_class)
        self.progress_path = progress_path
        self.augmentation_history: list[tuple[float, int, int]] = []


class Handler(BaseHTTPRequestHandler):
    server: DashboardServer

    def log_message(self, format: str, *args) -> None:
        return

    def send_payload(self, payload: bytes, content_type: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self) -> None:
        route = urlparse(self.path).path
        if route == "/":
            self.send_payload(HTML.encode("utf-8"), "text/html; charset=utf-8")
            return
        if route == "/api/status":
            payload = self.status_payload()
            self.send_payload(json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
            return
        self.send_error(404)

    def do_HEAD(self) -> None:
        route = urlparse(self.path).path
        if route in {"/", "/api/status"}:
            content_type = "text/html; charset=utf-8" if route == "/" else "application/json; charset=utf-8"
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return
        self.send_error(404)

    def status_payload(self) -> dict[str, object]:
        progress = load_progress(self.server.progress_path)
        now = time.time()
        current_job = None
        if isinstance(progress, dict):
            jobs = progress.get("jobs")
            current_idx = progress.get("current_job_index")
            if isinstance(jobs, list) and isinstance(current_idx, int) and 0 <= current_idx < len(jobs):
                current_job = jobs[current_idx]
        if isinstance(current_job, dict):
            done = int(current_job.get("augmentation_done") or 0)
            job_index = int(current_job.get("job_index") or -1)
            if done > 0:
                history = self.server.augmentation_history
                history.append((now, job_index, done))
                self.server.augmentation_history = history[-30:]
        rate = 0.0
        history = [item for item in self.server.augmentation_history if current_job and item[1] == current_job.get("job_index")]
        if len(history) >= 2:
            first = history[0]
            last = history[-1]
            if last[0] > first[0] and last[2] >= first[2]:
                rate = (last[2] - first[2]) / (last[0] - first[0])
        return {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "progress_path": str(self.server.progress_path),
            "progress": progress,
            "processes": patchtst_processes(),
            "augmentation_rate_per_sec": rate,
            "nproc": os.cpu_count(),
        }


def main() -> None:
    args = parse_args()
    progress_path = args.progress.resolve()
    httpd = DashboardServer((args.host, args.port), Handler, progress_path)
    print(f"Dashboard: http://{args.host}:{args.port}/")
    print(f"Progress: {progress_path}")
    threading.Thread(target=affinity_watchdog, daemon=True).start()
    httpd.serve_forever()


if __name__ == "__main__":
    main()
