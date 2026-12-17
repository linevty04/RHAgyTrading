"""
Comprehensive QC review remediation test suite for Ops, Telemetry, Supervisors,
Rollback, Visible Startup, Readiness Reporting, Hot-Reload, SQLite WAL Checkpointing,
and Operational Docs Sync (Findings X03, X04-docs, and Supervisor/Transport/Recovery).

All tests are strictly hermetic (tmp_path / ephemeral port 0 / isolated sandboxes)
and NEVER touch production database/*.db files, scheduled tasks, or live processes.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import sqlite3
import subprocess
import sys
import threading
import time
import urllib.request
from contextlib import closing
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest().lower()


def _free_closed_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _copy_venv_python_shim(dst_root: Path) -> None:
    """Copy lightweight venv python launcher into a sandbox root so scripts find Python."""
    for venv_name in (".venv-control", ".venv-ci"):
        src_dir = REPO_ROOT / venv_name
        dst_dir = dst_root / venv_name
        (dst_dir / "Scripts").mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_dir / "Scripts" / "python.exe", dst_dir / "Scripts" / "python.exe")
        if (src_dir / "pyvenv.cfg").exists():
            shutil.copy2(src_dir / "pyvenv.cfg", dst_dir / "pyvenv.cfg")


# =============================================================================
# 1. PowerShell AST Syntax Verification (0 parse errors across all 5 scripts)
# =============================================================================

def test_01_all_modified_powershell_scripts_pass_ast_parser():
    scripts = [
        REPO_ROOT / "auto_scheduler.ps1",
        REPO_ROOT / "discovery_scheduler.ps1",
        REPO_ROOT / "start_campaign_visible.ps1",
        REPO_ROOT / "rollback_control.ps1",
        REPO_ROOT / "scripts" / "trading_system_control.ps1",
    ]
    checked_shells = 0
    for shell in ("powershell.exe", "pwsh"):
        if not shutil.which(shell):
            continue
        checked_shells += 1
        stmts = [
            f"$t=$null;$e=$null;$null=[System.Management.Automation.Language.Parser]::ParseFile('{str(p)}',[ref]$t,[ref]$e);"
            f"if($e.Count -gt 0){{Write-Error ('{p.name}: '+$e[0].Message); exit 1}}"
            for p in scripts
        ]
        res = subprocess.run(
            [shell, "-NoProfile", "-Command", "; ".join(stmts)],
            capture_output=True,
            text=True,
            timeout=25,
        )
        assert res.returncode == 0, f"{shell} AST parse failed: {res.stderr}\n{res.stdout}"
    assert checked_shells >= 1


# =============================================================================
# 2. X03 — Nullable Metrics, Zero Fabricated Losses, Provenance, Live Config
# =============================================================================

def test_02_x03_missing_pnl_key_and_empty_dbs_never_fabricate_losses(tmp_path):
    import glance.campaign_telemetry_server as cts

    db_dir = tmp_path / "database"
    logs_dir = tmp_path / "logs"
    tc_dir = tmp_path / "trading_control"
    db_dir.mkdir()
    logs_dir.mkdir()
    tc_dir.mkdir()
    shutil.copy2(REPO_ROOT / "trading_control" / "config.json", tc_dir / "config.json")
    shutil.copy2(REPO_ROOT / "trading_control" / "discovery_config.json", tc_dir / "discovery_config.json")

    # control.db exists, state table exists, but pnl_reconciliation / risk_marks / account keys are REMOVED!
    with closing(sqlite3.connect(str(db_dir / "control.db"))) as conn, conn:
        conn.execute("CREATE TABLE state (key TEXT PRIMARY KEY, value TEXT)")
        conn.execute("CREATE TABLE broker_orders (updated_at TEXT, asset TEXT, payload TEXT)")

    with mock.patch.object(cts, "ROOT", tmp_path), \
         mock.patch.object(cts, "DB_DIR", db_dir), \
         mock.patch.object(cts, "LOGS", logs_dir), \
         mock.patch.object(cts, "SEDIMENT_DB", db_dir / "sediment_ledger.db"), \
         mock.patch.object(cts, "REPORT_MD", tmp_path / "missing_report.md"):

        m = cts._collect_workflow_metrics()

        # Every missing P&L and account metric MUST be None (never fabricated!)
        for k in (
            "fifo_eq_pnl", "opt_realized_pnl", "combined_db_pnl", "broker_pnl_month",
            "broker_pnl_all", "fifo_sells", "nav", "eq_val", "opt_val", "cash",
            "unsettled", "universe", "articles", "catalysts", "opt_research",
        ):
            assert m[k] is None, f"Expected {k} to be None when DB/key is absent, got {m[k]!r}"

        # Provenance metadata must record database + data_status
        assert m["data_status"] in ("unavailable", "partial_join")
        pnl_prov = m["provenance"]["pnl_reconciliation"]
        assert pnl_prov["database"] == "database/control.db:state.pnl_reconciliation"
        assert pnl_prov["data_status"] == "unavailable"
        assert "pnl_reconciliation" in pnl_prov["missing_keys"]
        assert m["gpu_bootstrap_paths"] == 100000
        assert m["core_universe_count"] == 36
        assert m["models_count"] == 1

        # Render ALL key widgets and verify ZERO hard-coded historical losses and clear Unavailable notices
        forbidden_hardcodes = [
            "-315", "-752", "-1,067", "-1067", "-1,013.69", "-1013.69",
            "-1,611.02", "-1611.02", "-268.48", "-1,265", "-1265",
            "3,317.73", "3,237.41", "3,472.66", "3,466.08", "3,410.60",
            "1,475.00", "6,353", "Section 1296", "Section 653",
        ]
        rendered = {
            "actions_audit": cts.render_actions_audit_widget(),
            "portfolio": cts.render_portfolio_widget(),
            "workflow_diagram": cts.render_workflow_diagram_widget(),
            "workflow_stages": cts.render_workflow_stages_widget(),
            "workflow_gates": cts.render_workflow_gates_widget(),
            "system_architecture": cts.render_system_architecture_widget(),
            "barbell_treasury": cts.render_barbell_treasury_widget(),
            "options_greeks": cts.render_options_greeks_widget(),
        }
        for name, html_out in rendered.items():
            for bad in forbidden_hardcodes:
                assert bad not in html_out, f"Widget {name} leaked fabricated hardcode {bad!r}"
            assert "unavailable" in html_out.lower(), f"Widget {name} must explicitly show Unavailable when data missing"

        # Never display fake green badges when data is unavailable
        assert "ALL GATES GREEN" not in rendered["portfolio"]
        assert "ALL 6 STAGES ONLINE" not in rendered["workflow_diagram"]
        assert "100,000" in rendered["workflow_diagram"] or "100,000" in rendered["workflow_stages"]

        # Verify /api/options-alpha-summary & /api/effective-config via ephemeral HTTP server
        srv = ThreadingHTTPServer(("127.0.0.1", 0), cts.TelemetryHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/options-alpha-summary", timeout=3.0) as resp:
                assert resp.status == 200
                alpha = json.loads(resp.read().decode("utf-8"))
            assert alpha["barbell_treasury"]["nav_usd"] is None
            assert alpha["barbell_treasury"]["cash_usd"] is None
            assert alpha["data_status"] == "unavailable"
            assert alpha["provenance"]["account"]["data_status"] == "unavailable"

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/effective-config", timeout=3.0) as resp2:
                assert resp2.status == 200
                ec = json.loads(resp2.read().decode("utf-8"))["effective_config"]
            assert ec["gpu_bootstrap_paths"] == 100000
            assert ec["options_core_universe_count"] == 36
            assert ec["models_count"] == 1
            assert ec["poll_seconds"] == 8
        finally:
            srv.shutdown()
            srv.server_close()


def test_03_x03_db_read_timeout_returns_unavailable_with_error_provenance(tmp_path):
    import glance.campaign_telemetry_server as cts

    db_dir = tmp_path / "database"
    logs_dir = tmp_path / "logs"
    db_dir.mkdir()
    logs_dir.mkdir()
    (db_dir / "control.db").write_bytes(b"")

    def _timeout_connect(_path):
        raise sqlite3.OperationalError("database is locked (timeout)")

    with mock.patch.object(cts, "DB_DIR", db_dir), \
         mock.patch.object(cts, "LOGS", logs_dir), \
         mock.patch.object(cts, "SEDIMENT_DB", db_dir / "sediment_ledger.db"), \
         mock.patch.object(cts, "ro_connect", side_effect=_timeout_connect):

        m = cts._collect_workflow_metrics()
        assert m["fifo_eq_pnl"] is None
        assert m["combined_db_pnl"] is None
        assert m["provenance"]["control_db"]["data_status"] == "unavailable"
        assert "locked" in (m["provenance"]["control_db"]["error"] or "")

        act_html = cts.render_actions_audit_widget()
        assert "Unavailable" in act_html
        assert "-315" not in act_html


# =============================================================================
# 3. Single Process Owner for Glance & Side-Effect-Free /health
# =============================================================================

def test_04_health_is_side_effect_free_and_verifies_glance_identity(tmp_path):
    import glance.campaign_telemetry_server as cts

    # Static guarantee: no Glance process spawning in campaign_telemetry_server.py
    src = (REPO_ROOT / "glance" / "campaign_telemetry_server.py").read_text(encoding="utf-8")
    assert "ensure_glance_running" not in src
    assert "subprocess.Popen" not in src

    closed_port = _free_closed_port()

    # Case A: Glance stopped (port closed) -> GET /health returns glance_up=False and spawns 0 processes!
    srv = ThreadingHTTPServer(("127.0.0.1", 0), cts.TelemetryHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        with mock.patch.dict(os.environ, {"GLANCE_UI_PORT": str(closed_port)}), \
             mock.patch.object(cts, "_IS_MAIN_DAEMON", True), \
             mock.patch("subprocess.Popen", side_effect=AssertionError("Telemetry MUST NOT spawn processes!")):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3.0) as resp:
                assert resp.status == 200
                data = json.loads(resp.read().decode("utf-8"))
        assert data["status"] == "ok"
        assert data["read_only"] is True
        assert data["glance_up"] is False
        assert data["glance_identity_verified"] is False
        assert data["glance_owner"] == "discovery_scheduler.ps1"
        assert data["generation_id"]
        assert data["started_at"]
    finally:
        srv.shutdown()
        srv.server_close()

    # Case B: Unrelated HTTP listener on Glance port -> identity_verified=False, glance_up=False!
    class _ImpostorHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return
        def do_GET(self):
            body = b"<html><body>Hello from unrelated service</body></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    imp_srv = HTTPServer(("127.0.0.1", 0), _ImpostorHandler)
    imp_port = imp_srv.server_address[1]
    imp_t = threading.Thread(target=imp_srv.serve_forever, daemon=True)
    imp_t.start()
    try:
        probe_imp = cts.check_glance_ready(host="127.0.0.1", port=imp_port, timeout=1.0)
        assert probe_imp["glance_up"] is False
        assert probe_imp["identity_verified"] is False
    finally:
        imp_srv.shutdown()
        imp_srv.server_close()

    # Case C: Real Glance-identity HTTP response -> glance_up=True, identity_verified=True!
    class _FakeGlanceHandler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return
        def do_GET(self):
            body = b"<html><title>AGY QUANT - Autonomous Campaign Command Center</title><div class='page-column'></div></html>"
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    gl_srv = HTTPServer(("127.0.0.1", 0), _FakeGlanceHandler)
    gl_port = gl_srv.server_address[1]
    gl_t = threading.Thread(target=gl_srv.serve_forever, daemon=True)
    gl_t.start()
    try:
        probe_ok = cts.check_glance_ready(host="127.0.0.1", port=gl_port, timeout=1.0)
        assert probe_ok["glance_up"] is True
        assert probe_ok["identity_verified"] is True
    finally:
        gl_srv.shutdown()
        gl_srv.server_close()


# =============================================================================
# 4. Hot-Reload Per-File Content Hashing (Rollback to Older Timestamp Triggers Reload!)
# =============================================================================

def test_05_hot_reload_content_hash_detects_single_file_rollback_to_older_mtime(tmp_path):
    from trading_control.discovery_common import (
        detect_watched_changes,
        snapshot_watched_fingerprints,
    )
    import glance.campaign_telemetry_server as cts

    f_newer = tmp_path / "mod_newer.py"
    f_rollback = tmp_path / "mod_rollback.py"
    f_newer.write_text("VALUE = 2\n", encoding="utf-8")
    f_rollback.write_text("VERSION = 'v2_new'\n", encoding="utf-8")

    now = time.time()
    os.utime(f_newer, (now, now))
    os.utime(f_rollback, (now - 60, now - 60))

    watched = [f_newer, f_rollback]
    dc_base = snapshot_watched_fingerprints(watched)
    cts_base = cts.snapshot_watched_fingerprints(watched)

    assert detect_watched_changes(dc_base, watched) == []
    assert cts.has_watched_deps_changed(cts_base, watched) == (False, [])

    # Roll back f_rollback to an OLDER version with an OLDER mtime (max(mtime) is unchanged!)
    f_rollback.write_text("VERSION = 'v1_old'\n", encoding="utf-8")
    os.utime(f_rollback, (now - 86400, now - 86400))

    # Prove max(mtime) did NOT increase, yet content-hash hot-reload STILL triggers!
    assert max(p.stat().st_mtime for p in watched) == pytest.approx(now, abs=1.0)

    dc_changed = detect_watched_changes(dc_base, watched)
    assert len(dc_changed) == 1
    assert dc_changed[0].endswith("mod_rollback.py")

    cts_changed, cts_files = cts.has_watched_deps_changed(cts_base, watched)
    assert cts_changed is True
    assert len(cts_files) == 1
    assert cts_files[0].endswith("mod_rollback.py")


def test_06_discovery_worker_honors_cooperative_log_rotation_flag(tmp_path):
    from trading_control.discovery_common import Worker

    (tmp_path / "logs").mkdir()
    (tmp_path / "database").mkdir()
    (tmp_path / "trading_control").mkdir()
    shutil.copy2(REPO_ROOT / "trading_control" / "config.json", tmp_path / "trading_control" / "config.json")
    shutil.copy2(REPO_ROOT / "trading_control" / "discovery_config.json", tmp_path / "trading_control" / "discovery_config.json")

    cycles = []

    class _RotWorker(Worker):
        role = "news"
        def cycle(self):
            cycles.append(1)
            return {"status": "healthy"}

    w = _RotWorker(tmp_path)
    t = threading.Thread(target=w.run, daemon=True)
    t.start()
    deadline = time.monotonic() + 5.0
    while not cycles and time.monotonic() < deadline:
        time.sleep(0.05)
    assert len(cycles) == 1

    # Write cooperative log rotation flag -> Worker.run() must exit cleanly at safe boundary!
    (tmp_path / "logs" / "rotate_logs_news.flag").write_text('{"reason":"log_exceeded_50mb"}', encoding="utf-8")
    t.join(timeout=6.0)
    assert not t.is_alive(), "Worker.run() must exit cleanly on logs/rotate_logs_<role>.flag"


# =============================================================================
# 5. Discovery HTTP Liveness Probes & Order-Boundary Handshake
# =============================================================================

def test_07_discovery_scheduler_http_liveness_probes_distinguish_healthy_vs_impostor_vs_down():
    """Verify Invoke-BoundedServiceProbe in discovery_scheduler.ps1 against real local HTTP servers."""
    class _Router(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return
        def do_GET(self):
            if self.path == "/ollama-ok":
                body = json.dumps({"models": [{"name": "qwen2.5:7b-instruct"}]}).encode()
                self.send_response(200)
            elif self.path == "/telemetry-ok":
                body = json.dumps({"status": "ok", "generation_id": "telemetry-123-abcd"}).encode()
                self.send_response(200)
            elif self.path == "/telemetry-bad":
                body = json.dumps({"status": "degraded"}).encode()
                self.send_response(200)
            elif self.path == "/glance-ok":
                body = b"<html><title>AGY QUANT</title><div class='command-center'></div></html>"
                self.send_response(200)
            elif self.path == "/glance-impostor":
                body = b"<html><body>Random HTTP server on 8080</body></html>"
                self.send_response(200)
            else:
                body = b"not found"
                self.send_response(404)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = HTTPServer(("127.0.0.1", 0), _Router)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # Extract Invoke-BoundedServiceProbe function AST from discovery_scheduler.ps1 and execute it
        ps_cmd = f"""
$t=$null;$e=$null
$ast = [System.Management.Automation.Language.Parser]::ParseFile('{str(REPO_ROOT / "discovery_scheduler.ps1")}', [ref]$t, [ref]$e)
$fn = $ast.Find({{ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq 'Invoke-BoundedServiceProbe' }}, $true)
. ([scriptblock]::Create($fn.Extent.Text))
$env:RH_OLLAMA_PROBE_URL = 'http://127.0.0.1:{port}/ollama-ok'
$env:RH_TELEMETRY_PROBE_URL = 'http://127.0.0.1:{port}/telemetry-ok'
$env:RH_GLANCE_PROBE_URL = 'http://127.0.0.1:{port}/glance-ok'
$ok1 = Invoke-BoundedServiceProbe 'ollama'
$ok2 = Invoke-BoundedServiceProbe 'telemetry'
$ok3 = Invoke-BoundedServiceProbe 'glance'
$env:RH_TELEMETRY_PROBE_URL = 'http://127.0.0.1:{port}/telemetry-bad'
$env:RH_GLANCE_PROBE_URL = 'http://127.0.0.1:{port}/glance-impostor'
$bad2 = Invoke-BoundedServiceProbe 'telemetry'
$bad3 = Invoke-BoundedServiceProbe 'glance'
@{{ ok1=$ok1; ok2=$ok2; ok3=$ok3; bad2=$bad2; bad3=$bad3 }} | ConvertTo-Json -Depth 4
"""
        r = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps_cmd], capture_output=True, text=True, timeout=20)
        assert r.returncode == 0, f"PS probe execution failed: {r.stderr}"
        out = json.loads(r.stdout)
        assert out["ok1"]["ok"] is True
        assert out["ok2"]["ok"] is True and out["ok2"]["generation_id"] == "telemetry-123-abcd"
        assert out["ok3"]["ok"] is True
        assert out["bad2"]["ok"] is False
        assert out["bad3"]["ok"] is False and out["bad3"]["detail"] == "non_glance_http_identity"
    finally:
        srv.shutdown()
        srv.server_close()


def test_08_auto_scheduler_order_boundary_helper_detects_in_flight_order(tmp_path):
    logs_dir = tmp_path / "logs"
    logs_dir.mkdir()
    now_iso = datetime.now(timezone.utc).isoformat()
    (logs_dir / "control_in_flight.json").write_text(
        json.dumps({"in_flight_order": True, "phase": "submitting_order", "updated_at": now_iso}),
        encoding="utf-8",
    )
    ps_cmd = f"""
$t=$null;$e=$null
$ast = [System.Management.Automation.Language.Parser]::ParseFile('{str(REPO_ROOT / "auto_scheduler.ps1")}', [ref]$t, [ref]$e)
foreach ($fnName in @('Read-ControlJsonSafe', 'Get-IsoAgeSec', 'Get-ControlOrderBoundaryState')) {{
    $fn = $ast.Find({{ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $fnName }}, $true)
    . ([scriptblock]::Create($fn.Extent.Text))
}}
$s1 = Get-ControlOrderBoundaryState '{str(logs_dir)}'
Remove-Item '{str(logs_dir / "control_in_flight.json")}' -Force
$s2 = Get-ControlOrderBoundaryState '{str(logs_dir)}'
@{{ in_flight=$s1; idle=$s2 }} | ConvertTo-Json -Depth 4
"""
    r = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps_cmd], capture_output=True, text=True, timeout=20)
    assert r.returncode == 0, f"PS boundary check failed: {r.stderr}"
    out = json.loads(r.stdout)
    assert out["in_flight"]["in_flight_order"] is True
    assert out["in_flight"]["phase"] == "submitting_order"
    assert out["idle"]["in_flight_order"] is False


# =============================================================================
# 6. High — Rollback Manifest Validation BEFORE Disabling/Stopping Service
# =============================================================================

def test_09_rollback_validates_full_manifest_before_touching_tasks_or_processes(tmp_path):
    backup = tmp_path / ".upgrade" / "20261009-control-v1"
    orig_dir = backup / "original"
    orig_dir.mkdir(parents=True)

    # Seed two backup original files and two current workspace files (1 matches, 1 mismatches, plus 1 missing manifest target)
    (orig_dir / "good.py").write_text("ORIGINAL_GOOD = True\n", encoding="utf-8")
    (orig_dir / "changed.py").write_text("ORIGINAL_CHANGED = True\n", encoding="utf-8")

    (tmp_path / "good.py").write_text("INSTALLED_GOOD = 1\n", encoding="utf-8")
    (tmp_path / "changed.py").write_text("LATER_USER_EDIT = 999\n", encoding="utf-8")

    manifest = {
        "good.py": _sha256_file(tmp_path / "good.py"),
        "changed.py": hashlib.sha256(b"INSTALLED_CHANGED = 1\n").hexdigest(),  # mismatch!
        "missing_file.py": hashlib.sha256(b"MISSING\n").hexdigest(),           # missing!
    }
    (backup / "installed_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    events_file = tmp_path / "task_events.json"

    # Harness with dummy ScheduledTask functions that track every call!
    harness = f"""
$global:events = @{{ get=0; disable=0; stop=0; task_enabled=$true; task_state='Running' }}
function Get-ScheduledTask {{ param($TaskName, $ErrorAction)
    $global:events['get'] = [int]$global:events['get'] + 1
    return [pscustomobject]@{{ TaskName=$TaskName; State=$global:events['task_state']; Settings=[pscustomobject]@{{ Enabled=$global:events['task_enabled'] }} }}
}}
function Disable-ScheduledTask {{ param($TaskName)
    $global:events['disable'] = [int]$global:events['disable'] + 1
    $global:events['task_enabled'] = $false
}}
function Stop-ScheduledTask {{ param($TaskName)
    $global:events['stop'] = [int]$global:events['stop'] + 1
    $global:events['task_state'] = 'Ready'
}}
$errMsg = ''
$threw = $false
try {{
    & '{str(REPO_ROOT / "rollback_control.ps1")}' -RestoreLegacySources -Root '{str(tmp_path)}' -TaskName 'DummyRHControl'
}} catch {{
    $threw = $true
    $errMsg = $_.Exception.Message
}}
$global:events['threw'] = $threw
$global:events['error'] = $errMsg
$global:events | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath '{str(events_file)}' -Encoding UTF8
"""
    r = subprocess.run(["powershell.exe", "-NoProfile", "-Command", harness], capture_output=True, text=True, timeout=20)
    assert r.returncode == 0, f"Rollback harness failed: {r.stderr}"
    ev = json.loads(events_file.read_text(encoding="utf-8-sig"))

    # CRITICAL ASSERTIONS: threw BEFORE any task call; task remains enabled & running; both bad files reported!
    assert ev["threw"] is True
    assert ev["get"] == 0, "Must not even touch Get-ScheduledTask before manifest validation passes"
    assert ev["disable"] == 0, "Must NOT disable task when manifest hash mismatch exists!"
    assert ev["stop"] == 0, "Must NOT stop task when manifest hash mismatch exists!"
    assert ev["task_enabled"] is True
    assert ev["task_state"] == "Running"
    assert "changed.py" in ev["error"]
    assert "missing_file.py" in ev["error"]
    # Target files must be completely untouched
    assert (tmp_path / "good.py").read_text(encoding="utf-8") == "INSTALLED_GOOD = 1\n"
    assert (tmp_path / "changed.py").read_text(encoding="utf-8") == "LATER_USER_EDIT = 999\n"

    # Now fix manifest to 100% match current files -> rollback MUST succeed and restore originals!
    manifest_ok = {
        "good.py": _sha256_file(tmp_path / "good.py"),
        "changed.py": _sha256_file(tmp_path / "changed.py"),
    }
    (backup / "installed_manifest.json").write_text(json.dumps(manifest_ok, indent=2), encoding="utf-8")
    r2 = subprocess.run(["powershell.exe", "-NoProfile", "-Command", harness], capture_output=True, text=True, timeout=20)
    assert r2.returncode == 0, f"Rollback clean harness failed: {r2.stderr}"
    ev2 = json.loads(events_file.read_text(encoding="utf-8-sig"))
    assert ev2["threw"] is False, f"Unexpected rollback error: {ev2['error']}"
    assert ev2["disable"] == 1
    assert ev2["stop"] == 1
    assert ev2["task_enabled"] is False
    assert (tmp_path / "good.py").read_text(encoding="utf-8") == "ORIGINAL_GOOD = True\n"
    assert (tmp_path / "changed.py").read_text(encoding="utf-8") == "ORIGINAL_CHANGED = True\n"


# =============================================================================
# 7. Medium — Visible Start Clears Stale graceful_stop.flag & Writes Generation
# =============================================================================

def test_10_visible_start_clears_stale_stop_flag_and_writes_generation(tmp_path):
    (tmp_path / ".venv-control" / "Scripts").mkdir(parents=True)
    (tmp_path / ".venv-control" / "Scripts" / "python.exe").write_bytes(b"stub")
    (tmp_path / "trading_control").mkdir()
    (tmp_path / "logs").mkdir()
    (tmp_path / "trading_control" / "config.json").write_text(json.dumps({"mode": "live"}), encoding="utf-8")
    (tmp_path / "trading_control" / "discovery_config.json").write_text(json.dumps({"intervals": {}}), encoding="utf-8")
    (tmp_path / "rh_credentials.json").write_text("{}", encoding="utf-8")
    (tmp_path / "auto_scheduler.ps1").write_text("# stub\n", encoding="utf-8")
    (tmp_path / "discovery_scheduler.ps1").write_text("# stub\n", encoding="utf-8")

    stop_flag = tmp_path / "logs" / "graceful_stop.flag"
    stop_flag.write_text(json.dumps({"action": "Stop", "generation_id": "stop-old"}), encoding="utf-8")
    assert stop_flag.exists()

    res = subprocess.run(
        [
            "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(REPO_ROOT / "start_campaign_visible.ps1"),
            "-Root", str(tmp_path),
            "-LocalSandboxMode",
            "-NoMonitor",
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert res.returncode == 0, f"start_campaign_visible failed: {res.stdout}\n{res.stderr}"
    assert not stop_flag.exists(), "start_campaign_visible.ps1 MUST clear stale graceful_stop.flag!"
    gen_file = tmp_path / "logs" / "system_generation.json"
    assert gen_file.exists(), "start_campaign_visible.ps1 MUST write logs/system_generation.json!"
    gen = json.loads(gen_file.read_text(encoding="utf-8-sig"))
    assert gen["action"] == "start"
    assert gen["launcher"] == "start_campaign_visible.ps1"
    assert gen["stop_flag_cleared"] is True
    assert gen["stale_stop_flag_was_present"] is True
    assert str(gen["generation_id"]).startswith("start-")


# =============================================================================
# 8. Medium — Honest Readiness & Freshness Reporting (DEGRADED / STALE / ONLINE / STOPPED)
# =============================================================================

def test_11_status_report_never_marks_failed_unknown_or_stale_workers_online(tmp_path):
    (tmp_path / "logs").mkdir()
    (tmp_path / "trading_control").mkdir()
    shutil.copy2(REPO_ROOT / "trading_control" / "config.json", tmp_path / "trading_control" / "config.json")
    shutil.copy2(REPO_ROOT / "trading_control" / "discovery_config.json", tmp_path / "trading_control" / "discovery_config.json")

    # Spawn ONE inert sleeper process whose real live PID we reuse to simulate alive workers
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        alive_pid = sleeper.pid
        now_utc = datetime.now(timezone.utc)
        fresh_iso = now_utc.isoformat()
        stale_iso = (now_utc - timedelta(hours=4)).isoformat()

        (tmp_path / "logs" / "system_generation.json").write_text(
            json.dumps({"generation_id": "start-test-gen-001", "action": "start"}), encoding="utf-8"
        )
        (tmp_path / "logs" / "scheduler_health.json").write_text(
            json.dumps({
                "timestamp": fresh_iso,
                "status": "running",
                "generation_id": "start-test-gen-001",
                "scheduler_pid": alive_pid,
                "controller_pid": alive_pid,
                "research_pid": alive_pid,
            }),
            encoding="utf-8",
        )
        (tmp_path / "logs" / "discovery_scheduler_health.json").write_text(
            json.dumps({
                "at": fresh_iso,
                "status": "running",
                "generation_id": "start-test-gen-001",
                "scheduler_pid": alive_pid,
                "workers": {
                    "ollama": alive_pid,
                    "telemetry": alive_pid,
                    "glance": alive_pid,
                    "news": alive_pid,        # fresh + healthy -> ONLINE
                    "discover": alive_pid,    # live PID + status=failed -> DEGRADED!
                    "osint": alive_pid,       # live PID + status=degraded -> DEGRADED!
                    "options": alive_pid,     # live PID + 4h stale healthy -> STALE!
                    "quant": alive_pid,       # live PID + missing status ('unknown') -> DEGRADED!
                    "intelligence": 999999,   # dead PID -> STOPPED!
                    "ci_proto": alive_pid,    # fresh + healthy -> ONLINE
                },
            }),
            encoding="utf-8",
        )
        (tmp_path / "logs" / "control_health.json").write_text(
            json.dumps({"observed_at": fresh_iso, "status": "healthy", "mode": "live", "equity": 3400.0}),
            encoding="utf-8",
        )
        (tmp_path / "logs" / "research_health.json").write_text(
            json.dumps({"at": fresh_iso}),  # missing status -> 'unknown' -> MUST be DEGRADED, NOT ONLINE!
            encoding="utf-8",
        )
        (tmp_path / "logs" / "news_health.json").write_text(
            json.dumps({"at": fresh_iso, "status": "healthy", "pid": alive_pid}), encoding="utf-8"
        )
        (tmp_path / "logs" / "discover_health.json").write_text(
            json.dumps({"at": fresh_iso, "status": "failed", "pid": alive_pid}), encoding="utf-8"
        )
        (tmp_path / "logs" / "osint_health.json").write_text(
            json.dumps({"at": fresh_iso, "status": "degraded", "pid": alive_pid}), encoding="utf-8"
        )
        (tmp_path / "logs" / "options_health.json").write_text(
            json.dumps({"at": stale_iso, "status": "healthy", "pid": alive_pid}), encoding="utf-8"
        )
        (tmp_path / "logs" / "quant_health.json").write_text(
            json.dumps({"at": fresh_iso, "pid": alive_pid}), encoding="utf-8"  # missing status -> unknown
        )
        (tmp_path / "logs" / "ci_proto_health.json").write_text(
            json.dumps({"at": fresh_iso, "status": "healthy", "pid": alive_pid, "device": "cuda"}), encoding="utf-8"
        )

        res = subprocess.run(
            [
                "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
                "-File", str(REPO_ROOT / "scripts" / "trading_system_control.ps1"),
                "-Action", "Status",
                "-Root", str(tmp_path),
                "-LocalSandboxMode",
                "-NoElevate",
                "-NoPause",
                "-Json",
            ],
            capture_output=True,
            text=True,
            timeout=25,
        )
        # Must exit 1 because not all stages are ONLINE
        assert res.returncode == 1
        rep = json.loads(res.stdout)
        by_stage = {s["Stage"]: s for s in rep["Stages"]}

        assert by_stage["control:run"]["Status"] == "ONLINE"
        assert by_stage["control:research"]["Status"] == "DEGRADED", "Absent status ('unknown') must NEVER be ONLINE"
        assert by_stage["worker:news"]["Status"] == "ONLINE"
        assert by_stage["worker:ci_proto"]["Status"] == "ONLINE"
        assert by_stage["worker:discover"]["Status"] == "DEGRADED", "Live PID with status=failed must be DEGRADED"
        assert by_stage["worker:osint"]["Status"] == "DEGRADED", "Live PID with status=degraded must be DEGRADED"
        assert by_stage["worker:options"]["Status"] == "STALE", "4h old heartbeat on ordinary Status must be STALE"
        assert by_stage["worker:quant"]["Status"] == "DEGRADED", "Unknown status must be DEGRADED"
        assert by_stage["worker:intelligence"]["Status"] == "STOPPED"
        assert by_stage["worker:news"]["Generation"] == "start-test-gen-001"
        assert by_stage["worker:options"]["ThresholdSec"] >= 180
    finally:
        sleeper.terminate()
        try:
            sleeper.wait(timeout=5)
        except Exception:
            sleeper.kill()


# =============================================================================
# 9. Medium — Strict SQLite WAL Checkpoint (Missing Python, Missing DB, Busy WAL Reader)
# =============================================================================

def test_12_sqlite_checkpoint_fails_on_missing_python_missing_db_and_busy_wal_reader(tmp_path):
    ctl = str(REPO_ROOT / "scripts" / "trading_system_control.ps1")

    # Case A: Missing Python runtime -> MUST return exit code 1 ($false), NEVER $true!
    no_py_root = tmp_path / "no_python"
    (no_py_root / "database").mkdir(parents=True)
    r_nopy = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ctl, "-Action", "CheckDb", "-Root", str(no_py_root), "-NoPause"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert r_nopy.returncode == 1, f"Missing Python must fail CheckDb! stdout={r_nopy.stdout}"
    assert "FAIL" in r_nopy.stdout

    # Case B: Missing required DBs (only 3 of 5 present in non-sandbox mode) -> MUST fail!
    db_root = tmp_path / "with_python"
    (db_root / "database").mkdir(parents=True)
    _copy_venv_python_shim(db_root)
    for name in ("control.db", "discovery.db", "trading_memory.db"):
        with closing(sqlite3.connect(str(db_root / "database" / name))) as conn, conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
            conn.execute("INSERT INTO t VALUES (1, 'ok')")

    r_missing = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ctl, "-Action", "CheckDb", "-Root", str(db_root), "-NoPause"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert r_missing.returncode == 1, f"Missing sediment_ledger.db / broker_requests.db must fail! stdout={r_missing.stdout}"
    assert "sediment_ledger.db" in r_missing.stdout and "MISSING" in r_missing.stdout
    assert "broker_requests.db" in r_missing.stdout and "MISSING" in r_missing.stdout

    # Add remaining 2 DBs -> all 5 present & clean -> CheckDb passes!
    for name in ("sediment_ledger.db", "broker_requests.db"):
        with closing(sqlite3.connect(str(db_root / "database" / name))) as conn, conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v TEXT)")
            conn.execute("INSERT INTO t VALUES (1, 'ok')")

    r_ok = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ctl, "-Action", "CheckDb", "-Root", str(db_root), "-NoPause"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert r_ok.returncode == 0, f"All 5 clean WAL DBs should pass CheckDb: {r_ok.stdout}\n{r_ok.stderr}"
    assert "busy=0" in r_ok.stdout

    # Case C: Active busy WAL reader pinning WAL frames -> wal_checkpoint(TRUNCATE) returns busy=1 -> MUST FAIL!
    ctrl_db = db_root / "database" / "control.db"
    reader_conn = sqlite3.connect(str(ctrl_db), isolation_level=None)
    try:
        reader_conn.execute("BEGIN;")
        reader_conn.execute("SELECT * FROM t;").fetchall()  # acquires read snapshot on WAL!

        # Another writer appends WAL frames while reader holds old snapshot
        with closing(sqlite3.connect(str(ctrl_db))) as writer_conn, writer_conn:
            for i in range(2, 25):
                writer_conn.execute("INSERT INTO t VALUES (?, ?)", (i, "wal_frame_" * 40))

        env_fast = {**os.environ, "RH_SQLITE_CKPT_TIMEOUT_MS": "300"}
        r_busy = subprocess.run(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ctl, "-Action", "CheckDb", "-Root", str(db_root), "-NoPause"],
            capture_output=True,
            text=True,
            env=env_fast,
            timeout=20,
        )
        assert r_busy.returncode == 1, f"Busy WAL reader MUST cause CheckDb failure! stdout={r_busy.stdout}"
        assert "busy=1" in r_busy.stdout or "FAIL" in r_busy.stdout
    finally:
        reader_conn.execute("COMMIT;")
        reader_conn.close()

    # After reader releases snapshot, CheckDb succeeds cleanly!
    r_after = subprocess.run(
        ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ctl, "-Action", "CheckDb", "-Root", str(db_root), "-NoPause"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert r_after.returncode == 0, f"CheckDb should pass once busy reader closes: {r_after.stdout}"


# =============================================================================
# 10. Medium — Honest Forced-Stop Status (`forced_roles` & `stopped_forced`)
# =============================================================================

def test_13_auto_scheduler_records_forced_roles_and_stopped_forced_when_worker_ignores_stop(tmp_path):
    """Run REAL auto_scheduler.ps1 in a temp sandbox where a stub trading_control.cli ignores graceful_stop.flag."""
    (tmp_path / "logs").mkdir()
    (tmp_path / "trading_control").mkdir()
    _copy_venv_python_shim(tmp_path)
    shutil.copy2(REPO_ROOT / "auto_scheduler.ps1", tmp_path / "auto_scheduler.ps1")
    (tmp_path / "trading_control" / "config.json").write_text(json.dumps({"research_workers": 2}), encoding="utf-8")
    (tmp_path / "trading_control" / "__init__.py").write_text("", encoding="utf-8")
    # Stub CLI: 'run' stubbornly sleeps (ignores graceful_stop.flag); 'research' exits cooperatively!
    (tmp_path / "trading_control" / "cli.py").write_text(
        """
import pathlib, sys, time
role = sys.argv[1] if len(sys.argv) > 1 else 'run'
stop_flag = pathlib.Path.cwd() / 'logs' / 'graceful_stop.flag'
if role == 'research':
    while not stop_flag.exists():
        time.sleep(0.1)
else:
    time.sleep(120)
""".strip(),
        encoding="utf-8",
    )

    env = {
        **os.environ,
        "RH_TRADING_MUTEX_SUFFIX": f"qc_test_{os.getpid()}_{int(time.time() * 1000)}",
        "RH_DRAIN_SECONDS": "2",
    }
    proc = subprocess.Popen(
        [
            "powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass",
            "-File", str(tmp_path / "auto_scheduler.ps1"),
        ],
        cwd=str(tmp_path),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # Wait until scheduler_health.json appears with live PIDs
        health_file = tmp_path / "logs" / "scheduler_health.json"
        deadline = time.monotonic() + 15.0
        while time.monotonic() < deadline:
            if health_file.exists():
                try:
                    h = json.loads(health_file.read_text(encoding="utf-8-sig"))
                    if h.get("controller_pid") and h.get("research_pid"):
                        break
                except Exception:
                    pass
            time.sleep(0.2)
        assert health_file.exists(), "Sandbox auto_scheduler.ps1 did not emit scheduler_health.json"

        # Trigger graceful stop -> 'research' drains cleanly, 'run' exceeds 2s deadline and is force-killed!
        (tmp_path / "logs" / "graceful_stop.flag").write_text(
            json.dumps({"action": "Stop", "generation_id": "stop-qc-forced-test"}),
            encoding="utf-8",
        )
        proc.wait(timeout=20)
        assert proc.returncode == 0

        final_h = json.loads(health_file.read_text(encoding="utf-8-sig"))
        assert final_h["status"] == "stopped_forced", f"Expected stopped_forced, got {final_h}"
        forced = final_h.get("forced_roles")
        if isinstance(forced, str):
            forced = [forced]
        assert "run" in (forced or []), f"Expected 'run' in forced_roles, got {final_h}"
        assert "research" not in (forced or []), f"'research' drained cleanly and must not be in forced_roles: {final_h}"
        assert final_h.get("stop_generation_id") == "stop-qc-forced-test"
    finally:
        if proc.poll() is None:
            subprocess.run(["taskkill.exe", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
        for _stream in (proc.stdout, proc.stderr):
            if _stream is not None:
                try:
                    _stream.close()
                except Exception:
                    pass


# =============================================================================
# 11. X04 Docs Sync Verification
# =============================================================================

def test_14_x04_operational_docs_synced_with_effective_config():
    cu = (REPO_ROOT / "CONTROL_UPGRADE.md").read_text(encoding="utf-8")
    asi = (REPO_ROOT / "automated_startup_instructions.md").read_text(encoding="utf-8")
    for doc_name, txt in (("CONTROL_UPGRADE.md", cu), ("automated_startup_instructions.md", asi)):
        assert "100,000" in txt, f"{doc_name} must document 100,000 GPU bootstrap paths"
        assert "experimental_signals_live_enabled" in txt, f"{doc_name} must explain experimental_signals_live_enabled semantics"
        assert "--print-effective-config" in txt, f"{doc_name} must reference dynamic effective config helper"
        assert "/api/effective-config" in txt, f"{doc_name} must reference /api/effective-config"
        assert "discovery_scheduler.ps1" in txt and "glance.exe" in txt, f"{doc_name} must document Glance single owner"
        assert "rollback_control.ps1" in txt, f"{doc_name} must document safe manifest-first rollback"
        assert "20,000" not in txt, f"{doc_name} still contains stale 20,000 bootstrap paths!"
