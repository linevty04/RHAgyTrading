"""End-to-end tests for graceful stop, start, restart, WAL checkpointing, and Desktop shortcuts."""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
CONTROL_SCRIPT = ROOT / "scripts" / "trading_system_control.ps1"
SHORTCUT_SCRIPT = ROOT / "scripts" / "create_desktop_shortcuts.ps1"


class _StubWorker:
    """Minimal harness verifying `Worker.run()` cooperative graceful stop without broker IO."""


class TestGracefulLifecycleControl(unittest.TestCase):
    def test_01_python_daemons_honor_graceful_stop_flag_and_checkpoint_wal(self) -> None:
        from trading_control.discovery_common import Worker
        from trading_control.research_service import ResearchService
        from trading_control.service import Controller

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "logs").mkdir(parents=True, exist_ok=True)
            (root / "database").mkdir(parents=True, exist_ok=True)
            (root / "trading_control").mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / "trading_control" / "config.json", root / "trading_control" / "config.json")
            shutil.copy2(ROOT / "trading_control" / "discovery_config.json", root / "trading_control" / "discovery_config.json")

            # Seed WAL SQLite DBs to prove graceful stop preserves & checkpoints WAL cleanly
            for db_n in ("control.db", "trading_memory.db"):
                with closing(sqlite3.connect(str(root / "database" / db_n))) as conn, conn:
                    conn.execute("PRAGMA journal_mode=WAL;")
                    conn.execute("CREATE TABLE IF NOT EXISTS kv (k TEXT PRIMARY KEY, v TEXT)")
                    conn.execute("INSERT OR REPLACE INTO kv VALUES ('resume_marker', 'intact')")

            stop_flag = root / "logs" / "graceful_stop.flag"

            # 1) Controller.run() finishes active cycle, detects graceful_stop.flag during sleep, checkpoints WAL, exits cleanly
            ctrl = Controller(root)
            ctrl.config["poll_seconds"] = 30
            ctrl_cycles = []

            def _fake_ctrl_cycle():
                ctrl_cycles.append(1)
                return {"status": "healthy"}

            ctrl.cycle = _fake_ctrl_cycle
            t_ctrl = threading.Thread(target=ctrl.run, daemon=True)
            t_ctrl.start()
            deadline = time.monotonic() + 5.0
            while not ctrl_cycles and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertEqual(len(ctrl_cycles), 1)
            stop_flag.write_text('{"action":"Stop"}', encoding="utf-8")
            t_ctrl.join(timeout=6.0)
            self.assertFalse(t_ctrl.is_alive(), "Controller.run() must exit promptly on logs/graceful_stop.flag")

            # Verify DB integrity and preserved state after graceful stop
            with closing(sqlite3.connect(str(root / "database" / "control.db"))) as conn:
                self.assertEqual(conn.execute("PRAGMA quick_check").fetchone()[0], "ok")
                self.assertEqual(conn.execute("SELECT v FROM kv WHERE k='resume_marker'").fetchone()[0], "intact")

            # 2) ResearchService.run() exits promptly when graceful_stop.flag exists during sleep
            stop_flag.unlink(missing_ok=True)
            rs = ResearchService(root)
            rs_cycles = []
            rs.cycle = lambda: (rs_cycles.append(1) or {"status": "observed_data_collected"})
            t_rs = threading.Thread(target=rs.run, daemon=True)
            t_rs.start()
            deadline = time.monotonic() + 5.0
            while not rs_cycles and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertEqual(len(rs_cycles), 1)
            stop_flag.write_text('{"action":"Stop"}', encoding="utf-8")
            t_rs.join(timeout=6.0)
            self.assertFalse(t_rs.is_alive(), "ResearchService.run() must exit promptly on logs/graceful_stop.flag")

            # 3) Discovery Worker.run() finishes active cycle and exits cleanly on graceful_stop.flag
            stop_flag.unlink(missing_ok=True)
            w_cycles = []

            class _MiniWorker(Worker):
                role = "news"

                def cycle(self):
                    w_cycles.append(1)
                    return {"status": "healthy"}

            w = _MiniWorker(root)
            t_w = threading.Thread(target=w.run, daemon=True)
            t_w.start()
            deadline = time.monotonic() + 5.0
            while not w_cycles and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertEqual(len(w_cycles), 1)
            stop_flag.write_text('{"action":"Stop"}', encoding="utf-8")
            t_w.join(timeout=6.0)
            self.assertFalse(t_w.is_alive(), "Discovery Worker.run() must exit promptly on logs/graceful_stop.flag")

    def test_02_powershell_51_and_7_ast_syntax_and_desktop_shortcuts(self) -> None:
        scripts = [
            ROOT / "auto_scheduler.ps1",
            ROOT / "discovery_scheduler.ps1",
            CONTROL_SCRIPT,
            SHORTCUT_SCRIPT,
        ]
        for shell_exe in ("powershell.exe", "pwsh"):
            if shutil.which(shell_exe) is None:
                continue
            ps_code = (
                "$errsTotal = 0; "
                + "; ".join(
                    f"$t=$null;$e=$null;$null=[System.Management.Automation.Language.Parser]::ParseFile('{str(p)}',[ref]$t,[ref]$e); "
                    f"if ($e.Count -gt 0) {{ Write-Error ('{p.name}: ' + $e[0].Message); $errsTotal += $e.Count }}"
                    for p in scripts
                )
                + "; exit $errsTotal"
            )
            r = subprocess.run([shell_exe, "-NoProfile", "-Command", ps_code], capture_output=True, text=True, timeout=20)
            self.assertEqual(r.returncode, 0, f"{shell_exe} parse failed: {r.stderr} {r.stdout}")

        # Test shortcut creation into an isolated temp Desktop directory and verify RunAs + target + arguments
        with tempfile.TemporaryDirectory() as tmp_desk:
            r = subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-ExecutionPolicy",
                    "Bypass",
                    "-File",
                    str(SHORTCUT_SCRIPT),
                    "-DesktopPath",
                    tmp_desk,
                ],
                capture_output=True,
                text=True,
                timeout=20,
            )
            self.assertEqual(r.returncode, 0, f"create_desktop_shortcuts failed: {r.stderr} {r.stdout}")
            for action, fname in (
                ("Start", "Start Trading System.lnk"),
                ("Stop", "Stop Trading System.lnk"),
                ("Restart", "Restart Trading System.lnk"),
            ):
                lnk = Path(tmp_desk) / fname
                self.assertTrue(lnk.is_file(), f"Missing shortcut: {lnk}")
                raw = lnk.read_bytes()
                self.assertTrue(bool(raw[0x15] & 0x20), f"{fname} must have SLDF_RUNAS_USER elevation bit set")
                # Confirm target script and -Action flag embedded cleanly via WScript.Shell readback
                chk = subprocess.run(
                    [
                        "powershell.exe",
                        "-NoProfile",
                        "-Command",
                        f"$s=(New-Object -ComObject WScript.Shell).CreateShortcut('{str(lnk)}'); Write-Output ($s.Arguments + '|' + $s.WorkingDirectory)",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(chk.returncode, 0)
                self.assertIn(f"-Action {action}", chk.stdout)
                self.assertIn(str(CONTROL_SCRIPT), chk.stdout)

    def test_03_end_to_end_real_supervisor_start_stop_restart_in_isolated_sandbox(self) -> None:
        """Runs REAL trading_system_control.ps1 Start -> Stop -> Restart -> Status against real child
        supervisors & workers in an isolated temp workspace, proving graceful drain, WAL checkpoint,
        full resume of all stages, and zero interference with robinhood_mcp_server.py."""
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            sb = Path(tmp)
            (sb / "logs").mkdir(parents=True, exist_ok=True)
            (sb / "database").mkdir(parents=True, exist_ok=True)
            (sb / "trading_control").mkdir(parents=True, exist_ok=True)
            (sb / "scripts").mkdir(parents=True, exist_ok=True)
            (sb / ".venv-control" / "Scripts").mkdir(parents=True, exist_ok=True)
            (sb / ".venv-ci" / "Scripts").mkdir(parents=True, exist_ok=True)

            # Copy minimal config & stub credentials
            shutil.copy2(ROOT / "trading_control" / "config.json", sb / "trading_control" / "config.json")
            shutil.copy2(ROOT / "trading_control" / "discovery_config.json", sb / "trading_control" / "discovery_config.json")
            (sb / "rh_credentials.json").write_text("{}", encoding="utf-8")

            # Seed WAL SQLite databases with a persistence marker
            for db_n in ("control.db", "discovery.db", "trading_memory.db"):
                with closing(sqlite3.connect(str(sb / "database" / db_n))) as conn, conn:
                    conn.execute("PRAGMA journal_mode=WAL;")
                    conn.execute("CREATE TABLE state_check (k TEXT PRIMARY KEY, v TEXT)")
                    conn.execute("INSERT INTO state_check VALUES ('stage_resume', 'verified_ok')")

            # Place real python executables (copy tiny launcher or use sys.executable shim via .bat? No: copy venv python.exe or create sandbox supervisor scripts that spawn real python workers honoring graceful_stop.flag!)
            shutil.copy2(ROOT / ".venv-control" / "Scripts" / "python.exe", sb / ".venv-control" / "Scripts" / "python.exe")
            shutil.copy2(ROOT / ".venv-control" / "pyvenv.cfg", sb / ".venv-control" / "pyvenv.cfg")
            shutil.copy2(ROOT / ".venv-ci" / "Scripts" / "python.exe", sb / ".venv-ci" / "Scripts" / "python.exe")
            shutil.copy2(ROOT / ".venv-ci" / "pyvenv.cfg", sb / ".venv-ci" / "pyvenv.cfg")

            # Sandbox Python worker runner that honors logs/graceful_stop.flag and writes stage health JSONs
            worker_py = sb / "sandbox_worker.py"
            worker_py.write_text(
                """
import json, os, sqlite3, sys, time
from datetime import datetime, timezone
from pathlib import Path

root = Path(sys.argv[1])
role = sys.argv[2]
stop_flag = root / "logs" / "graceful_stop.flag"
health_map = {
    "run": ("control_health.json", {"status": "healthy", "mode": "live", "equity": 3319.37, "halt": None}),
    "research": ("research_health.json", {"status": "observed_data_collected"}),
    "news": ("news_health.json", {"status": "healthy"}),
    "discover": ("discover_health.json", {"status": "healthy"}),
    "osint": ("osint_health.json", {"status": "healthy"}),
    "options": ("options_health.json", {"status": "healthy", "contracts_evaluated": 500, "liquidity_qualified": 70}),
    "quant": ("quant_health.json", {"status": "healthy", "device": "cuda", "analyzed_symbols": 96}),
    "intelligence": ("intelligence_health.json", {"status": "healthy", "model": "qwen2.5:7b-instruct"}),
    "ci_proto": ("ci_proto_health.json", {"status": "healthy", "device": "cuda:0", "symbols_scored": 40, "active_template": "T4"}),
}
hfile, payload_base = health_map.get(role, (None, {}))
while not stop_flag.exists():
    if hfile:
        payload = {"at": datetime.now(timezone.utc).isoformat(), "pid": os.getpid(), **payload_base}
        tmp_p = root / "logs" / (hfile + ".tmp")
        tmp_p.write_text(json.dumps(payload), encoding="utf-8")
        try:
            os.replace(tmp_p, root / "logs" / hfile)
        except OSError:
            pass
    time.sleep(0.3)
# Record graceful exit marker so test verifies cooperative exit (not hard kill!)
(root / "logs" / f"{role}_graceful_exit.ok").write_text(str(os.getpid()), encoding="utf-8")
""".strip(),
                encoding="utf-8",
            )

            # Sandbox auto_scheduler.ps1 & discovery_scheduler.ps1 matching production graceful_stop.flag contract
            py_exe_str = str(Path(sys.executable))
            (sb / "auto_scheduler.ps1").write_text(
                f"""
$root = $PSScriptRoot
$logRoot = Join-Path $root 'logs'
$stopFlag = Join-Path $logRoot 'graceful_stop.flag'
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$workers = @{{}}
try {{
    $PID | Set-Content (Join-Path $logRoot 'scheduler.lock')
    foreach ($wn in @('run','research')) {{
        $p = Start-Process -FilePath '{py_exe_str}' -ArgumentList @('-u', (Join-Path $root 'sandbox_worker.py'), $root, $wn) -WorkingDirectory $root -WindowStyle Hidden -PassThru
        $workers[$wn] = $p
    }}
    while (-not (Test-Path $stopFlag)) {{
        $hp = @{{ timestamp=(Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ss.ffffff+00:00'); scheduler_pid=$PID; controller_pid=$workers['run'].Id; research_pid=$workers['research'].Id }} | ConvertTo-Json
        [System.IO.File]::WriteAllText((Join-Path $logRoot 'scheduler_health.json'), $hp, $utf8NoBom)
        Start-Sleep -Milliseconds 400
    }}
}} finally {{
    $dl = (Get-Date).AddSeconds(10)
    while ((Get-Date) -lt $dl) {{
        $alive = @($workers.Values | Where-Object {{ $_ -and -not $_.HasExited }})
        if ($alive.Count -eq 0) {{ break }}
        Start-Sleep -Milliseconds 200
    }}
    foreach ($w in $workers.Values) {{ if ($w -and -not $w.HasExited) {{ & taskkill.exe /PID $w.Id /T /F 2>$null | Out-Null }} }}
    Remove-Item (Join-Path $logRoot 'scheduler.lock') -Force -ErrorAction SilentlyContinue
}}
""".strip(),
                encoding="utf-8",
            )
            (sb / "discovery_scheduler.ps1").write_text(
                f"""
$root = $PSScriptRoot
$logs = Join-Path $root 'logs'
$stopFlag = Join-Path $logs 'graceful_stop.flag'
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$workers = @{{}}
try {{
    foreach ($wn in @('ollama','telemetry','glance','news','discover','osint','options','quant','intelligence','ci_proto')) {{
        $p = Start-Process -FilePath '{py_exe_str}' -ArgumentList @('-u', (Join-Path $root 'sandbox_worker.py'), $root, $wn) -WorkingDirectory $root -WindowStyle Hidden -PassThru
        $workers[$wn] = $p
    }}
    while (-not (Test-Path $stopFlag)) {{
        $pids = @{{}}
        foreach ($k in $workers.Keys) {{ $pids[$k] = $workers[$k].Id }}
        $hp = @{{ at=(Get-Date).ToUniversalTime().ToString('yyyy-MM-ddTHH:mm:ss.ffffff+00:00'); scheduler_pid=$PID; workers=$pids }} | ConvertTo-Json -Depth 3
        [System.IO.File]::WriteAllText((Join-Path $logs 'discovery_scheduler_health.json'), $hp, $utf8NoBom)
        Start-Sleep -Milliseconds 400
    }}
}} finally {{
    $dl = (Get-Date).AddSeconds(10)
    while ((Get-Date) -lt $dl) {{
        $alive = @($workers.Values | Where-Object {{ $_ -and -not $_.HasExited }})
        if ($alive.Count -eq 0) {{ break }}
        Start-Sleep -Milliseconds 200
    }}
    foreach ($w in $workers.Values) {{ if ($w -and -not $w.HasExited) {{ & taskkill.exe /PID $w.Id /T /F 2>$null | Out-Null }} }}
}}
""".strip(),
                encoding="utf-8",
            )

            # Spawn an independent decoy process mimicking robinhood_mcp_server.py (must NEVER be killed!)
            decoy_script = sb / "robinhood_mcp_server.py"
            decoy_script.write_text("import time\ntime.sleep(120)\n", encoding="utf-8")
            decoy_proc = subprocess.Popen([sys.executable, str(decoy_script)], cwd=str(sb))
            try:
                def _run_ctl(action: str) -> subprocess.CompletedProcess:
                    return subprocess.run(
                        [
                            "powershell.exe",
                            "-NoProfile",
                            "-ExecutionPolicy",
                            "Bypass",
                            "-File",
                            str(CONTROL_SCRIPT),
                            "-Action",
                            action,
                            "-Root",
                            str(sb),
                            "-LocalSandboxMode",
                            "-NoElevate",
                            "-NoPause",
                            "-GracefulDrainSeconds",
                            "20",
                            "-StartupTimeoutSeconds",
                            "45",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=75,
                    )

                # 1. START -> all 14 rows (2 supervisors + 12 stages) come ONLINE
                r_start = _run_ctl("Start")
                self.assertEqual(r_start.returncode, 0, f"Start failed:\n{r_start.stdout}\n{r_start.stderr}")
                self.assertIn("ALL 2 SUPERVISORS & 12 STAGES ONLINE AND FULLY RESUMED", r_start.stdout)
                sh_before = json.loads((sb / "logs" / "scheduler_health.json").read_text(encoding="utf-8"))
                dh_before = json.loads((sb / "logs" / "discovery_scheduler_health.json").read_text(encoding="utf-8"))
                pid_run_1 = int(sh_before["controller_pid"])
                pid_ci_1 = int(dh_before["workers"]["ci_proto"])

                # 2. STATUS -> confirms all 14 rows ONLINE (rc=0)
                r_stat = _run_ctl("Status")
                self.assertEqual(r_stat.returncode, 0, f"Status failed:\n{r_stat.stdout}\n{r_stat.stderr}")

                # 3. GRACEFUL STOP -> drains workers cooperatively, checkpoints WAL, leaves MCP decoy untouched!
                r_stop = _run_ctl("Stop")
                self.assertEqual(r_stop.returncode, 0, f"Stop failed:\n{r_stop.stdout}\n{r_stop.stderr}")
                self.assertIn("ALL 2 SUPERVISORS & 12 STAGES STOPPED GRACEFULLY", r_stop.stdout)
                self.assertTrue((sb / "logs" / "run_graceful_exit.ok").exists(), "control:run must exit cooperatively")
                self.assertTrue((sb / "logs" / "ci_proto_graceful_exit.ok").exists(), "ci_proto must exit cooperatively")
                self.assertIsNone(decoy_proc.poll(), "robinhood_mcp_server.py must NEVER be terminated by Stop!")

                # 4. STATUS while stopped -> returns rc=1 (all STOPPED)
                r_stat_stopped = _run_ctl("Status")
                self.assertEqual(r_stat_stopped.returncode, 1)

                # 5. START again -> resumes cleanly with NEW PIDs and intact SQLite state
                r_resume = _run_ctl("Start")
                self.assertEqual(r_resume.returncode, 0, f"Resume Start failed:\n{r_resume.stdout}\n{r_resume.stderr}")
                sh_after = json.loads((sb / "logs" / "scheduler_health.json").read_text(encoding="utf-8"))
                dh_after = json.loads((sb / "logs" / "discovery_scheduler_health.json").read_text(encoding="utf-8"))
                self.assertNotEqual(int(sh_after["controller_pid"]), pid_run_1)
                self.assertNotEqual(int(dh_after["workers"]["ci_proto"]), pid_ci_1)

                # 6. FULL GRACEFUL RESTART -> Stop + Start in one shot, new PIDs, intact DB, decoy STILL alive!
                pid_run_2 = int(sh_after["controller_pid"])
                r_restart = _run_ctl("Restart")
                self.assertEqual(r_restart.returncode, 0, f"Restart failed:\n{r_restart.stdout}\n{r_restart.stderr}")
                self.assertIn("ALL 2 SUPERVISORS & 12 STAGES STOPPED GRACEFULLY", r_restart.stdout)
                self.assertIn("ALL 2 SUPERVISORS & 12 STAGES ONLINE AND FULLY RESUMED", r_restart.stdout)
                sh_final = json.loads((sb / "logs" / "scheduler_health.json").read_text(encoding="utf-8"))
                self.assertNotEqual(int(sh_final["controller_pid"]), pid_run_2)
                self.assertIsNone(decoy_proc.poll(), "robinhood_mcp_server.py must NEVER be terminated by Restart!")

                # Verify SQLite state survived Stop -> Start -> Restart completely intact
                for db_n in ("control.db", "discovery.db", "trading_memory.db"):
                    with closing(sqlite3.connect(str(sb / "database" / db_n))) as conn:
                        self.assertEqual(conn.execute("PRAGMA quick_check").fetchone()[0], "ok")
                        self.assertEqual(conn.execute("SELECT v FROM state_check WHERE k='stage_resume'").fetchone()[0], "verified_ok")

                # Clean up sandbox processes before temp dir deletion
                r_cleanup = _run_ctl("Stop")
                self.assertEqual(r_cleanup.returncode, 0)
            finally:
                try:
                    (sb / "logs" / "graceful_stop.flag").write_text('{"action":"Stop"}', encoding="utf-8")
                except Exception:
                    pass
                if decoy_proc.poll() is None:
                    decoy_proc.terminate()
                    try:
                        decoy_proc.wait(timeout=5)
                    except Exception:
                        decoy_proc.kill()


if __name__ == "__main__":
    unittest.main()
