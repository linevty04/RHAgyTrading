"""
Comprehensive QC Review Cycle-2 Operational Readiness & 6-DB Integrity tests
(3rd_Party_Review.md line 144 — scripts/trading_system_control.ps1).

Covers:
1. PowerShell AST syntax verification in BOTH Windows PowerShell 5.1 and pwsh 7.
2. Strict worker stage resolution: 'partial' NEVER resolves ONLINE (resolves PARTIAL).
3. Strict generation_id equality: stale/mismatched generation_id resolves STALE_GEN
   with GenerationMismatch=True (NEVER ONLINE), across workers, controller, and supervisors.
4. Separated readiness planes (ProcessLiveness, DataReadiness, ProtectionReadiness,
   EntryReadiness) in both -Json and Show-StatusReport output:
   - Controller healthy with exposure_complete=False / orders_pagination_complete=False /
     positions_pagination_complete=False / option_valuation_complete=False /
     config_reload_failed=True -> DataReadiness=False, EntryReadiness=False, stage=DEGRADED.
   - Intentional operator halt (halt != None, DataReadiness=True) ->
     control:run=PROTECTION_ONLY, ProtectionReadiness=True, EntryReadiness=False.
   - Research degradation (research_degraded=True, DataReadiness=True) ->
     ProtectionReadiness=True, EntryReadiness=False.
   - Fatal controller status ('failed'/'error') -> ProtectionReadiness=False.
   - Shadow mode -> ProtectionReadiness=True, EntryReadiness=False.
5. -Action CheckDb covering ALL 6 SQLite databases including
   Options_Trading_Campaign/data_cache/sediment/sediment_ledger.db, running
   PRAGMA quick_check, PRAGMA foreign_key_check (catching real FK violations),
   and PRAGMA wal_checkpoint(TRUNCATE).

All tests are strictly hermetic (tmp_path only, inert sleeper PIDs) and NEVER
touch production database/*.db files, live logs, scheduled tasks, or live processes.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CONTROL_SCRIPT = REPO_ROOT / "scripts" / "trading_system_control.ps1"

ALL_SIX_DB_REL_PATHS = (
    "database/control.db",
    "database/discovery.db",
    "database/trading_memory.db",
    "database/sediment_ledger.db",
    "database/broker_requests.db",
    "Options_Trading_Campaign/data_cache/sediment/sediment_ledger.db",
)

DISCOVERY_WORKERS = (
    "news",
    "discover",
    "osint",
    "options",
    "quant",
    "intelligence",
    "ci_proto",
)


def _copy_venv_python_shim(dst_root: Path) -> None:
    """Copy lightweight venv python launcher into a sandbox root so CheckDb finds Python."""
    for venv_name in (".venv-control", ".venv-ci"):
        src_dir = REPO_ROOT / venv_name
        py_src = src_dir / "Scripts" / "python.exe"
        if not py_src.exists():
            continue
        dst_dir = dst_root / venv_name
        (dst_dir / "Scripts").mkdir(parents=True, exist_ok=True)
        shutil.copy2(py_src, dst_dir / "Scripts" / "python.exe")
        if (src_dir / "pyvenv.cfg").exists():
            shutil.copy2(src_dir / "pyvenv.cfg", dst_dir / "pyvenv.cfg")


def _seed_healthy_stack(
    root: Path,
    alive_pid: int,
    *,
    gen_id: str = "start-r2-gen-20261202-001",
    control_overrides: Optional[Dict[str, Any]] = None,
    worker_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    scheduler_overrides: Optional[Dict[str, Any]] = None,
    discovery_scheduler_overrides: Optional[Dict[str, Any]] = None,
    write_system_generation: bool = True,
) -> str:
    """Populate a completely healthy, fresh 14-stage sandbox state under root."""
    (root / "logs").mkdir(parents=True, exist_ok=True)
    (root / "trading_control").mkdir(parents=True, exist_ok=True)
    shutil.copy2(REPO_ROOT / "trading_control" / "config.json", root / "trading_control" / "config.json")
    shutil.copy2(
        REPO_ROOT / "trading_control" / "discovery_config.json",
        root / "trading_control" / "discovery_config.json",
    )

    fresh_iso = datetime.now(timezone.utc).isoformat()
    if write_system_generation:
        (root / "logs" / "system_generation.json").write_text(
            json.dumps({"generation_id": gen_id, "action": "start", "updated_at": fresh_iso}),
            encoding="utf-8",
        )

    sh_payload: Dict[str, Any] = {
        "timestamp": fresh_iso,
        "status": "running",
        "generation_id": gen_id,
        "scheduler_pid": alive_pid,
        "controller_pid": alive_pid,
        "research_pid": alive_pid,
    }
    if scheduler_overrides:
        sh_payload.update(scheduler_overrides)
    (root / "logs" / "scheduler_health.json").write_text(json.dumps(sh_payload), encoding="utf-8")

    dh_payload: Dict[str, Any] = {
        "at": fresh_iso,
        "status": "running",
        "generation_id": gen_id,
        "scheduler_pid": alive_pid,
        "workers": {
            "ollama": alive_pid,
            "telemetry": alive_pid,
            "glance": alive_pid,
            **{w: alive_pid for w in DISCOVERY_WORKERS},
        },
    }
    if discovery_scheduler_overrides:
        dh_payload.update(discovery_scheduler_overrides)
    (root / "logs" / "discovery_scheduler_health.json").write_text(
        json.dumps(dh_payload), encoding="utf-8"
    )

    ctrl_payload: Dict[str, Any] = {
        "observed_at": fresh_iso,
        "status": "healthy",
        "mode": "live",
        "equity": 3096.37,
        "generation_id": gen_id,
        "system_generation_id": gen_id,
        "exposure_complete": True,
        "orders_pagination_complete": True,
        "positions_pagination_complete": True,
        "option_valuation_complete": True,
        "config_reload_failed": False,
        "research_degraded": False,
        "halt": None,
        "halt_reasons": {},
        "reconciliation_incomplete_reason": None,
    }
    if control_overrides:
        ctrl_payload.update(control_overrides)
    (root / "logs" / "control_health.json").write_text(json.dumps(ctrl_payload), encoding="utf-8")

    (root / "logs" / "research_health.json").write_text(
        json.dumps({"at": fresh_iso, "status": "observed_data_collected", "generation_id": gen_id}),
        encoding="utf-8",
    )

    for w in DISCOVERY_WORKERS:
        w_payload: Dict[str, Any] = {
            "at": fresh_iso,
            "status": "healthy",
            "pid": alive_pid,
            "generation_id": gen_id,
        }
        if worker_overrides and w in worker_overrides:
            w_payload.update(worker_overrides[w])
        (root / "logs" / f"{w}_health.json").write_text(json.dumps(w_payload), encoding="utf-8")

    return fresh_iso


def _run_status(
    root: Path,
    *,
    as_json: bool = True,
    shell: str = "powershell.exe",
) -> subprocess.CompletedProcess:
    cmd = [
        shell,
        "-NoProfile",
        "-ExecutionPolicy",
        "Bypass",
        "-File",
        str(CONTROL_SCRIPT),
        "-Action",
        "Status",
        "-Root",
        str(root),
        "-LocalSandboxMode",
        "-NoElevate",
        "-NoPause",
    ]
    if as_json:
        cmd.append("-Json")
    return subprocess.run(cmd, capture_output=True, text=True, timeout=30)


def _create_clean_wal_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(db_path))) as conn, conn:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("CREATE TABLE parents (id INTEGER PRIMARY KEY, label TEXT NOT NULL)")
        conn.execute(
            "CREATE TABLE children ("
            "  id INTEGER PRIMARY KEY,"
            "  parent_id INTEGER NOT NULL REFERENCES parents(id)"
            ")"
        )
        conn.execute("INSERT INTO parents (id, label) VALUES (1, 'root')")
        conn.execute("INSERT INTO children (id, parent_id) VALUES (10, 1)")


@pytest.fixture
def inert_sleeper():
    """Spawn a single inert Python sleeper process to supply a real live PID."""
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    try:
        yield proc.pid
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


# =============================================================================
# 1. PowerShell 5.1 & PowerShell 7 AST Syntax Verification
# =============================================================================

def test_01_trading_system_control_passes_ast_in_powershell_51_and_pwsh_7():
    shells_checked = []
    for shell in ("powershell.exe", "pwsh"):
        if not shutil.which(shell):
            continue
        shells_checked.append(shell)
        ps_cmd = (
            f"$t=$null;$e=$null;"
            f"$null=[System.Management.Automation.Language.Parser]::ParseFile('{str(CONTROL_SCRIPT)}',[ref]$t,[ref]$e);"
            f"if($e.Count -gt 0){{ $e | ForEach-Object {{ Write-Error $_.Message }}; exit 1 }}"
        )
        res = subprocess.run([shell, "-NoProfile", "-Command", ps_cmd], capture_output=True, text=True, timeout=25)
        assert res.returncode == 0, f"{shell} AST parse failed:\nstderr={res.stderr}\nstdout={res.stdout}"
    assert "powershell.exe" in shells_checked, "Windows PowerShell 5.1 must be verified"
    assert "pwsh" in shells_checked, "PowerShell 7 (pwsh) must be verified"


# =============================================================================
# 2. Worker Reporting status='partial' MUST NOT Resolve ONLINE
# =============================================================================

def test_02_partial_health_status_never_resolves_online_direct_and_status_report(tmp_path, inert_sleeper):
    # Direct resolver test (mirrors 3rd_Party_Review.md line 144 probe)
    ps_probe = f"""
$t=$null;$e=$null
$ast = [System.Management.Automation.Language.Parser]::ParseFile('{str(CONTROL_SCRIPT)}', [ref]$t, [ref]$e)
foreach ($fnName in @('Get-ProcessStartUtc', 'Resolve-WorkerStageState')) {{
    $fn = $ast.Find({{ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $fnName }}, $true)
    . ([scriptblock]::Create($fn.Extent.Text))
}}
$StartupTimeoutSeconds = 180
$now = [DateTimeOffset]::UtcNow
$ordinary = Resolve-WorkerStageState -Alive $true -ProcessId {inert_sleeper} -HealthStatus 'partial' -HeartbeatTsUtc $now -ThresholdSec 300 -FreshSinceUtc $null
$startup  = Resolve-WorkerStageState -Alive $true -ProcessId {inert_sleeper} -HealthStatus 'partial' -HeartbeatTsUtc $now -ThresholdSec 300 -FreshSinceUtc ($now.AddSeconds(-10))
@{{ ordinary=$ordinary; startup=$startup }} | ConvertTo-Json -Depth 4
"""
    probe_res = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps_probe], capture_output=True, text=True, timeout=25)
    assert probe_res.returncode == 0, f"Direct resolver probe failed: {probe_res.stderr}"
    parsed_probe = json.loads(probe_res.stdout)
    assert parsed_probe["ordinary"]["Status"] == "PARTIAL", f"partial must NEVER resolve ONLINE: {parsed_probe}"
    assert parsed_probe["startup"]["Status"] == "PARTIAL", f"post-start partial must NEVER resolve ONLINE: {parsed_probe}"

    # End-to-end -Action Status -Json with worker:news reporting fresh 'partial'
    _seed_healthy_stack(
        tmp_path,
        inert_sleeper,
        worker_overrides={"news": {"status": "partial"}},
    )
    res = _run_status(tmp_path, as_json=True)
    assert res.returncode == 1, f"PARTIAL worker must yield non-zero Status exit code! stdout={res.stdout}"
    rep = json.loads(res.stdout)
    by_stage = {s["Stage"]: s for s in rep["Stages"]}

    assert by_stage["worker:news"]["Status"] == "PARTIAL"
    assert by_stage["worker:news"]["Status"] != "ONLINE"
    assert by_stage["worker:news"]["Fresh"] is True
    assert rep["ProcessLiveness"] is True
    assert rep["DataReadiness"] is True
    assert rep["ProtectionReadiness"] is True
    assert rep["EntryReadiness"] is False

    # Controller reporting status='partial' must also NEVER resolve ONLINE
    ctrl_partial_root = tmp_path / "ctrl_partial"
    _seed_healthy_stack(
        ctrl_partial_root,
        inert_sleeper,
        control_overrides={"status": "partial"},
    )
    res_cp = _run_status(ctrl_partial_root, as_json=True)
    assert res_cp.returncode == 1
    rep_cp = json.loads(res_cp.stdout)
    by_stage_cp = {s["Stage"]: s for s in rep_cp["Stages"]}
    assert by_stage_cp["control:run"]["Status"] == "PARTIAL"
    assert rep_cp["EntryReadiness"] is False


# =============================================================================
# 3. Stale/Mismatched generation_id MUST NOT Resolve ONLINE (STALE_GEN)
# =============================================================================

def test_03_stale_generation_id_never_resolves_online_for_workers_controller_and_supervisors(tmp_path, inert_sleeper):
    active_gen = "start-20261202T090000Z-active01"
    stale_gen = "start-20261202T074300Z-stale999"

    # Case A: Discovery worker carries stale generation_id despite fresh timestamp & status='healthy'
    root_w = tmp_path / "stale_worker"
    _seed_healthy_stack(
        root_w,
        inert_sleeper,
        gen_id=active_gen,
        worker_overrides={"options": {"generation_id": stale_gen, "status": "healthy"}},
    )
    res_w = _run_status(root_w, as_json=True)
    assert res_w.returncode == 1, f"Stale generation worker must fail Status! stdout={res_w.stdout}"
    rep_w = json.loads(res_w.stdout)
    by_stage_w = {s["Stage"]: s for s in rep_w["Stages"]}

    assert by_stage_w["worker:options"]["Status"] == "STALE_GEN"
    assert by_stage_w["worker:options"]["Status"] != "ONLINE"
    assert by_stage_w["worker:options"]["Fresh"] is False
    assert by_stage_w["worker:options"]["GenerationMismatch"] is True
    assert by_stage_w["worker:options"]["ReportedGeneration"] == stale_gen
    assert by_stage_w["worker:options"]["ExpectedGeneration"] == active_gen
    assert "gen_mismatch" in by_stage_w["worker:options"]["Detail"]
    assert rep_w["ProcessLiveness"] is False
    assert rep_w["EntryReadiness"] is False
    assert rep_w["ProtectionReadiness"] is True  # controller itself is unaffected

    # Case B: Stale generation detected even when system_generation.json is absent (supervisor has generation_id)
    root_sup_only = tmp_path / "stale_vs_supervisor_only"
    _seed_healthy_stack(
        root_sup_only,
        inert_sleeper,
        gen_id=active_gen,
        write_system_generation=False,
        worker_overrides={"ci_proto": {"generation_id": stale_gen, "status": "healthy"}},
    )
    res_so = _run_status(root_sup_only, as_json=True)
    assert res_so.returncode == 1
    rep_so = json.loads(res_so.stdout)
    by_stage_so = {s["Stage"]: s for s in rep_so["Stages"]}
    assert by_stage_so["worker:ci_proto"]["Status"] == "STALE_GEN"
    assert by_stage_so["worker:ci_proto"]["GenerationMismatch"] is True

    # Case C: control:run carries stale generation_id -> DataReadiness & ProtectionReadiness & EntryReadiness ALL False
    root_c = tmp_path / "stale_controller"
    _seed_healthy_stack(
        root_c,
        inert_sleeper,
        gen_id=active_gen,
        control_overrides={"generation_id": stale_gen, "system_generation_id": stale_gen},
    )
    res_c = _run_status(root_c, as_json=True)
    assert res_c.returncode == 1
    rep_c = json.loads(res_c.stdout)
    by_stage_c = {s["Stage"]: s for s in rep_c["Stages"]}
    assert by_stage_c["control:run"]["Status"] == "STALE_GEN"
    assert by_stage_c["control:run"]["GenerationMismatch"] is True
    assert rep_c["ProcessLiveness"] is False
    assert rep_c["DataReadiness"] is False
    assert rep_c["ProtectionReadiness"] is False
    assert rep_c["EntryReadiness"] is False

    # Case D: Supervisor itself reports stale generation_id vs system_generation.json
    root_s = tmp_path / "stale_supervisor"
    _seed_healthy_stack(
        root_s,
        inert_sleeper,
        gen_id=active_gen,
        discovery_scheduler_overrides={"generation_id": stale_gen},
    )
    res_s = _run_status(root_s, as_json=True)
    assert res_s.returncode == 1
    rep_s = json.loads(res_s.stdout)
    by_stage_s = {s["Stage"]: s for s in rep_s["Stages"]}
    assert by_stage_s["supervisor:discovery"]["Status"] == "STALE_GEN"
    assert by_stage_s["supervisor:discovery"]["GenerationMismatch"] is True


# =============================================================================
# 4. Controller Completeness / Config Reload Failure -> DataReadiness=False
# =============================================================================

@pytest.mark.parametrize(
    "override_key,override_val,expected_reason",
    [
        ("exposure_complete", False, "exposure_incomplete"),
        ("orders_pagination_complete", False, "orders_pagination_incomplete"),
        ("positions_pagination_complete", False, "positions_pagination_incomplete"),
        ("option_valuation_complete", False, "option_valuation_incomplete"),
        ("config_reload_failed", True, "config_reload_failed"),
    ],
)
def test_04_controller_incomplete_data_or_reload_failure_never_resolves_online(
    tmp_path,
    inert_sleeper,
    override_key,
    override_val,
    expected_reason,
):
    case_root = tmp_path / f"case_{override_key}"
    _seed_healthy_stack(
        case_root,
        inert_sleeper,
        control_overrides={
            "status": "healthy",  # explicitly claims 'healthy' while mandatory flag fails!
            override_key: override_val,
            "reconciliation_incomplete_reason": f"simulated_{expected_reason}",
        },
    )

    res_json = _run_status(case_root, as_json=True)
    assert res_json.returncode == 1, f"{override_key}={override_val} MUST fail Status exit code!"
    rep = json.loads(res_json.stdout)
    by_stage = {s["Stage"]: s for s in rep["Stages"]}

    assert by_stage["control:run"]["Status"] == "DEGRADED"
    assert by_stage["control:run"]["Status"] != "ONLINE"
    assert expected_reason in by_stage["control:run"]["Detail"]
    assert rep["ProcessLiveness"] is True
    assert rep["DataReadiness"] is False
    assert rep["EntryReadiness"] is False
    assert rep["ProtectionReadiness"] is True
    assert expected_reason in rep["ReadinessDetail"]["DataFailureReasons"]

    # Human-readable Show-StatusReport must also print all 4 readiness planes clearly
    res_txt = _run_status(case_root, as_json=False)
    assert res_txt.returncode == 1
    assert "ProcessLiveness=TRUE" in res_txt.stdout
    assert "DataReadiness=FALSE" in res_txt.stdout
    assert "ProtectionReadiness=TRUE" in res_txt.stdout
    assert "EntryReadiness=FALSE" in res_txt.stdout
    assert expected_reason in res_txt.stdout


# =============================================================================
# 5. Intentional Halt, Research Degradation, Shadow Mode, Fatal Error, Positive Control
# =============================================================================

def test_05_readiness_planes_separation_halt_research_shadow_fatal_and_positive(tmp_path, inert_sleeper):
    # Case A: Intentional operator halt with DataReadiness=True -> PROTECTION_ONLY
    root_halt = tmp_path / "operator_halt"
    _seed_healthy_stack(
        root_halt,
        inert_sleeper,
        control_overrides={
            "status": "healthy",
            "mode": "live",
            "halt": "operator_manual_pause",
            "halt_reasons": {"operator": "intentional premarket pause"},
        },
    )
    res_halt = _run_status(root_halt, as_json=True)
    assert res_halt.returncode == 1
    rep_halt = json.loads(res_halt.stdout)
    by_stage_halt = {s["Stage"]: s for s in rep_halt["Stages"]}

    assert by_stage_halt["control:run"]["Status"] == "PROTECTION_ONLY"
    assert by_stage_halt["control:run"]["Status"] != "ONLINE"
    assert "HALTED" in by_stage_halt["control:run"]["Detail"]
    assert rep_halt["ProcessLiveness"] is True
    assert rep_halt["DataReadiness"] is True
    assert rep_halt["ProtectionReadiness"] is True
    assert rep_halt["EntryReadiness"] is False
    assert rep_halt["ReadinessDetail"]["Halted"] is True

    res_halt_txt = _run_status(root_halt, as_json=False)
    assert "PROTECTION_ONLY" in res_halt_txt.stdout
    assert "ProcessLiveness=TRUE" in res_halt_txt.stdout
    assert "DataReadiness=TRUE" in res_halt_txt.stdout
    assert "ProtectionReadiness=TRUE" in res_halt_txt.stdout
    assert "EntryReadiness=FALSE" in res_halt_txt.stdout

    # Case B: Research degradation -> ProtectionReadiness remains True, EntryReadiness is False
    root_rd = tmp_path / "research_degraded"
    _seed_healthy_stack(
        root_rd,
        inert_sleeper,
        control_overrides={
            "status": "degraded",
            "research_degraded": True,
            "halt": None,
            "halt_reasons": {},
        },
    )
    res_rd = _run_status(root_rd, as_json=True)
    assert res_rd.returncode == 1
    rep_rd = json.loads(res_rd.stdout)
    by_stage_rd = {s["Stage"]: s for s in rep_rd["Stages"]}
    assert by_stage_rd["control:run"]["Status"] == "DEGRADED"
    assert rep_rd["ProcessLiveness"] is True
    assert rep_rd["DataReadiness"] is True
    assert rep_rd["ProtectionReadiness"] is True
    assert rep_rd["EntryReadiness"] is False

    # Case C: Shadow mode -> ProcessLiveness/DataReadiness/ProtectionReadiness True, EntryReadiness False
    root_sh = tmp_path / "shadow_mode"
    _seed_healthy_stack(
        root_sh,
        inert_sleeper,
        control_overrides={"mode": "shadow", "status": "healthy"},
    )
    res_sh = _run_status(root_sh, as_json=True)
    assert res_sh.returncode == 0  # all stages ONLINE and ProcessLiveness && DataReadiness True
    rep_sh = json.loads(res_sh.stdout)
    assert rep_sh["ProcessLiveness"] is True
    assert rep_sh["DataReadiness"] is True
    assert rep_sh["ProtectionReadiness"] is True
    assert rep_sh["EntryReadiness"] is False

    # Case D: Controller fatal error (status='failed') -> ProtectionReadiness False, EntryReadiness False
    root_err = tmp_path / "controller_failed"
    _seed_healthy_stack(
        root_err,
        inert_sleeper,
        control_overrides={"status": "failed"},
    )
    res_err = _run_status(root_err, as_json=True)
    assert res_err.returncode == 1
    rep_err = json.loads(res_err.stdout)
    assert rep_err["ProtectionReadiness"] is False
    assert rep_err["EntryReadiness"] is False

    # Case E: Positive control across BOTH powershell.exe 5.1 AND pwsh 7
    root_ok = tmp_path / "all_ready"
    _seed_healthy_stack(root_ok, inert_sleeper)
    for shell in ("powershell.exe", "pwsh"):
        if not shutil.which(shell):
            continue
        res_ok = _run_status(root_ok, as_json=True, shell=shell)
        assert res_ok.returncode == 0, f"{shell} positive control failed:\n{res_ok.stdout}\n{res_ok.stderr}"
        rep_ok = json.loads(res_ok.stdout)
        assert all(s["Status"] == "ONLINE" for s in rep_ok["Stages"])
        assert all(s["GenerationMismatch"] is False for s in rep_ok["Stages"])
        assert rep_ok["ProcessLiveness"] is True
        assert rep_ok["DataReadiness"] is True
        assert rep_ok["ProtectionReadiness"] is True
        assert rep_ok["EntryReadiness"] is True


# =============================================================================
# 6. -Action CheckDb: ALL 6 SQLite Databases + PRAGMA foreign_key_check
# =============================================================================

def test_06_checkdb_verifies_all_6_databases_and_catches_real_foreign_key_violation(tmp_path):
    db_root = tmp_path / "six_db_workspace"
    _copy_venv_python_shim(db_root)

    # Create all 6 WAL databases with valid foreign keys
    for rel in ALL_SIX_DB_REL_PATHS:
        _create_clean_wal_db(db_root / Path(rel))

    def _run_checkdb(shell: str = "powershell.exe", sandbox: bool = False) -> subprocess.CompletedProcess:
        cmd = [
            shell,
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(CONTROL_SCRIPT),
            "-Action",
            "CheckDb",
            "-Root",
            str(db_root),
            "-NoPause",
        ]
        if sandbox:
            cmd.append("-LocalSandboxMode")
        return subprocess.run(cmd, capture_output=True, text=True, timeout=25)

    # A. All 6 clean DBs pass in BOTH PowerShell 5.1 and pwsh 7
    for shell in ("powershell.exe", "pwsh"):
        if not shutil.which(shell):
            continue
        r_ok = _run_checkdb(shell=shell)
        assert r_ok.returncode == 0, f"{shell} CheckDb failed on 6 clean DBs:\n{r_ok.stdout}\n{r_ok.stderr}"
        for rel in ALL_SIX_DB_REL_PATHS:
            assert rel in r_ok.stdout, f"CheckDb output missing DB {rel}:\n{r_ok.stdout}"
        assert r_ok.stdout.count("fk_errors=0") == 6, f"Expected fk_errors=0 on all 6 DBs:\n{r_ok.stdout}"
        assert r_ok.stdout.count("quick_check=ok") == 6
        assert r_ok.stdout.count("busy=0") == 6

    # B. Missing 6th DB (Options_Trading_Campaign/data_cache/sediment/sediment_ledger.db) fails non-sandbox CheckDb!
    sixth_db = db_root / Path(ALL_SIX_DB_REL_PATHS[5])
    sixth_db.unlink()
    for ext in ("-wal", "-shm"):
        p_extra = Path(str(sixth_db) + ext)
        if p_extra.exists():
            p_extra.unlink()

    r_missing6 = _run_checkdb()
    assert r_missing6.returncode == 1, f"Missing 6th campaign sediment DB must fail CheckDb:\n{r_missing6.stdout}"
    assert ALL_SIX_DB_REL_PATHS[5] in r_missing6.stdout
    assert "MISSING (required) -> FAIL" in r_missing6.stdout

    # Sandbox mode skips absent optional campaign mirror cleanly
    r_sb_skip = _run_checkdb(sandbox=True)
    assert r_sb_skip.returncode == 0, f"LocalSandboxMode should allow absent campaign mirror:\n{r_sb_skip.stdout}"

    # C. Real foreign-key violation in 6th DB MUST be caught by PRAGMA foreign_key_check!
    _create_clean_wal_db(sixth_db)
    with closing(sqlite3.connect(str(sixth_db))) as conn, conn:
        conn.execute("PRAGMA foreign_keys=OFF;")
        conn.execute("INSERT INTO children (id, parent_id) VALUES (99, 9999)")  # dangling FK!

    r_fk6 = _run_checkdb()
    assert r_fk6.returncode == 1, f"FK violation in 6th DB must fail CheckDb!\n{r_fk6.stdout}"
    assert ALL_SIX_DB_REL_PATHS[5] in r_fk6.stdout
    assert "fk_errors=1" in r_fk6.stdout
    assert "FAIL" in r_fk6.stdout

    # Even in LocalSandboxMode, an existing 6th DB with an FK violation MUST fail!
    r_fk6_sb = _run_checkdb(sandbox=True)
    assert r_fk6_sb.returncode == 1, f"Existing 6th DB with FK violation must fail even in sandbox!\n{r_fk6_sb.stdout}"
    assert "fk_errors=1" in r_fk6_sb.stdout

    # D. Repair 6th DB, then inject 2 FK violations into database/control.db -> CheckDb catches fk_errors=2!
    with closing(sqlite3.connect(str(sixth_db))) as conn, conn:
        conn.execute("DELETE FROM children WHERE id = 99")

    ctrl_db = db_root / "database" / "control.db"
    with closing(sqlite3.connect(str(ctrl_db))) as conn, conn:
        conn.execute("PRAGMA foreign_keys=OFF;")
        conn.execute("INSERT INTO children (id, parent_id) VALUES (101, 8888)")
        conn.execute("INSERT INTO children (id, parent_id) VALUES (102, 7777)")

    r_fk_ctrl = _run_checkdb()
    assert r_fk_ctrl.returncode == 1, f"FK violations in control.db must fail CheckDb!\n{r_fk_ctrl.stdout}"
    assert "database/control.db" in r_fk_ctrl.stdout
    assert "fk_errors=2" in r_fk_ctrl.stdout

    # Repair control.db -> all 6 DBs pass cleanly again!
    with closing(sqlite3.connect(str(ctrl_db))) as conn, conn:
        conn.execute("DELETE FROM children WHERE id IN (101, 102)")

    r_final = _run_checkdb()
    assert r_final.returncode == 0, f"Repaired 6 DBs must pass CheckDb!\n{r_final.stdout}"
    assert r_final.stdout.count("fk_errors=0") == 6


# =============================================================================
# 7. Finding #17 — service.py status='protection_only' Resolution & Guardrails
# =============================================================================

def test_07_service_emitted_protection_only_status_resolves_cleanly_and_downgrades_on_data_failure(
    tmp_path,
    inert_sleeper,
):
    # A. Direct Resolve-WorkerStageState checks (ordinary, post-start, and stale-gen)
    ps_probe = f"""
$t=$null;$e=$null
$ast = [System.Management.Automation.Language.Parser]::ParseFile('{str(CONTROL_SCRIPT)}', [ref]$t, [ref]$e)
foreach ($fnName in @('Get-ProcessStartUtc', 'Resolve-WorkerStageState')) {{
    $fn = $ast.Find({{ param($n) $n -is [System.Management.Automation.Language.FunctionDefinitionAst] -and $n.Name -eq $fnName }}, $true)
    . ([scriptblock]::Create($fn.Extent.Text))
}}
$StartupTimeoutSeconds = 180
$now = [DateTimeOffset]::UtcNow
$ordinary  = Resolve-WorkerStageState -Alive $true -ProcessId {inert_sleeper} -HealthStatus 'protection_only' -HeartbeatTsUtc $now -ThresholdSec 300 -FreshSinceUtc $null -ReportedGenerationId 'gen-A' -ExpectedGenerationId 'gen-A'
$startup   = Resolve-WorkerStageState -Alive $true -ProcessId {inert_sleeper} -HealthStatus 'protection_only' -HeartbeatTsUtc $now -ThresholdSec 300 -FreshSinceUtc ($now.AddSeconds(-10)) -ReportedGenerationId 'gen-A' -ExpectedGenerationId 'gen-A'
$stale_gen = Resolve-WorkerStageState -Alive $true -ProcessId {inert_sleeper} -HealthStatus 'protection_only' -HeartbeatTsUtc $now -ThresholdSec 300 -FreshSinceUtc $null -ReportedGenerationId 'gen-OLD' -ExpectedGenerationId 'gen-A'
@{{ ordinary=$ordinary; startup=$startup; stale_gen=$stale_gen }} | ConvertTo-Json -Depth 4
"""
    probe_res = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps_probe], capture_output=True, text=True, timeout=25)
    assert probe_res.returncode == 0, f"Direct protection_only resolver probe failed: {probe_res.stderr}"
    p = json.loads(probe_res.stdout)
    assert p["ordinary"]["Status"] == "PROTECTION_ONLY" and p["ordinary"]["Fresh"] is True
    assert p["startup"]["Status"] == "PROTECTION_ONLY" and p["startup"]["Fresh"] is True
    assert p["stale_gen"]["Status"] == "STALE_GEN" and p["stale_gen"]["GenerationMismatch"] is True

    # B. Exact service.py:8765-8777 payload on intentional operator halt (status='protection_only', data_ready=True)
    root_halt = tmp_path / "service_protection_only_halt"
    _seed_healthy_stack(
        root_halt,
        inert_sleeper,
        control_overrides={
            "status": "protection_only",
            "data_ready": True,
            "entry_ready": False,
            "protection_ready": True,
            "halt": {"reason": "operator pause"},
            "halt_reasons": {},
            "research_degraded": False,
        },
    )
    for shell in ("powershell.exe", "pwsh"):
        if not shutil.which(shell):
            continue
        res = _run_status(root_halt, as_json=True, shell=shell)
        assert res.returncode == 1, f"{shell} protection_only halt must exit 1: {res.stdout}"
        rep = json.loads(res.stdout)
        by_stage = {s["Stage"]: s for s in rep["Stages"]}
        assert by_stage["control:run"]["Status"] == "PROTECTION_ONLY", (
            f"{shell} must resolve service.py status='protection_only' as PROTECTION_ONLY, got {by_stage['control:run']}"
        )
        assert by_stage["control:run"]["HealthStatus"] == "protection_only"
        assert "operator pause" in by_stage["control:run"]["Detail"]
        assert "readiness=protection_only" in by_stage["control:run"]["Detail"]
        assert rep["ProcessLiveness"] is True
        assert rep["DataReadiness"] is True
        assert rep["ProtectionReadiness"] is True
        assert rep["EntryReadiness"] is False

    res_txt = _run_status(root_halt, as_json=False)
    assert "PROTECTION_ONLY" in res_txt.stdout
    assert "DataReadiness=TRUE" in res_txt.stdout
    assert "ProtectionReadiness=TRUE" in res_txt.stdout
    assert "EntryReadiness=FALSE" in res_txt.stdout

    # C. service.py research_degraded=True with status='protection_only' & data_ready=True -> PROTECTION_ONLY
    root_rd = tmp_path / "service_protection_only_research"
    _seed_healthy_stack(
        root_rd,
        inert_sleeper,
        control_overrides={
            "status": "protection_only",
            "data_ready": True,
            "entry_ready": False,
            "protection_ready": True,
            "halt": None,
            "halt_reasons": {},
            "research_degraded": True,
        },
    )
    res_rd = _run_status(root_rd, as_json=True)
    assert res_rd.returncode == 1
    rep_rd = json.loads(res_rd.stdout)
    by_stage_rd = {s["Stage"]: s for s in rep_rd["Stages"]}
    assert by_stage_rd["control:run"]["Status"] == "PROTECTION_ONLY"
    assert rep_rd["DataReadiness"] is True
    assert rep_rd["ProtectionReadiness"] is True
    assert rep_rd["EntryReadiness"] is False

    # D. Negative controls: data_ready=False / exposure_complete=False / config_reload_failed=True MUST resolve DEGRADED!
    for label, overrides, expected_reason in (
        ("data_ready_false", {"status": "protection_only", "data_ready": False, "halt": {"reason": "operator pause"}}, "data_ready_false"),
        ("exposure_false", {"status": "protection_only", "data_ready": False, "exposure_complete": False, "halt": {"reason": "operator pause"}}, "exposure_incomplete"),
        ("reload_failed", {"status": "protection_only", "data_ready": False, "config_reload_failed": True, "halt": {"reason": "operator pause"}}, "config_reload_failed"),
        ("explicit_degraded", {"status": "degraded", "data_ready": False, "orders_pagination_complete": False}, "orders_pagination_incomplete"),
    ):
        r_dir = tmp_path / f"neg_{label}"
        _seed_healthy_stack(r_dir, inert_sleeper, control_overrides=overrides)
        res_neg = _run_status(r_dir, as_json=True)
        assert res_neg.returncode == 1
        rep_neg = json.loads(res_neg.stdout)
        by_stage_neg = {s["Stage"]: s for s in rep_neg["Stages"]}
        assert by_stage_neg["control:run"]["Status"] == "DEGRADED", (
            f"{label} must strictly downgrade to DEGRADED, got {by_stage_neg['control:run']}"
        )
        assert rep_neg["DataReadiness"] is False
        assert rep_neg["EntryReadiness"] is False
        assert expected_reason in rep_neg["ReadinessDetail"]["DataFailureReasons"]

