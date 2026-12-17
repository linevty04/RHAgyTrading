import argparse
import json
import logging
import logging.handlers
import os
import subprocess
import sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('role',choices=['news','discover','osint','options','quant','intelligence','ci_proto','clairvoyant_oracle'])
    p.add_argument('--once',action='store_true')
    p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    a=p.parse_args();(a.root/'logs').mkdir(exist_ok=True)
    if (
        a.role in ('options', 'quant', 'ci_proto', 'clairvoyant_oracle')
        and os.environ.get('TRADING_VENV_HANDOFF') != '1'
        and 'PYTEST_CURRENT_TEST' not in os.environ
    ):
        ci_py = a.root / '.venv-ci' / 'Scripts' / 'python.exe'
        try:
            need_handoff = (
                ci_py.is_file()
                and os.path.normcase(str(ci_py.resolve())) != os.path.normcase(str(Path(sys.executable).resolve()))
            )
        except Exception:
            need_handoff = False
        if need_handoff:
            handoff_env = {
                **os.environ,
                'TRADING_VENV_HANDOFF': '1',
                'TRADING_HANDOFF_PARENT_PID': str(os.getpid()),
            }
            rc = subprocess.call(
                [str(ci_py), '-u', '-m', 'trading_control.discovery_cli', *sys.argv[1:]],
                cwd=str(a.root),
                env=handoff_env,
            )
            raise SystemExit(int(rc))
    reload_flag=a.root/'logs'/'reload_telemetry.flag'
    if reload_flag.exists():
        try:
            reload_flag.unlink(missing_ok=True)
            d_health=json.loads((a.root/'logs'/'discovery_scheduler_health.json').read_text(encoding='utf-8-sig'))
            kill_pids=set()
            for w_key in ('telemetry',):
                tpid=(d_health.get('workers') or {}).get(w_key)
                if tpid:kill_pids.add(int(tpid))
            ns_out=subprocess.check_output(['netstat','-ano'],text=True,errors='ignore',timeout=5)
            for line in ns_out.splitlines():
                if '127.0.0.1:8765' in line and 'LISTENING' in line:
                    parts=line.split()
                    if parts and parts[-1].isdigit():kill_pids.add(int(parts[-1]))
            for kp in kill_pids:
                subprocess.run(['taskkill.exe','/PID',str(kp),'/T','/F'],capture_output=True,timeout=5)
        except Exception:
            pass
    handler=logging.handlers.RotatingFileHandler(a.root/'logs'/(a.role+'.log'),maxBytes=4000000,backupCount=3,encoding='utf-8')
    stream_handler=logging.StreamHandler()
    stream_handler.setLevel(logging.WARNING)
    logging.basicConfig(level=logging.INFO,handlers=[handler,stream_handler],format='%(asctime)s %(levelname)s %(message)s')
    if a.role=='news':
        from .news_worker import NewsWorker as Class
    elif a.role=='discover':
        from .universe_worker import UniverseWorker as Class
    elif a.role=='osint':
        from .osint_worker import OSINTWorker as Class
    elif a.role=='options':
        from .options_worker import OptionsWorker as Class
    elif a.role=='quant':
        from .quant_worker import QuantWorker as Class
    elif a.role=='ci_proto':
        from .ci_foundation_worker import CIFoundationWorker as Class
    elif a.role=='clairvoyant_oracle':
        from .clairvoyant_oracle import ClairvoyantCorrelationOracle as _OracleClass
        oracle = _OracleClass(a.root)
        if a.once:
            from .locking import exclusive
            with exclusive(a.root/'logs'/'clairvoyant_oracle_worker.lock'):
                print(json.dumps(oracle.run_cycle(run_genesis_arena=False, n_mutations=10), indent=2))
        else:
            oracle.run_daemon(interval_seconds=180.0)
        return
    else:
        from .intelligence_worker import IntelligenceWorker as Class
    worker=Class(a.root)
    if a.once:
        from .locking import exclusive
        with exclusive(a.root/'logs'/(a.role+'_worker.lock')):print(json.dumps(worker.cycle(),indent=2))
    else:worker.run()


if __name__=='__main__':main()
