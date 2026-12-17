import hashlib
import json
import logging
import math
import os
import time
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional
from .broker import Broker
from .discovery_store import DiscoveryStore
from .ledger import Ledger
from .types import utcnow


def compute_file_fingerprint(path: Path) -> Optional[str]:
    """Return SHA-256 hex digest of a file's contents, or None if absent/unreadable."""
    try:
        p = Path(path)
        if not p.is_file():
            return None
        digest = hashlib.sha256()
        with p.open('rb') as fh:
            for chunk in iter(lambda: fh.read(65536), b''):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


def snapshot_watched_fingerprints(paths: Iterable[Path]) -> Dict[str, Optional[str]]:
    """Snapshot {resolved_path: sha256_or_None} for every watched dependency file."""
    snap: Dict[str, Optional[str]] = {}
    for p in paths:
        try:
            key = str(Path(p).resolve())
        except OSError:
            key = str(p)
        snap[key] = compute_file_fingerprint(Path(p))
    return snap


def detect_watched_changes(
    baseline: Dict[str, Optional[str]],
    paths: Iterable[Path],
) -> List[str]:
    """Return sorted list of watched file paths whose SHA-256 fingerprint changed (including rollbacks to older mtimes)."""
    current = snapshot_watched_fingerprints(paths)
    changed: List[str] = []
    for key in sorted(set(baseline.keys()) | set(current.keys())):
        if baseline.get(key) != current.get(key):
            changed.append(key)
    return changed


def _read_system_generation(root: Path) -> Optional[str]:
    try:
        gen_path = Path(root) / 'logs' / 'system_generation.json'
        if not gen_path.exists():
            return None
        data = json.loads(gen_path.read_text(encoding='utf-8-sig'))
        if isinstance(data, dict) and data.get('generation_id'):
            return str(data['generation_id'])
    except Exception:
        pass
    return None


def finite(value, default=None):
    try:
        value=float(value)
        return value if math.isfinite(value) else default
    except (ValueError,TypeError):
        return default


def fetch(url, *, body=None, headers=None, timeout=8, max_bytes=8000000):
    h={'User-Agent':'RHDiscovery/2.0','Accept':'application/json, application/xml, text/xml, */*'}
    h.update(headers or {})
    if body is not None:h['Content-Type']='application/json'
    req=urllib.request.Request(url,data=json.dumps(body).encode() if body is not None else None,headers=h)
    with urllib.request.urlopen(req,timeout=timeout) as response:
        raw=response.read(max_bytes+1)
    if len(raw)>max_bytes:raise ValueError('Source response exceeds size budget')
    return raw


class Worker:
    role='worker'
    def __init__(self, root, broker=None):
        self.root=Path(root)
        self.ledger=Ledger(self.root/'database/control.db')
        self.store=DiscoveryStore(self.root/'database/discovery.db')
        self._broker=broker
        self.reload()

    def reload(self):
        self.cfg=json.loads((self.root/'trading_control/discovery_config.json').read_text(encoding='utf-8-sig'))
        self.control=json.loads((self.root/'trading_control/config.json').read_text(encoding='utf-8-sig'))
        if self._broker is not None and hasattr(self._broker, 'shared_rate'):
            self._broker.shared_rate = float(
                (self.control.get('broker') or {}).get('requests_per_second')
                or self.control.get('requests_per_second')
                or 3.0
            )

    @property
    def broker(self):
        if self._broker is None:
            shared_rps = float((self.control.get('broker') or {}).get('requests_per_second') or self.control.get('requests_per_second') or 3.0)
            local_rps = 1.8 if getattr(self, 'role', '') == 'options' else 0.8
            self._broker=Broker(self.root/'rh_credentials.json',allow_writes=False,requests_per_second=local_rps,shared_requests_per_second=shared_rps)
            self._broker.initialize()
        return self._broker

    @broker.setter
    def broker(self, value):
        self._broker=value

    def health(self, **status):
        gen_id=_read_system_generation(self.root)
        base={'at':utcnow(),'worker':self.role,'pid':os.getpid(),'status':'healthy'}
        if gen_id:
            base['generation_id']=gen_id
        status={**base,**status}
        self.ledger.set(self.role+'_health',status)
        folder=self.root/'logs';folder.mkdir(exist_ok=True)
        target=folder/(self.role+'_health.json')
        temp=folder/(self.role+'_health.json.tmp')
        payload=json.dumps(status,indent=2,allow_nan=False)
        temp.write_text(payload,encoding='utf-8')
        for attempt in range(5):
            try:
                os.replace(temp,target)
                return status
            except PermissionError:
                time.sleep(0.02*(attempt+1))
        try:
            target.write_text(payload,encoding='utf-8')
            temp.unlink(missing_ok=True)
        except OSError:
            pass
        return status

    def rotation(self, symbols, count, key=None):
        symbols=list(dict.fromkeys(symbols))
        if not symbols:return []
        key=key or self.role+'_cursor'
        start=self.store.get(key,0)%len(symbols)
        selected=[symbols[(start+i)%len(symbols)] for i in range(min(count,len(symbols)))]
        self.store.set(key,(start+len(selected))%len(symbols))
        return selected

    def run(self):
        import inspect
        import psutil
        from .locking import exclusive
        pkg_dir=Path(__file__).resolve().parent
        watched_files=set(pkg_dir.glob('*.py'))|{
            Path(inspect.getfile(self.__class__)),
            self.root/'Options_Trading_Campaign'/'gpu_options_pricer.py',
            self.root/'Options_Trading_Campaign'/'feed_sediment_calibrator.py',
            self.root/'Options_Trading_Campaign'/'headlinefeed_client.py',
            self.root/'Options_Trading_Campaign'/'osint_radar.py',
            self.root/'engine'/'qlab_quantum_portfolio_optimizer.py',
            self.root/'engine'/'qlab_dynamic_capital_harvester.py',
            self.root/'engine'/'weekend_historical_regression.py',
            self.root/'engine'/'portfolio_monitor.py',
            self.root/'engine'/'quant_analyzer.py',
        }
        startup_fingerprints=snapshot_watched_fingerprints(watched_files)
        startup_ppid=os.getppid()
        track_ppid=bool(startup_ppid and psutil.pid_exists(startup_ppid))
        raw_handoff_ppid=os.environ.get('TRADING_HANDOFF_PARENT_PID','').strip()
        handoff_ppid=int(raw_handoff_ppid) if raw_handoff_ppid.isdigit() else 0
        track_handoff=bool(handoff_ppid > 0 and psutil.pid_exists(handoff_ppid))
        stop_flag=self.root/'logs'/'graceful_stop.flag'
        rotate_flag=self.root/'logs'/f'rotate_logs_{self.role}.flag'
        with exclusive(self.root/'logs'/(self.role+'_worker.lock')):
            while True:
                if stop_flag.exists():
                    logging.info('Graceful stop requested; %s exiting cleanly',self.role)
                    return
                if rotate_flag.exists():
                    logging.info('Cooperative log rotation requested (%s); %s exiting cleanly at cycle boundary',rotate_flag.name,self.role)
                    return
                if (track_ppid and not psutil.pid_exists(startup_ppid)) or (track_handoff and not psutil.pid_exists(handoff_ppid)):
                    logging.info('Parent supervisor %s (handoff=%s) exited; %s exiting cleanly',startup_ppid,handoff_ppid,self.role)
                    return
                try:
                    changed_files=detect_watched_changes(startup_fingerprints,watched_files)
                    if changed_files:
                        logging.info('Detected content fingerprint change in %s (%s); exiting for supervisor respawn',self.role,', '.join(Path(c).name for c in changed_files[:5]))
                        return
                except Exception:
                    pass
                started=time.monotonic()
                try:
                    self.reload()
                    result=self.cycle()
                    logging.info('%s',json.dumps(result,allow_nan=False))
                except Exception as exc:
                    logging.exception('%s failed',self.role)
                    self.health(status='degraded',error=type(exc).__name__+': '+str(exc)[:250])
                    self._broker=None
                if stop_flag.exists():
                    logging.info('Graceful stop requested after %s cycle; exiting cleanly',self.role)
                    return
                if rotate_flag.exists():
                    logging.info('Cooperative log rotation requested after %s cycle; exiting cleanly',self.role)
                    return
                is_open_sess=True
                try:
                    from .calendar import market_session
                    is_open_sess=bool(market_session().get('open',False))
                except Exception:
                    is_open_sess=True
                iv_map=(self.cfg.get('intervals') if is_open_sess else (self.cfg.get('intervals_offhours') or self.cfg.get('intervals'))) or {}
                delay=iv_map.get(self.role,(self.cfg.get('intervals') or {}).get(self.role,300))
                rem=max(10.0,float(delay)-(time.monotonic()-started))
                sleep_end=time.monotonic()+rem
                while time.monotonic() < sleep_end:
                    if stop_flag.exists():
                        logging.info('Graceful stop requested during %s sleep; exiting cleanly',self.role)
                        return
                    if rotate_flag.exists():
                        logging.info('Cooperative log rotation requested during %s sleep; exiting cleanly',self.role)
                        return
                    if (track_ppid and not psutil.pid_exists(startup_ppid)) or (track_handoff and not psutil.pid_exists(handoff_ppid)):
                        logging.info('Parent supervisor %s (handoff=%s) exited; %s exiting cleanly',startup_ppid,handoff_ppid,self.role)
                        return
                    try:
                        changed_files=detect_watched_changes(startup_fingerprints,watched_files)
                        if changed_files:
                            logging.info('Detected content fingerprint change in %s during sleep (%s); exiting for supervisor respawn',self.role,', '.join(Path(c).name for c in changed_files[:5]))
                            return
                    except Exception:
                        pass
                    time.sleep(min(1.5, max(0.2, sleep_end - time.monotonic())))
