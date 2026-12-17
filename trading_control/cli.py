"""Monitoring, reconciliation, research and evidence-gated model registration."""
import argparse
import hashlib
import json
import logging
import logging.handlers
from pathlib import Path
from .accounting import (
    clear_halt_reason,
    get_halt_reasons,
    record_external_flow,
    set_operator_halt,
)
from .ledger import Ledger
from .service import Controller
from .research import promotion_check, evaluate_walk_forward
from .locking import exclusive
from .types import (
    compute_policy_authorization_digest,
    compute_policy_manifest,
    utcnow,
    validate_control_config,
)


def authorize_policy(
    ledger,
    cfg,
    *,
    version: str,
    asset: str = 'option',
    strategy_id: str = '',
    reference: str = '',
    status: str = 'production',
    code_revision=None,
    artifact_digests=None,
) -> dict:
    """Record an independently signed, timestamped operator authorization for the exact current policy manifest (C08)."""
    ver = str(version or '').strip()
    if not ver:
        raise ValueError('--version is required for authorize-policy')
    ref = str(reference or '').strip()
    if not ref:
        raise ValueError('--reference (operator approval ticket/note) is required for authorize-policy')
    asset_norm = str(asset or 'option').strip().lower()
    if asset_norm not in ('option', 'equity'):
        raise ValueError(f'Unsupported asset for authorize-policy: {asset!r}')
    st_norm = str(status or 'production').strip().lower()
    if st_norm not in ('shadow', 'pilot', 'production', 'revoked', 'retired'):
        raise ValueError(f'Unsupported status for authorize-policy: {status!r}')

    validate_control_config(cfg, require_core_keys=True)
    eff_strategy = str(strategy_id or '').strip() or (
        'options_momentum_breakout' if asset_norm == 'option' else 'momentum'
    )
    manifest = compute_policy_manifest(
        cfg,
        asset=asset_norm,
        strategy_id=eff_strategy,
        version=ver,
        code_revision=code_revision,
        artifact_digests=artifact_digests,
    )
    prior = ledger.model(ver)
    prior_report = dict(prior['report']) if (isinstance(prior, dict) and isinstance(prior.get('report'), dict)) else {}
    auth_ts = utcnow()
    auth_digest = compute_policy_authorization_digest(
        version=ver,
        status=st_norm,
        asset=asset_norm,
        strategy_id=eff_strategy,
        policy_hash=manifest['policy_hash'],
        decision_policy_hash=manifest['decision_policy_hash'],
        risk_policy_hash=manifest['risk_policy_hash'],
        authorized_at=auth_ts,
        authorization_reference=ref,
        authority='operator_cli',
    )
    is_revoking = st_norm in ('revoked', 'retired')
    report = {
        **prior_report,
        'model_version': ver,
        'status': st_norm,
        'asset': asset_norm,
        'strategy': eff_strategy,
        'strategy_id': eff_strategy,
        'policy_hash': manifest['policy_hash'],
        'decision_policy_hash': manifest['decision_policy_hash'],
        'risk_policy_hash': manifest['risk_policy_hash'],
        'manifest': manifest,
        'policy_manifest': manifest,
        'code_revision': manifest.get('code_revision'),
        'artifact_digests': manifest.get('artifact_digests') or {},
        'tenor_min_dte': manifest['tenor_min_dte'],
        'tenor_max_dte': manifest['tenor_max_dte'],
        'operator_authorized': (st_norm in ('pilot', 'production')),
        'authorized_at': auth_ts if not is_revoking else prior_report.get('authorized_at'),
        'authorization_reference': ref if not is_revoking else prior_report.get('authorization_reference'),
        'authorization_source': 'operator_cli',
        'authorization_digest': auth_digest if not is_revoking else None,
        'revoked': is_revoking,
        'revoked_at': auth_ts if is_revoking else None,
        'revocation_reference': ref if is_revoking else None,
        'verified_at': auth_ts,
    }
    ledger.register_model(ver, st_norm, report)
    ev_kind = 'policy_authorization_revoked' if is_revoking else 'operator_policy_authorization'
    ledger.record(
        f'{ev_kind}:{ver}:{auth_digest[:16]}',
        ev_kind,
        {
            'version': ver,
            'status': st_norm,
            'asset': asset_norm,
            'strategy_id': eff_strategy,
            'policy_hash': manifest['policy_hash'],
            'decision_policy_hash': manifest['decision_policy_hash'],
            'risk_policy_hash': manifest['risk_policy_hash'],
            'code_revision': manifest.get('code_revision'),
            'artifact_digests': manifest.get('artifact_digests') or {},
            'authorization_reference': ref,
            'authorization_digest': auth_digest,
            'authorization_source': 'operator_cli',
            'authorized_at': auth_ts,
        },
    )
    return {
        'authorized': not is_revoking,
        'version': ver,
        'status': st_norm,
        'asset': asset_norm,
        'strategy_id': eff_strategy,
        'policy_hash': manifest['policy_hash'],
        'decision_policy_hash': manifest['decision_policy_hash'],
        'risk_policy_hash': manifest['risk_policy_hash'],
        'code_revision': manifest.get('code_revision'),
        'artifact_digests': manifest.get('artifact_digests') or {},
        'authorized_at': auth_ts,
        'authorization_reference': ref,
        'authorization_digest': auth_digest,
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        'command',
        choices=['run', 'once', 'status', 'research', 'evaluate', 'promote', 'authorize-policy', 'halt', 'resume', 'record-flow'],
    )
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--input', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--version')
    p.add_argument('--asset', default='option', choices=['option', 'equity'])
    p.add_argument('--strategy', default='')
    p.add_argument('--status', default='production', choices=['shadow', 'pilot', 'production', 'revoked', 'retired'])
    p.add_argument('--code-revision', default=None)
    p.add_argument('--artifact', action='append', default=[])
    p.add_argument('--amount', type=float)
    p.add_argument('--reference')
    p.add_argument('--reason-key', default='operator')
    p.add_argument('--authority', default='operator')
    p.add_argument('--reset-anchor-equity', type=float, default=None)
    p.add_argument('--occurred-at', default=None)
    p.add_argument('--session-date', default=None)
    a = p.parse_args(argv)
    root = a.root
    (root / 'logs').mkdir(parents=True, exist_ok=True)
    log_name = 'research.log' if a.command == 'research' else ('control.log' if a.command == 'run' else 'control_cli.log')
    handler = logging.handlers.RotatingFileHandler(
        root / 'logs' / log_name, maxBytes=5000000, backupCount=3, encoding='utf-8', delay=True
    )
    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.WARNING)
    logging.basicConfig(
        level=logging.INFO,
        handlers=[handler, stream_handler],
        format='%(asctime)s %(levelname)s %(message)s',
    )
    if handler not in logging.getLogger().handlers:
        handler.close()
    ledger = Ledger(
        root / 'database/control.db',
        readonly=(a.command == 'status' and (root / 'database/control.db').exists()),
    )
    if a.command == 'status':
        from .discovery_store import DiscoveryStore
        d_path = root / 'database/discovery.db'
        d_store = DiscoveryStore(d_path, readonly=True) if d_path.exists() else None
        disc_health = {}
        for name in ('news', 'discover', 'osint', 'options', 'quant', 'intelligence', 'ci_proto'):
            val = ledger.get(name + '_health')
            if val is None and d_store is not None:
                try:
                    val = d_store.get(name + '_health')
                except Exception:
                    val = None
            if val is None and (root / 'logs' / (name + '_health.json')).exists():
                try:
                    val = json.loads((root / 'logs' / (name + '_health.json')).read_text(encoding='utf-8-sig'))
                except Exception:
                    val = None
            disc_health[name] = val
        result = {
            'health': ledger.get('health'),
            'research': ledger.get('research_health'),
            'risk': ledger.get('risk_marks'),
            'pending_orders': len(ledger.pending()),
            'halt': ledger.get('halt'),
            'halt_reasons': get_halt_reasons(ledger),
            'shadow': ledger.get('shadow_health'),
            'discovery': disc_health,
        }
    elif a.command == 'halt':
        halt_res = set_operator_halt(ledger, a.reference or 'Operator halt')
        result = {'halted': True, 'halt': halt_res['halt'], 'halt_reasons': halt_res['halt_reasons']}
    elif a.command == 'resume':
        result = clear_halt_reason(
            ledger,
            a.reason_key or 'operator',
            authority=a.authority or 'operator',
            detail={'reference': a.reference or ''},
            reset_anchor_equity=a.reset_anchor_equity,
        )
    elif a.command == 'record-flow':
        if a.amount is None or not a.reference:
            p.error('--amount and broker --reference required')
        rec = record_external_flow(
            ledger,
            a.amount,
            flow_id=a.reference,
            occurred_at=a.occurred_at,
            session_date=a.session_date,
            source='cli',
            raise_on_duplicate=True,
        )
        result = {'flow_recorded': rec['amount'], 'flow_id': rec['flow_id'], 'session_date': rec['session_date']}
    elif a.command == 'evaluate':
        if not a.input:
            p.error('--input JSON dataset required')
        result = evaluate_walk_forward(json.loads(a.input.read_text()))
    elif a.command == 'promote':
        if not a.input or not a.version:
            p.error('--input evidence report and --version required')
        report = json.loads(a.input.read_text())
        result = promotion_check(report)
        if report.get('model_version') != a.version:
            raise ValueError('Evidence must name the exact model version')
        if not result['eligible_for_pilot']:
            raise ValueError('; '.join(result['reasons']))
        ledger.register_model(a.version, 'pilot', report)
        result['note'] = 'Pilot registered; live execution is not enabled by this command.'
    elif a.command == 'authorize-policy':
        if not a.version or not a.reference:
            p.error('--version and --reference required')
        cfg_path = a.input if a.input else (root / 'trading_control/config.json')
        cfg_obj = json.loads(cfg_path.read_text(encoding='utf-8-sig'))
        art_digests = {}
        for item in (a.artifact or []):
            if '=' not in str(item):
                p.error(f'--artifact must use name=digest_or_path format (got {item!r})')
            k_art, v_art = str(item).split('=', 1)
            k_art = k_art.strip()
            v_art = v_art.strip()
            cand_p = Path(v_art)
            if not cand_p.is_absolute() and (root / cand_p).is_file():
                cand_p = root / cand_p
            if cand_p.is_file():
                art_digests[k_art] = hashlib.sha256(cand_p.read_bytes()).hexdigest()
            else:
                art_digests[k_art] = v_art
        result = authorize_policy(
            ledger,
            cfg_obj,
            version=a.version,
            asset=a.asset,
            strategy_id=a.strategy,
            reference=a.reference,
            status=a.status,
            code_revision=a.code_revision,
            artifact_digests=art_digests or None,
        )
    elif a.command == 'research':
        from .research_service import ResearchService
        ResearchService(root).run()
        return
    elif a.command == 'once':
        with exclusive(root / 'logs/control_service.lock'):
            result = Controller(root).cycle()
    else:
        Controller(root).run()
        return
    output = json.dumps(result, indent=2, allow_nan=False)
    if a.output:
        a.output.write_text(output, encoding='utf-8')
    print(output)


if __name__ == '__main__':
    main()
