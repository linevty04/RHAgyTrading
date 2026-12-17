"""Persistent, cash-constrained forward paper book using observed bid/ask prices.

These are simulated fills, not broker executions or evidence of executable alpha.
No Broker dependency is permitted in this module.
"""
import json
import math
import uuid
from datetime import datetime, timezone
from .research import predict
from .risk import validate_quote
from .types import age_seconds, utcnow


class ShadowBook:
    def __init__(self, ledger, config):
        self.ledger, self.config = ledger, config

    def list_open_book_versions(self):
        """Return all persisted `shadow_book:<version>` model versions that hold open paper positions (C10)."""
        versions = []
        if not hasattr(self.ledger, 'connect'):
            return versions
        with self.ledger.connect() as c:
            rows = c.execute("SELECT key, value FROM state WHERE key LIKE 'shadow_book:%'").fetchall()
        for row in rows:
            try:
                book = json.loads(row['value'])
            except Exception:
                continue
            if isinstance(book, dict) and book.get('positions'):
                ver = str(book.get('version') or str(row['key'])[len('shadow_book:'):])
                if ver:
                    versions.append(ver)
        return sorted(set(versions))

    def advance_all_books(self, active_model, features, quotes, session, equity, now=None):
        """Advance the active candidate shadow book AND all retired/other books with open positions (C10)."""
        active_version = str(active_model['version']) if isinstance(active_model, dict) and active_model.get('version') else None
        active_status = None
        if active_model is not None:
            active_status = self.cycle(active_model, features, quotes, session, equity, now=now)
        retired_results = {}
        for ver in self.list_open_book_versions():
            if ver == active_version:
                continue
            retired_results[ver] = self.cycle(
                {'version': ver},
                {},
                quotes,
                session,
                equity,
                now=now,
                exits_only=True,
            )
        return {
            'active': active_status,
            'retired_advanced': retired_results,
        }

    def cycle(self, model, features, quotes, session, equity, now=None, *, exits_only=False):
        if not session['open'] or session.get('market_hours', 'regular_hours') != 'regular_hours':
            return self.ledger.get('shadow_health', {}) if not exits_only else {'status': 'market_closed', 'model_version': model['version']}
        now = now or datetime.now(timezone.utc)
        version = model['version']
        key = 'shadow_book:' + version
        book = self.ledger.get(key)
        book_existed = book is not None
        if book is None:
            if exits_only:
                return {'status': 'no_open_book', 'model_version': version}
            if not math.isfinite(equity) or equity <= 0:
                raise ValueError('A positive observed paper capital baseline is required')
            book = {
                'version': version,
                'initial_capital': equity,
                'initial_cash': equity,
                'cash': equity,
                'peak_equity': equity,
                'max_drawdown': 0.0,
                'cum_return_pct': 0.0,
                'positions': {},
                'sessions': [],
                'closed': [],
                'entered': [],
                'created_at': utcnow(),
            }
        else:
            init_cap = float(book.get('initial_cash') or book.get('initial_capital') or equity or 1000.0)
            book['initial_capital'] = init_cap
            book['initial_cash'] = init_cap
        day = session['session']
        fresh = {}
        for s, q in (quotes or {}).items():
            if not isinstance(q, dict):
                continue
            q_norm = (
                {**q, 'received_at': q['observed_at'], 'source': 'robinhood', 'synthetic': False}
                if ('observed_at' in q and 'received_at' not in q and 'source' not in q and 'synthetic' not in q)
                else q
            )
            if not validate_quote(q_norm, self.config['quote_max_age_seconds'], now):
                fresh[s] = q_norm
        if not fresh:
            # Preserve existing behavior: never create a brand-new shadow book/session on stale quotes,
            # while explicitly marking existing open positions as mark_failed / stale_mark (C10).
            if book_existed and book.get('positions'):
                stale_syms = []
                for sym, pos in book['positions'].items():
                    pos['mark_failed'] = True
                    pos['stale_mark'] = True
                    stale_syms.append(sym)
                book['stale_mark_symbols'] = sorted(stale_syms)
                with self.ledger.transaction() as c:
                    c.execute('INSERT OR REPLACE INTO state VALUES (?,?)', (key, json.dumps(book, allow_nan=False)))
                return {
                    'status': 'waiting_for_fresh_quotes',
                    'model_version': version,
                    'mark_failed': True,
                    'stale_mark_positions': len(stale_syms),
                    'stale_mark_symbols': sorted(stale_syms),
                }
            return {'status': 'waiting_for_fresh_quotes', 'model_version': version}

        if day not in book['sessions']:
            book['sessions'].append(day)

        slippage = 0.001  # 10 bp per side in addition to observed spread; stress assumption.
        stale_mark_symbols = []
        deferred_exit_symbols = []
        for symbol, position in list(book['positions'].items()):
            q = fresh.get(symbol)
            if q and float(q.get('bid') or 0.0) > 0.0:
                position['last_bid'] = float(q['bid'])
                position['last_marked_at'] = now.isoformat()
                position['mark_failed'] = False
                position['stale_mark'] = False
            else:
                # C10: Mark missing/stale quotes explicitly on the position!
                position['mark_failed'] = True
                position['stale_mark'] = True
                stale_mark_symbols.append(symbol)
            held_sessions = len([s for s in book['sessions'] if s > position['session']])
            if held_sessions < 5:
                continue
            # C10: NEVER simulate an exit using a stale stored `last_bid` when no fresh quote exists
            # for THIS symbol (another symbol's fresh quote must NOT trigger closing this position!).
            if not q or float(q.get('bid') or 0.0) <= 0.0:
                position['exit_deferred'] = True
                position['exit_deferred_reason'] = 'missing_fresh_quote'
                deferred_exit_symbols.append(symbol)
                continue
            bid_px = float(q['bid'])
            exit_price = bid_px * (1 - slippage)
            proceeds = exit_price * position['quantity']
            outcome = {
                **position,
                'exit_price': exit_price,
                'exit_at': now.isoformat(),
                'exit_quote_observed_at': q.get('observed_at'),
                'net_pnl': proceeds - position['entry_cost'],
                'model_version': version,
                'source': 'observed_paper',
                'simulated_fill': True,
                'mark_failed': False,
                'stale_mark': False,
                'exit_deferred': False,
            }
            book['closed'].append(outcome)
            book['cash'] += proceeds
            del book['positions'][symbol]

        if not exits_only:
            entry_hurdle = float(model.get('shadow_entry_hurdle', self.config.get('shadow_entry_hurdle', 0.6)))
            scored = []
            for symbol, feature in (features or {}).items():
                if symbol in book['positions'] or symbol not in fresh or symbol + ':' + day in book['entered']:
                    continue
                if float(fresh[symbol].get('ask') or 0.0) < 5.0:
                    continue
                if not 0 <= age_seconds(feature['observed_at'], now) <= 4 * 86400:
                    continue
                p = predict(model, feature['features'])
                scored.append((p, symbol))
            eff_hurdle = entry_hurdle
            q_hurdle = self.config.get('shadow_quantile_hurdle')
            if q_hurdle is not None and len(scored) >= 8:
                sorted_p = sorted(s[0] for s in scored)
                q_idx = min(len(sorted_p) - 1, max(0, int(math.floor(float(q_hurdle) * len(sorted_p)))))
                eff_hurdle = min(entry_hurdle, max(0.50, sorted_p[q_idx]))
            candidates = [(p, sym) for p, sym in scored if p >= eff_hurdle]
            nav = book['cash'] + sum(p['quantity'] * p['last_bid'] for p in book['positions'].values())
            for probability, symbol in sorted(candidates, reverse=True):
                if len(book['positions']) >= self.config['max_positions']:
                    break
                entry_price = fresh[symbol]['ask'] * (1 + slippage)
                allocation = min(nav * 0.1, max(0, book['cash'] - nav * self.config['cash_reserve_fraction']))
                quantity = int(allocation / entry_price)
                if quantity <= 0:
                    continue
                position = {
                    'id': str(uuid.uuid5(uuid.NAMESPACE_URL, version + symbol + day)),
                    'symbol': symbol,
                    'quantity': quantity,
                    'entry_price': entry_price,
                    'entry_cost': quantity * entry_price,
                    'entry_at': now.isoformat(),
                    'session': day,
                    'probability': probability,
                    'last_bid': fresh[symbol]['bid'],
                    'last_marked_at': now.isoformat(),
                    'mark_failed': False,
                    'stale_mark': False,
                }
                book['positions'][symbol] = position
                book['cash'] -= position['entry_cost']
                book['entered'].append(symbol + ':' + day)

        nav_after = round(
            float(book['cash']) + sum(
                float(p['quantity']) * float(p.get('last_bid') or p.get('entry_price') or 0.0)
                for p in book['positions'].values()
            ),
            2,
        )
        init_base = max(1.0, float(book.get('initial_cash') or book.get('initial_capital') or equity))
        peak_eq = round(max(float(book.get('peak_equity') or init_base), nav_after, init_base), 2)
        cur_dd = round(max(0.0, (peak_eq - nav_after) / peak_eq), 4) if peak_eq > 0 else 0.0
        max_dd = round(max(float(book.get('max_drawdown') or 0.0), cur_dd), 4)
        cum_ret_pct = round((nav_after - init_base) / init_base * 100.0, 2)
        book['nav'] = nav_after
        book['peak_equity'] = peak_eq
        book['max_drawdown'] = max_dd
        book['cum_return_pct'] = cum_ret_pct
        book['stale_mark_symbols'] = sorted(stale_mark_symbols)
        book['deferred_exit_symbols'] = sorted(deferred_exit_symbols)
        # The book and its idempotent outcomes are committed together across crashes.
        with self.ledger.transaction() as c:
            c.execute('INSERT OR REPLACE INTO state VALUES (?,?)', (key, json.dumps(book, allow_nan=False)))
            for outcome in book['closed']:
                c.execute(
                    'INSERT OR IGNORE INTO events VALUES (?,?,?,?)',
                    ('paper:' + outcome['id'], 'paper_outcome', json.dumps(outcome), utcnow()),
                )
        try:
            shadow_fields = {
                'initial_cash': round(init_base, 2),
                'shadow_nav': nav_after,
                'shadow_peak_equity': peak_eq,
                'shadow_max_drawdown': max_dd,
                'shadow_cum_return_pct': cum_ret_pct,
                'shadow_completed_trades': len(book['closed']),
                'shadow_net_realized_pnl': round(sum(o['net_pnl'] for o in book['closed']), 2),
                'shadow_stale_mark_positions': len(stale_mark_symbols),
            }
            existing_reg = self.ledger.model(version) if hasattr(self.ledger, 'model') else None
            if isinstance(existing_reg, dict) and existing_reg.get('status'):
                rep_tbl = dict(existing_reg.get('report') or {})
                rep_tbl.update(shadow_fields)
                self.ledger.register_model(version, existing_reg['status'], rep_tbl)
            reg = self.ledger.get('model_registry')
            if isinstance(reg, dict) and version in reg and isinstance(reg[version], dict):
                rep = dict(reg[version].get('report') or {})
                rep.update(shadow_fields)
                reg[version]['report'] = rep
                self.ledger.set('model_registry', reg)
        except Exception:
            pass
        status = {
            'at': utcnow(),
            'status': 'advancing_retired_exits' if exits_only else 'collecting_forward_evidence',
            'model_version': version,
            'exits_only': bool(exits_only),
            'sessions': len(book['sessions']),
            'open_paper_positions': len(book['positions']),
            'completed_paper_trades': len(book['closed']),
            'net_realized_paper_pnl': sum(o['net_pnl'] for o in book['closed']),
            'initial_paper_capital': book['initial_capital'],
            'initial_cash': book['initial_cash'],
            'cash': book['cash'],
            'nav': nav_after,
            'peak_equity': peak_eq,
            'max_drawdown': max_dd,
            'cum_return_pct': cum_ret_pct,
            'stale_mark_positions': len(stale_mark_symbols),
            'stale_mark_symbols': sorted(stale_mark_symbols),
            'deferred_exit_symbols': sorted(deferred_exit_symbols),
            'fill_assumption': 'observed bid/ask plus 10bp adverse slippage each side; fills simulated',
            'live_eligible': False,
        }
        if not exits_only:
            self.ledger.set('shadow_health', status)
        return status
