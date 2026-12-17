"""Schema-discovered Robinhood MCP transport; writes never retry implicitly."""
import http.client
import inspect
import io
import json
import os
import random
import ssl
import threading
import time
import uuid
import urllib.request
import urllib.parse
import urllib.error
import weakref
from pathlib import Path
from .locking import exclusive
from .types import utcnow

_ORIG_URLOPEN = urllib.request.urlopen

# Order pre-flight review calls sit on the live execution hot path and receive
# 'mutation' rate-limit priority (0.35s cap) while remaining semantically read-only.
_REVIEW_MUTATION_PRIORITY_TOOLS = frozenset({
    'review_equity_order',
    'review_option_order',
    'review_advanced_order',
})

_STALE_SOCKET_ERRORS = (
    http.client.RemoteDisconnected,
    http.client.BadStatusLine,
    http.client.CannotSendRequest,
    http.client.ResponseNotReady,
    ConnectionResetError,
    BrokenPipeError,
    ConnectionAbortedError,
)


def _urlopen_is_patched():
    fn = urllib.request.urlopen
    return (
        fn is not _ORIG_URLOPEN
        or getattr(fn, '__module__', None) != 'urllib.request'
        or getattr(fn, '__name__', None) != 'urlopen'
    )


def _close_pool_conns(lock, conns_by_key):
    with lock:
        items = list(conns_by_key.values())
        conns_by_key.clear()
    for bucket in items:
        for conn, _ts in bucket:
            try:
                conn.close()
            except Exception:
                pass


class _HTTPSKeepAlivePool:
    """Thread-safe persistent HTTP/1.1 Keep-Alive connection pool using http.client."""

    def __init__(self, max_per_host=4, max_idle_seconds=45.0):
        self.max_per_host = max(1, int(max_per_host))
        self.max_idle_seconds = max(5.0, float(max_idle_seconds))
        self._lock = threading.Lock()
        self._conns = {}
        self._ssl_ctx = ssl.create_default_context()
        self._finalizer = weakref.finalize(self, _close_pool_conns, self._lock, self._conns)

    def _checkout(self, key, timeout, max_idle_override=None):
        now = time.monotonic()
        max_idle = self.max_idle_seconds if max_idle_override is None else min(self.max_idle_seconds, float(max_idle_override))
        stale = []
        chosen = None
        with self._lock:
            bucket = self._conns.get(key)
            while bucket:
                conn, last_used = bucket.pop()
                if (now - last_used) <= max_idle and getattr(conn, 'sock', None) is not None:
                    chosen = conn
                    break
                stale.append(conn)
        for dead in stale:
            try:
                dead.close()
            except Exception:
                pass
        if chosen is not None:
            try:
                chosen.timeout = timeout
                if getattr(chosen, 'sock', None) is not None:
                    chosen.sock.settimeout(timeout)
            except OSError:
                try:
                    chosen.close()
                except Exception:
                    pass
                chosen = None
            else:
                return chosen, True
        scheme, host, port = key
        if scheme == 'https':
            conn = http.client.HTTPSConnection(host, port, timeout=timeout, context=self._ssl_ctx)
        else:
            conn = http.client.HTTPConnection(host, port, timeout=timeout)
        return conn, False

    def _checkin(self, key, conn):
        now = time.monotonic()
        overflow = None
        with self._lock:
            bucket = self._conns.setdefault(key, [])
            if len(bucket) < self.max_per_host and getattr(conn, 'sock', None) is not None:
                bucket.append((conn, now))
            else:
                overflow = conn
        if overflow is not None:
            try:
                overflow.close()
            except Exception:
                pass

    def post(self, url, body_bytes, headers, timeout=15.0, allow_stale_retry=True):
        parsed = urllib.parse.urlsplit(url)
        scheme = parsed.scheme.lower()
        host = parsed.hostname
        if not host or scheme not in ('https', 'http'):
            raise BrokerError('Invalid broker URL')
        port = parsed.port or (443 if scheme == 'https' else 80)
        target = parsed.path or '/'
        if parsed.query:
            target = target + '?' + parsed.query
        key = (scheme, host, port)

        req_headers = dict(headers)
        req_headers.setdefault('Connection', 'keep-alive')
        req_headers.setdefault('Content-Length', str(len(body_bytes)))

        for stale_try in range(2):
            max_idle_lim = 15.0 if not allow_stale_retry else None
            conn, reused = self._checkout(key, timeout, max_idle_override=max_idle_lim)
            try:
                conn.request('POST', target, body=body_bytes, headers=req_headers)
                resp = conn.getresponse()
                raw = resp.read()
                status = int(resp.status)
                reason = resp.reason or ''
                resp_headers = resp.headers
                conn_hdr = str(resp.getheader('Connection') or '').lower()
                keep = (
                    not getattr(resp, 'will_close', True)
                    and conn_hdr != 'close'
                    and getattr(resp, 'version', 10) >= 11
                    and status < 500
                )
                if keep:
                    self._checkin(key, conn)
                else:
                    try:
                        conn.close()
                    except Exception:
                        pass
                if status >= 400:
                    raise urllib.error.HTTPError(url, status, reason, resp_headers, io.BytesIO(raw))
                return resp_headers, raw
            except urllib.error.HTTPError:
                raise
            except _STALE_SOCKET_ERRORS:
                try:
                    conn.close()
                except Exception:
                    pass
                if reused and allow_stale_retry and stale_try == 0:
                    continue
                raise
            except Exception:
                try:
                    conn.close()
                except Exception:
                    pass
                raise

    def close(self):
        _close_pool_conns(self._lock, self._conns)


class BrokerError(RuntimeError):
    pass


class UnknownSubmission(BrokerError):
    pass


def decode_response(raw, request_id):
    text = raw.decode('utf-8').replace('\r\n', '\n').replace('\r', '\n')
    if text.lstrip().startswith('{'):
        obj = json.loads(text)
        if obj.get('id') != request_id:
            raise BrokerError('Response ID mismatch')
        return obj
    # Each SSE event is a separate message, not concatenated JSON documents.
    for event in text.split('\n\n'):
        lines = [line[5:].lstrip() for line in event.splitlines() if line.startswith('data:')]
        if not lines:
            continue
        payload_text = '\n'.join(lines).strip()
        if not payload_text:
            continue
        try:
            obj = json.loads(payload_text)
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get('id') == request_id:
            return obj
    raise BrokerError('No matching JSON-RPC response')


class Broker:
    def __init__(self, credentials, allow_writes=False, requests_per_second=3.0, shared_requests_per_second=None, priority=None, use_keepalive=True):
        self.credentials = Path(credentials)
        self.allow_writes = allow_writes
        self.rate = float(requests_per_second)
        self.shared_rate = float(shared_requests_per_second) if shared_requests_per_second is not None else None
        self.priority = str(priority) if priority is not None else ('high' if allow_writes else 'normal')
        self.use_keepalive = bool(use_keepalive)
        self.last_request = 0
        self.session = None
        self.seq = 0
        self.schemas = {}
        self._state_lock = threading.Lock()
        self._pool = _HTTPSKeepAlivePool()

    def close(self):
        pool = getattr(self, '_pool', None)
        if pool is not None:
            pool.close()

    def _read_credentials(self):
        for attempt in range(4):
            try:
                return json.loads(self.credentials.read_text(encoding='utf-8-sig'))
            except (PermissionError, FileNotFoundError, json.JSONDecodeError):
                if attempt == 3:
                    raise
                time.sleep(0.02 * (attempt + 1))

    def _http_post(self, url, body_bytes, headers, timeout=15.0, allow_stale_retry=True):
        if (not self.use_keepalive) or _urlopen_is_patched():
            request = urllib.request.Request(url, data=body_bytes, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.headers, response.read()
        return self._pool.post(
            url,
            body_bytes,
            headers,
            timeout=timeout,
            allow_stale_retry=allow_stale_retry,
        )

    def _refresh(self, previous_token):
        lock_path = self.credentials.with_suffix('.refresh.lock')
        for attempt in range(60):
            try:
                with exclusive(lock_path):
                    creds = self._read_credentials()
                    if creds.get('accessToken') != previous_token:
                        return
                    body = urllib.parse.urlencode({'grant_type': 'refresh_token',
                        'refresh_token': creds['refreshToken'], 'client_id': creds['clientId']}).encode()
                    req = urllib.request.Request(creds.get('tokenEndpoint', 'https://api.robinhood.com/oauth2/token/'),
                        data=body, headers={'Content-Type': 'application/x-www-form-urlencoded'})
                    with urllib.request.urlopen(req, timeout=15) as response:
                        tokens = json.load(response)
                    if not tokens.get('access_token'):
                        raise BrokerError('OAuth refresh failed')
                    creds['accessToken'] = tokens['access_token']
                    creds['refreshToken'] = tokens.get('refresh_token', creds['refreshToken'])
                    temp = self.credentials.with_name(self.credentials.name + '.' + uuid.uuid4().hex + '.tmp')
                    try:
                        with open(temp, 'x', encoding='utf-8') as stream:
                            json.dump(creds, stream)
                            stream.flush()
                            os.fsync(stream.fileno())
                        os.replace(temp, self.credentials)
                    finally:
                        temp.unlink(missing_ok=True)
                    return
            except (PermissionError, OSError):
                try:
                    creds = self._read_credentials()
                    if creds.get('accessToken') != previous_token:
                        return
                except Exception:
                    pass
                if attempt == 59:
                    raise
                time.sleep(0.25)

    def rpc(self, method, params=None, mutation=False, notification=False, priority=None):
        with self._state_lock:
            self.seq += 1
            req_id = self.seq
        payload = {'jsonrpc': '2.0', 'method': method, 'params': params or {}}
        if not notification:
            payload['id'] = req_id
        body_bytes = json.dumps(payload).encode()

        if priority is not None:
            eff_prio = str(priority)
        elif mutation:
            eff_prio = 'mutation'
        else:
            tool_name = (params or {}).get('name') if method == 'tools/call' and isinstance(params, dict) else None
            if tool_name in _REVIEW_MUTATION_PRIORITY_TOOLS:
                eff_prio = 'mutation'
            else:
                eff_prio = getattr(self, 'priority', 'normal')

        for attempt in range(3 if not mutation else 1):
            creds = self._read_credentials()
            token = creds['accessToken']
            url = creds.get('serverUrl', 'https://agent.robinhood.com/mcp/trading')
            if urllib.parse.urlparse(url).hostname != 'agent.robinhood.com':
                raise BrokerError('Unexpected broker origin')
            # Avoid double-throttling: wait_for_slot() is the single authoritative synchronized
            # rate limiter across all workers and priorities (no redundant local 1/self.rate sleep).
            from .broker_budget import wait_for_slot
            eff_rate = float(self.shared_rate if self.shared_rate is not None else self.rate)
            if eff_prio and eff_prio != 'normal':
                wait_for_slot(self.credentials.parent/'database/broker_requests.db', rate=eff_rate, priority=eff_prio)
            else:
                wait_for_slot(self.credentials.parent/'database/broker_requests.db', rate=eff_rate)
            self.last_request = time.monotonic()
            headers = {'Content-Type': 'application/json', 'Accept': 'application/json, text/event-stream',
                       'Authorization': 'Bearer ' + token}
            with self._state_lock:
                cur_session = self.session
            if cur_session:
                headers['Mcp-Session-Id'] = cur_session
            try:
                resp_headers, raw = self._http_post(
                    url,
                    body_bytes,
                    headers,
                    timeout=15.0,
                    allow_stale_retry=(not mutation),
                )
                if resp_headers is not None:
                    new_sess = resp_headers.get('Mcp-Session-Id') or resp_headers.get('mcp-session-id')
                    if new_sess:
                        with self._state_lock:
                            self.session = new_sess
                if notification and not raw.strip():
                    return {}
                result = decode_response(raw, req_id)
                if result.get('error'):
                    raise BrokerError('JSON-RPC error: ' + str(result['error'].get('code')))
                return result.get('result', {})
            except urllib.error.HTTPError as exc:
                code = exc.code
                hdrs = exc.headers
                try:
                    exc.close()
                except Exception:
                    pass
                if not mutation and code == 401 and attempt == 0:
                    self._refresh(token)
                    continue
                if not mutation and code == 429 and attempt < 2:
                    try:
                        hdr_val = hdrs.get('Retry-After', 2 ** attempt) if hdrs else (2 ** attempt)
                        pause = min(30, max(1, float(hdr_val)))
                    except (ValueError, TypeError):
                        pause = 5
                    time.sleep(pause)
                    continue
                if not mutation and code in (500, 502, 503, 504) and attempt < 2:
                    base = 0.5 if attempt == 0 else 1.5
                    time.sleep(base + random.uniform(0.0, 0.25))
                    continue
                if mutation:
                    raise UnknownSubmission('Submission needs broker reconciliation; HTTP ' + str(code)) from None
                raise BrokerError('Broker HTTP ' + str(code)) from None
            except (TimeoutError, OSError, http.client.HTTPException) as exc:
                if mutation:
                    raise UnknownSubmission('Submission outcome is unknown; reconcile before retry') from None
                if attempt < 2:
                    base = 0.5 if attempt == 0 else 1.5
                    time.sleep(base + random.uniform(0.0, 0.25))
                    continue
                raise BrokerError('Broker transport or payload failure: ' + type(exc).__name__) from None
            except ValueError as exc:
                if mutation:
                    raise UnknownSubmission('Submission outcome is unknown; reconcile before retry') from None
                raise BrokerError('Broker transport or payload failure: ' + type(exc).__name__) from None
        raise BrokerError('Read retry budget exhausted')

    def initialize(self):
        self.rpc('initialize', {'protocolVersion': '2024-11-05', 'capabilities': {},
                               'clientInfo': {'name': 'trading-control', 'version': '1.0'}})
        self.rpc('notifications/initialized', notification=True)
        params, seen = {}, set()
        while True:
            result = self.rpc('tools/list', params)
            self.schemas.update({t['name']: t for t in result.get('tools', [])})
            cursor = result.get('nextCursor')
            if not cursor:
                break
            if cursor in seen:
                raise BrokerError('Repeated discovery cursor')
            seen.add(cursor)
            params = {'cursor': cursor}
        return self.schemas

    def call(self, name, arguments):
        if name not in self.schemas:
            raise BrokerError('Tool unavailable: ' + name)
        schema = self.schemas[name]
        read_only = schema.get('annotations', {}).get('readOnlyHint', False)
        # Explicit read/review allowlist supplements conservative broker annotations.
        safe_read = name.startswith('get_') or name.startswith('review_') or name in ('search', 'preview_scan', 'run_scan')
        mutation = name.startswith(('place_', 'cancel_', 'exercise_', 'replace_')) or not (read_only or safe_read)
        if mutation and (not self.allow_writes or name not in ('place_equity_order', 'place_option_order',
                            'cancel_equity_order', 'cancel_option_order', 'place_advanced_order', 'cancel_advanced_order')):
            raise BrokerError('Mutation outside execution authority')
        spec = schema['inputSchema']
        if any(k not in arguments for k in spec.get('required', [])):
            raise BrokerError('Required broker arguments missing')
        if spec.get('additionalProperties') is False and set(arguments) - set(spec.get('properties', {})):
            raise BrokerError('Unknown broker arguments')
        call_priority = 'mutation' if (mutation or name in _REVIEW_MUTATION_PRIORITY_TOOLS) else None
        rpc_accepts_priority = True
        if 'rpc' in self.__dict__:
            try:
                sig = inspect.signature(self.rpc)
                rpc_accepts_priority = (
                    'priority' in sig.parameters
                    or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                )
            except (TypeError, ValueError):
                rpc_accepts_priority = True
        from .broker_budget import BrokerRateLimitTimeout
        result = None
        for attempt in range(3 if not mutation else 1):
            try:
                if rpc_accepts_priority:
                    result = self.rpc('tools/call', {'name': name, 'arguments': arguments}, mutation=mutation, priority=call_priority)
                else:
                    result = self.rpc('tools/call', {'name': name, 'arguments': arguments}, mutation=mutation)
            except BrokerRateLimitTimeout:
                if mutation or attempt >= 2:
                    raise
                time.sleep(1.0 * (attempt + 1))
                continue
            if not result.get('isError'):
                break
            if not mutation and attempt < 2:
                time.sleep(1.0 * (attempt + 1))
        if result.get('isError'):
            raise BrokerError('Broker rejected tool request: ' + name)
        structured = result.get('structuredContent')
        if structured is not None:
            return structured.get('data', structured)
        for block in result.get('content', []):
            if block.get('type') == 'text':
                try:
                    parsed = json.loads(block['text'])
                    return parsed.get('data', parsed)
                except (ValueError, AttributeError):
                    if name == 'get_sec_filing' and isinstance(block.get('text'), str) and block['text'].strip():
                        return {'text': block['text']}
        raise BrokerError('Missing structured broker result')

    def pages_with_meta(self, name, arguments, field, max_pages=100):
        """Fetch paginated broker results with explicit coverage, truncation, cursor, and error metadata (C03).

        Never silently treats a null list as complete, never swallows a page 2+ BrokerError as complete,
        and never silently discards an outstanding continuation cursor at `max_pages`.
        """
        rows, seen = [], set()
        args = dict(arguments)
        page_count = 0
        limit = max(1, int(max_pages))
        while True:
            try:
                data = self.call(name, args)
            except BrokerError as exc:
                return {
                    'rows': rows,
                    'complete': False,
                    'truncated': page_count > 0,
                    'next_cursor': args.get('cursor'),
                    'pages_fetched': page_count,
                    'error': str(exc),
                    'null_payload': False,
                    'source_time': utcnow(),
                }
            page_count += 1
            if not isinstance(data, dict) or field not in data:
                return {
                    'rows': rows,
                    'complete': False,
                    'truncated': page_count > 1,
                    'next_cursor': args.get('cursor'),
                    'pages_fetched': page_count,
                    'error': 'Incomplete paginated broker result',
                    'null_payload': False,
                    'source_time': utcnow(),
                }
            val = data[field]
            if val is None:
                return {
                    'rows': rows,
                    'complete': False,
                    'truncated': page_count > 1,
                    'next_cursor': data.get('next') or data.get('next_cursor'),
                    'pages_fetched': page_count,
                    'error': 'Null paginated broker result',
                    'null_payload': True,
                    'source_time': utcnow(),
                }
            if not isinstance(val, list):
                return {
                    'rows': rows,
                    'complete': False,
                    'truncated': page_count > 1,
                    'next_cursor': args.get('cursor'),
                    'pages_fetched': page_count,
                    'error': 'Incomplete paginated broker result',
                    'null_payload': False,
                    'source_time': utcnow(),
                }
            rows.extend(val)
            cursor = data.get('next') or data.get('next_cursor')
            if not cursor:
                return {
                    'rows': rows,
                    'complete': True,
                    'truncated': False,
                    'next_cursor': None,
                    'pages_fetched': page_count,
                    'error': None,
                    'null_payload': False,
                    'source_time': utcnow(),
                }
            if cursor in seen or len(seen) >= max(100, limit):
                return {
                    'rows': rows,
                    'complete': False,
                    'truncated': True,
                    'next_cursor': cursor,
                    'pages_fetched': page_count,
                    'error': 'Invalid or excessive broker pagination',
                    'null_payload': False,
                    'source_time': utcnow(),
                }
            if page_count >= limit:
                return {
                    'rows': rows,
                    'complete': False,
                    'truncated': True,
                    'next_cursor': cursor,
                    'pages_fetched': page_count,
                    'error': None,
                    'null_payload': False,
                    'source_time': utcnow(),
                }
            seen.add(cursor)
            args['cursor'] = cursor

    def pages(self, name, arguments, field, max_pages=100, *, allow_truncated=False):
        """Fetch paginated broker rows, failing closed on null payloads, mid-pagination errors, or silent truncation."""
        meta = self.pages_with_meta(name, arguments, field, max_pages=max_pages)
        if meta['null_payload']:
            raise BrokerError('Null paginated broker result')
        if meta['error']:
            raise BrokerError(meta['error'])
        if meta['truncated'] and not allow_truncated:
            raise BrokerError(
                f"Truncated paginated broker result for {name} after {meta['pages_fetched']} page(s); "
                f"continuation cursor remaining"
            )
        return meta['rows']

    @staticmethod
    def _extract_order_account(obj):
        if not isinstance(obj, dict):
            return None
        for key in ('account_number', 'account'):
            val = obj.get(key)
            if val is None:
                continue
            s = str(val).strip()
            if not s:
                continue
            if '/' in s:
                parts = [p for p in s.split('/') if p]
                if parts:
                    return parts[-1]
            return s
        return None

    def lookup_order_by_id(self, asset, order_id, account_number=None) -> dict:
        """Authoritative tri-state single-order lookup (C03).

        Returns:
            {'status': 'found' | 'absent' | 'unavailable',
             'order': dict | None,
             'reason': str,
             'raw_present': bool}

        Strict invariants:
        - Null payloads (`{"order": None}`, `{"orders": None}`, `{"results": None}`), empty dicts `{}`,
          non-dicts, missing expected container keys, transport/BrokerErrors, and mismatched order IDs or
          account numbers ALWAYS resolve as `status='unavailable'` (NEVER `'absent'`).
        - `status='absent'` is returned ONLY when the broker returns a valid, non-null, non-truncated list
          (`orders: []` or `results: []`, or valid list belonging to `account_number` without `order_id`).
        """
        oid_s = str(order_id).strip() if order_id is not None else ''
        if not oid_s:
            return {'status': 'unavailable', 'order': None, 'reason': 'missing_order_id', 'raw_present': False}

        asset_l = str(asset or '').strip().lower()
        candidates = (
            ('get_option_order', 'get_order')
            if asset_l == 'option'
            else ('get_equity_order', 'get_order')
        )
        tool_name = next((t for t in candidates if t in self.schemas), None)
        if not tool_name:
            return {'status': 'unavailable', 'order': None, 'reason': 'lookup_tool_unavailable', 'raw_present': False}

        spec = (self.schemas[tool_name] or {}).get('inputSchema') or {}
        props = spec.get('properties') or {}
        req = set(spec.get('required') or [])
        args = {}
        if 'order_id' in props or 'order_id' in req:
            args['order_id'] = oid_s
        elif 'id' in props or 'id' in req:
            args['id'] = oid_s
        else:
            args['order_id'] = oid_s
        acct_s = str(account_number).strip() if (account_number is not None and str(account_number).strip()) else None
        if acct_s is not None and ('account_number' in props or 'account_number' in req or not props):
            args['account_number'] = acct_s

        try:
            res = self.call(tool_name, args)
        except Exception as exc:
            return {
                'status': 'unavailable',
                'order': None,
                'reason': f'broker_error:{type(exc).__name__}:{exc}',
                'raw_present': False,
            }

        raw_present = res is not None
        if not isinstance(res, dict) or len(res) == 0:
            return {
                'status': 'unavailable',
                'order': None,
                'reason': 'empty_or_non_dict_response',
                'raw_present': raw_present,
            }

        if acct_s is not None:
            top_acct = self._extract_order_account(res)
            if top_acct is not None and top_acct != acct_s:
                return {
                    'status': 'unavailable',
                    'order': None,
                    'reason': 'mismatched_account_number',
                    'raw_present': True,
                }

        def _validate_order_match(order_d):
            if not isinstance(order_d, dict):
                return {
                    'status': 'unavailable',
                    'order': None,
                    'reason': 'malformed_order_payload',
                    'raw_present': True,
                }
            ret_oid = order_d.get('id')
            ret_oid_s = str(ret_oid).strip() if ret_oid is not None else ''
            if not ret_oid_s:
                return {
                    'status': 'unavailable',
                    'order': None,
                    'reason': 'missing_returned_order_id',
                    'raw_present': True,
                }
            if ret_oid_s != oid_s:
                return {
                    'status': 'unavailable',
                    'order': None,
                    'reason': 'mismatched_order_id',
                    'raw_present': True,
                }
            if acct_s is not None:
                ord_acct = self._extract_order_account(order_d)
                if ord_acct is not None and ord_acct != acct_s:
                    return {
                        'status': 'unavailable',
                        'order': None,
                        'reason': 'mismatched_account_number',
                        'raw_present': True,
                    }
            return {'status': 'found', 'order': order_d, 'reason': 'matched', 'raw_present': True}

        if 'order' in res:
            if res['order'] is None:
                return {
                    'status': 'unavailable',
                    'order': None,
                    'reason': 'null_order_payload',
                    'raw_present': True,
                }
            return _validate_order_match(res['order'])

        if 'orders' in res or 'results' in res:
            lst = res['orders'] if 'orders' in res else res['results']
            if lst is None:
                return {
                    'status': 'unavailable',
                    'order': None,
                    'reason': 'null_orders_list',
                    'raw_present': True,
                }
            if not isinstance(lst, list):
                return {
                    'status': 'unavailable',
                    'order': None,
                    'reason': 'malformed_orders_list',
                    'raw_present': True,
                }
            matched_order = None
            for elem in lst:
                if not isinstance(elem, dict):
                    return {
                        'status': 'unavailable',
                        'order': None,
                        'reason': 'malformed_order_element',
                        'raw_present': True,
                    }
                if acct_s is not None:
                    el_acct = self._extract_order_account(elem)
                    if el_acct is not None and el_acct != acct_s:
                        return {
                            'status': 'unavailable',
                            'order': None,
                            'reason': 'mismatched_account_number',
                            'raw_present': True,
                        }
                el_oid = elem.get('id')
                if el_oid is not None and str(el_oid).strip() == oid_s:
                    matched_order = elem
            if matched_order is not None:
                return _validate_order_match(matched_order)
            if res.get('next') or res.get('next_cursor'):
                return {
                    'status': 'unavailable',
                    'order': None,
                    'reason': 'truncated_lookup_list',
                    'raw_present': True,
                }
            if len(lst) > 0:
                return {
                    'status': 'unavailable',
                    'order': None,
                    'reason': 'mismatched_order_id',
                    'raw_present': True,
                }
            return {
                'status': 'absent',
                'order': None,
                'reason': 'explicitly_absent_in_list',
                'raw_present': True,
            }

        if 'id' in res:
            return _validate_order_match(res)

        return {
            'status': 'unavailable',
            'order': None,
            'reason': 'missing_expected_container_key',
            'raw_present': True,
        }

    def get_order_by_id(self, asset, order_id, account_number=None, *, strict=False, return_status=False):
        """Fetch a single order by authoritative broker order ID when supported by the discovered MCP schema.

        When `return_status=True`, returns the full tri-state dict from `lookup_order_by_id`.
        Otherwise returns the validated order dict when `'found'`, `None` when explicitly `'absent'`
        (or when `strict=False` and the lookup tool/order_id is unavailable), and raises `BrokerError`
        when `'unavailable'` due to null/malformed/mismatched/error broker replies (or always if `strict=True`).
        """
        info = self.lookup_order_by_id(asset, order_id, account_number=account_number)
        if return_status:
            return info
        if info['status'] == 'found':
            return info['order']
        if info['status'] == 'absent':
            return None
        if strict or info['reason'] not in ('missing_order_id', 'lookup_tool_unavailable'):
            raise BrokerError(f"Single-order lookup unavailable ({info['reason']})")
        return None

    fetch_order = get_order_by_id


BrokerClient = Broker
