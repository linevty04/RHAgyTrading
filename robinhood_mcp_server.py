#!/usr/bin/env python3
"""
Robinhood MCP Server for Google Antigravity.
Implements the Model Context Protocol (JSON-RPC 2.0 over stdio) and proxies
requests to Robinhood's Agentic Trading MCP endpoint at https://agent.robinhood.com/mcp/trading.
"""

import sys
import os
import json
import logging
import urllib.request
import urllib.parse
import urllib.error

# Setup logging to stderr only so stdout is reserved for JSON-RPC (deferred to main())
logger = logging.getLogger("robinhood-mcp")


def configure_logging() -> None:
    logging.basicConfig(
        stream=sys.stderr,
        level=logging.INFO,
        format="[RH-MCP] %(asctime)s [%(levelname)s] %(message)s"
    )

CREDENTIALS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rh_credentials.json")

class RobinhoodClient:
    def __init__(self, creds_path=CREDENTIALS_PATH):
        self.creds_path = creds_path
        self.load_creds()
        self.session_id = None

    def load_creds(self):
        with open(self.creds_path, "r", encoding="utf-8") as f:
            self.creds = json.load(f)
        self.server_url = self.creds.get("serverUrl", "https://agent.robinhood.com/mcp/trading")
        self.access_token = self.creds.get("accessToken", "")
        self.refresh_token = self.creds.get("refreshToken", "")
        self.client_id = self.creds.get("clientId", "")
        self.token_endpoint = self.creds.get("tokenEndpoint", "https://api.robinhood.com/oauth2/token/")

    def save_creds(self):
        try:
            tmp_path = f"{self.creds_path}.{os.getpid()}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self.creds, f, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.creds_path)
            logger.info("Credentials updated and saved atomically.")
        except Exception as e:
            logger.error("Failed to save updated credentials: %s", e)

    def refresh_access_token(self):
        from pathlib import Path
        from trading_control.locking import exclusive
        lock_path = Path(self.creds_path).with_suffix(".refresh.lock")
        old_access = self.access_token
        try:
            with exclusive(lock_path, timeout=15.0):
                self.load_creds()
                if self.access_token and self.access_token != old_access:
                    logger.info("Adopted refreshed token from peer process.")
                    return True
                if not self.refresh_token or not self.token_endpoint:
                    logger.error("Cannot refresh token: missing refresh token or token endpoint.")
                    return False

                logger.info("Attempting to refresh Robinhood OAuth access token...")
                payload = urllib.parse.urlencode({
                    "grant_type": "refresh_token",
                    "refresh_token": self.refresh_token,
                    "client_id": self.client_id
                }).encode("utf-8")

                req = urllib.request.Request(
                    self.token_endpoint,
                    data=payload,
                    headers={
                        "Content-Type": "application/x-www-form-urlencoded",
                        "Accept": "application/json"
                    }
                )

                with urllib.request.urlopen(req, timeout=15) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    new_access_token = data.get("access_token")
                    new_refresh_token = data.get("refresh_token")
                    if new_access_token:
                        self.access_token = new_access_token
                        self.creds["accessToken"] = new_access_token
                        if new_refresh_token:
                            self.refresh_token = new_refresh_token
                            self.creds["refreshToken"] = new_refresh_token
                        self.save_creds()
                        logger.info("Token refresh succeeded.")
                        return True
        except Exception as e:
            logger.error("Error refreshing token: %s", e)
        return False

    def send_mcp_request(self, payload, retry_on_auth_fail=True):
        self.load_creds()
        body = json.dumps(payload).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Authorization": f"Bearer {self.access_token}"
        }
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id

        req = urllib.request.Request(self.server_url, data=body, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                sess_id = resp.headers.get("Mcp-Session-Id")
                if sess_id:
                    self.session_id = sess_id

                raw_bytes = resp.read()
                raw_text = raw_bytes.decode("utf-8", errors="replace")

                # Each SSE event is separated by a blank line and contains its own JSON document.
                norm_text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
                req_id = payload.get("id") if isinstance(payload, dict) else None
                stripped = norm_text.lstrip()
                if stripped.startswith("{") or stripped.startswith("["):
                    try:
                        return json.loads(norm_text)
                    except ValueError:
                        last_ndjson = None
                        for raw_line in norm_text.splitlines():
                            s_line = raw_line.strip()
                            if not s_line:
                                continue
                            try:
                                obj = json.loads(s_line)
                            except ValueError:
                                continue
                            last_ndjson = obj
                            if req_id is not None and isinstance(obj, dict) and obj.get("id") == req_id:
                                return obj
                        if last_ndjson is not None:
                            return last_ndjson
                        raise
                last_obj = None
                for event in norm_text.split("\n\n"):
                    data_lines = [
                        line[5:].lstrip()
                        for line in event.splitlines()
                        if line.startswith("data:")
                    ]
                    if not data_lines:
                        continue
                    event_text = "\n".join(data_lines).strip()
                    if not event_text:
                        continue
                    try:
                        obj = json.loads(event_text)
                    except ValueError:
                        continue
                    last_obj = obj
                    if req_id is not None and isinstance(obj, dict) and obj.get("id") == req_id:
                        return obj
                if last_obj is not None:
                    return last_obj
                if norm_text.strip():
                    return json.loads(norm_text)
                return None
        except urllib.error.HTTPError as e:
            if e.code == 401 and retry_on_auth_fail:
                logger.warning("Received 401 Unauthorized from Robinhood. Resetting session and refreshing token...")
                self.session_id = None
                if self.refresh_access_token():
                    return self.send_mcp_request(payload, retry_on_auth_fail=False)
            error_body = e.read().decode("utf-8", errors="replace")
            logger.error("HTTP error %d: %s", e.code, error_body)
            raise


def main():
    logger.info("Starting Robinhood MCP Server bridge...")
    client = RobinhoodClient()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue

        try:
            req = json.loads(line)
        except Exception as e:
            logger.error("Failed to parse incoming JSON-RPC: %s (line: %s)", e, line[:100])
            continue

        req_id = req.get("id")
        method = req.get("method")
        params = req.get("params", {})

        logger.info("Received method: %s (id: %s)", method, req_id)

        # Handle local pings or notifications if needed
        if method == "ping":
            resp = {"jsonrpc": "2.0", "id": req_id, "result": {}}
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
            continue

        # Forward request to Robinhood MCP
        try:
            rh_response = client.send_mcp_request(req)
            if req_id is not None:
                # Ensure the id matches what was requested
                if rh_response is None:
                    rh_response = {"jsonrpc": "2.0", "id": req_id, "result": {}}
                elif isinstance(rh_response, dict):
                    rh_response["id"] = req_id
                sys.stdout.write(json.dumps(rh_response) + "\n")
                sys.stdout.flush()
        except Exception as e:
            logger.error("Error processing request %s: %s", method, e)
            if req_id is not None:
                err_resp = {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {
                        "code": -32603,
                        "message": f"Internal proxy error: {str(e)}"
                    }
                }
                sys.stdout.write(json.dumps(err_resp) + "\n")
                sys.stdout.flush()


if __name__ == "__main__":
    configure_logging()
    main()
