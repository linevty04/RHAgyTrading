import os
import sys
import json
import base64
import hashlib
import secrets
import urllib.request
import urllib.parse
from http.server import HTTPServer, BaseHTTPRequestHandler
import webbrowser

PORT = 42466
REDIRECT_URI = f"http://localhost:{PORT}/callback"
CLIENT_ID = "LtLiNmbs9owbYfWgBlC68Z2V-claude"
TOKEN_ENDPOINT = "https://api.robinhood.com/oauth2/token/"
AUTH_ENDPOINT = "https://robinhood.com/oauth"
RESOURCE = "https://agent.robinhood.com/mcp/trading"
SCOPE = "internal"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CREDS_PATH = os.path.join(BASE_DIR, "rh_credentials.json")
URL_FILE_PATH = os.path.join(BASE_DIR, "logs", "oauth_url.txt")
CLAUDE_CREDS_PATH = r"C:\Users\<YOUR_USER>\.claude\.credentials.json"

def generate_pkce():
    code_verifier = secrets.token_urlsafe(64)
    digest = hashlib.sha256(code_verifier.encode("ascii")).digest()
    code_challenge = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")
    return code_verifier, code_challenge

auth_code = None
received_state = None

class OAuthCallbackHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        global auth_code, received_state
        parsed_url = urllib.parse.urlparse(self.path)
        if parsed_url.path == "/callback":
            params = urllib.parse.parse_qs(parsed_url.query)
            if "code" in params:
                auth_code = params["code"][0]
                received_state = params.get("state", [None])[0]
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                html = """
                <html>
                <head><title>Authorization Successful</title></head>
                <body style="font-family: sans-serif; text-align: center; padding-top: 50px; background-color: #0b0e14; color: #00c805;">
                    <h1>&#10004; Robinhood Authentication Successful!</h1>
                    <p style="color: #e0e0e0; font-size: 18px;">Antigravity trading agent credentials have been updated.</p>
                    <p style="color: #888;">You may safely close this browser tab.</p>
                </body>
                </html>
                """
                self.wfile.write(html.encode("utf-8"))
            else:
                error = params.get("error", ["Unknown error"])[0]
                self.send_response(400)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(f"Authentication failed: {error}".encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass

def main():
    global auth_code, received_state
    code_verifier, code_challenge = generate_pkce()
    state = secrets.token_urlsafe(32)

    query_params = {
        "response_type": "code",
        "client_id": CLIENT_ID,
        "code_challenge": code_challenge,
        "code_challenge_method": "S256",
        "redirect_uri": REDIRECT_URI,
        "state": state,
        "scope": SCOPE,
        "resource": RESOURCE
    }
    auth_url = f"{AUTH_ENDPOINT}?{urllib.parse.urlencode(query_params)}"

    os.makedirs(os.path.join(BASE_DIR, "logs"), exist_ok=True)
    with open(URL_FILE_PATH, "w", encoding="utf-8") as f:
        f.write(auth_url.strip())

    print(f"[*] Starting local callback server on port {PORT}...", flush=True)
    server = HTTPServer(("127.0.0.1", PORT), OAuthCallbackHandler)
    server.timeout = 600  # 10 minute timeout

    print(f"[*] Authorization URL:\n{auth_url}\n", flush=True)
    print("[*] Launching system browser for Robinhood authorization...", flush=True)
    try:
        webbrowser.open(auth_url)
    except Exception as e:
        print(f"[-] webbrowser.open failed: {e}", flush=True)

    print("[*] Waiting for browser callback...", flush=True)
    while auth_code is None:
        server.handle_request()

    server.server_close()

    if not auth_code:
        print("[!] No authorization code received. Aborting.", flush=True)
        sys.exit(1)

    if received_state != state:
        print("[!] State mismatch! Possible CSRF. Aborting.", flush=True)
        sys.exit(1)

    print(f"[*] Authorization code received! Exchanging for tokens...", flush=True)
    token_payload = urllib.parse.urlencode({
        "grant_type": "authorization_code",
        "code": auth_code,
        "client_id": CLIENT_ID,
        "redirect_uri": REDIRECT_URI,
        "code_verifier": code_verifier
    }).encode("utf-8")

    req = urllib.request.Request(
        TOKEN_ENDPOINT,
        data=token_payload,
        headers={
            "Content-Type": "application/x-www-form-urlencoded",
            "Accept": "application/json",
            "User-Agent": "Mozilla/5.0"
        }
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            access_token = data.get("access_token")
            refresh_token = data.get("refresh_token")
            expires_in = data.get("expires_in")

            if not access_token:
                print(f"[!] Token exchange response missing access_token: {data}", flush=True)
                sys.exit(1)

            print(f"[+] Token exchange SUCCESSFUL! Expires in: {expires_in}s", flush=True)

            # Update rh_credentials.json
            with open(CREDS_PATH, "r", encoding="utf-8") as f:
                creds = json.load(f)
            creds["accessToken"] = access_token
            if refresh_token:
                creds["refreshToken"] = refresh_token
            with open(CREDS_PATH, "w", encoding="utf-8") as f:
                json.dump(creds, f, indent=2)
            print(f"[+] Updated {CREDS_PATH}", flush=True)

            # Also update .claude/.credentials.json if exists
            if os.path.exists(CLAUDE_CREDS_PATH):
                try:
                    with open(CLAUDE_CREDS_PATH, "r", encoding="utf-8") as f:
                        claude_data = json.load(f)
                    for k in ["robinhood-trading|5cbe81c78ff5ae58", "robinhood|5cbe81c78ff5ae58"]:
                        if k in claude_data.get("mcpOAuth", {}):
                            claude_data["mcpOAuth"][k]["accessToken"] = access_token
                            if refresh_token:
                                claude_data["mcpOAuth"][k]["refreshToken"] = refresh_token
                    with open(CLAUDE_CREDS_PATH, "w", encoding="utf-8") as f:
                        json.dump(claude_data, f, indent=2)
                    print(f"[+] Updated {CLAUDE_CREDS_PATH}", flush=True)
                except Exception as e:
                    print(f"[-] Warning: Failed to update Claude credentials: {e}", flush=True)

            print("[+] All credentials successfully synchronized!", flush=True)
            return True
    except urllib.error.HTTPError as e:
        print(f"[!] Token exchange HTTP error {e.code}: {e.read().decode('utf-8')}", flush=True)
        sys.exit(1)
    except Exception as e:
        print(f"[!] Token exchange error: {e}", flush=True)
        sys.exit(1)

if __name__ == "__main__":
    main()
