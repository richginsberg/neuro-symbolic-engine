"""Settings for model servers, without any server but a local stub."""
import json
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from hpu.decision import DecisionClient
from hpu.heuristics import LLMClient, LLMError

ROOT = Path(__file__).parents[1]


@pytest.fixture
def server():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        reply = {}

        def do_POST(self):
            seen.append((self.path, dict(self.headers), json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(self.reply).encode())

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield Handler, f"http://127.0.0.1:{httpd.server_port}", seen
    httpd.shutdown()


def test_llm_settings_reach_the_server(server, monkeypatch):
    handler, url, seen = server
    for name, value in (("MODEL", "m"), ("BASE_URL", url + "/v1"), ("API_KEY", "k"), ("EXTRA", '{"max_tokens": 9, "temperature": 0.7}')):
        monkeypatch.setenv(f"HPU_LLM_{name}", value)
    handler.reply = {"choices": [{"finish_reason": "stop", "message": {"content": "hi"}}]}
    assert LLMClient.from_env().complete("s", "u") == "hi"
    path, headers, body = seen[0]
    assert path == "/v1/chat/completions" and (body["max_tokens"], body["temperature"]) == (9, 0.7)
    assert headers["Authorization"] == "Bearer k" and "urllib" not in headers["User-Agent"]
    handler.reply = {"choices": [{"finish_reason": "length", "message": {"content": "{"}}]}
    with pytest.raises(LLMError, match="ran out of tokens"):
        LLMClient.from_env().complete("s", "u")


@pytest.mark.parametrize("name,value", [("EXTRA", "{nope"), ("EXTRA", "[1]"), ("TIMEOUT", "soon")])
def test_bad_llm_settings(monkeypatch, name, value):
    monkeypatch.setenv("HPU_LLM_MODEL", "m")
    monkeypatch.setenv(f"HPU_LLM_{name}", value)
    with pytest.raises(LLMError, match="bad HPU_LLM settings"):
        LLMClient.from_env()


def test_decision_client(server):
    handler, url, seen = server
    handler.reply = {"answers": {"q": {"type": "noul", "noul": 0.9}}}
    client = DecisionClient(url, "k")
    assert client.probability("state", {"type": "noul", "instructions": "?"}) == 0.9
    assert seen[0][0] == "/v1/decisions" and seen[0][1]["Authorization"] == "Bearer k"
    with pytest.raises(LLMError, match="answered"):
        client.decide("state", {"other": {"type": "noul", "instructions": "?"}})


@pytest.mark.parametrize("tail", ["", "/", "/v1", "/v1/", "/v1/decisions", "/v1/systemone"])
def test_decision_url_may_include_the_route(tail):
    assert DecisionClient("https://x.example" + tail).base_url == "https://x.example"


def test_filled_in_configs_cannot_be_committed():
    if not (ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    ignored = lambda p: subprocess.run(["git", "check-ignore", "-q", p], cwd=ROOT).returncode == 0
    assert ignored("config/llm.env") and ignored("config/decision.env") and not ignored("config/llm.env.example")
