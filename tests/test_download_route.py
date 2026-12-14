from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from threading import Thread

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "00_env" / "download_route.py"
MODULE = runpy.run_path(str(SCRIPT))


def test_run_keeps_existing_proxy_bypasses_and_uv_cache():
    env = {
        "HTTP_PROXY": "http://proxy.example:3128",
        "HTTPS_PROXY": "http://proxy.example:3128",
        "NO_PROXY": "localhost,.internal.example",
        "no_proxy": "127.0.0.1,localhost",
        "UV_CACHE_DIR": "/existing/cache",
    }
    cmd = [sys.executable, str(SCRIPT), "run", "--", sys.executable, "-c",
           "import json, os; print(json.dumps(dict(os.environ)))"]
    actual = json.loads(subprocess.check_output(cmd, env=env, text=True))
    assert actual["HTTPS_PROXY"] == env["HTTPS_PROXY"]
    assert actual["UV_CACHE_DIR"] == env["UV_CACHE_DIR"]
    assert actual["NO_PROXY"] == actual["no_proxy"]
    assert actual["NO_PROXY"].split(",") == [
        "127.0.0.1", "localhost", ".internal.example", *MODULE["DIRECT_HOSTS"]
    ]
    assert "github.com" not in actual["NO_PROXY"]
    assert "chatgpt.com" not in actual["NO_PROXY"]


def test_explicit_proxy_promotes_only_child_env():
    original = {"SQL_AGENT_DOWNLOAD_PROXY": "http://proxy.example:3128"}
    env = MODULE["download_env"](original)
    assert env["https_proxy"] == "http://proxy.example:3128"
    assert env["http_proxy"] == env["HTTP_PROXY"]
    assert "https_proxy" not in original


def test_missing_proxy_does_not_mislabel_direct_as_proxy():
    assert MODULE["probe"]("https://example.com/file", "proxy", 1024, 1, {}) == {
        "route": "proxy", "status": "proxy_not_configured"
    }


@pytest.mark.skipif(not shutil.which("curl"), reason="curl is required for probe")
def test_probe_is_bounded_for_range_unbounded_and_http_error():
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path == "/error":
                self.send_response(403)
                self.end_headers()
                return
            if self.path == "/range":
                assert self.headers["Range"] == "bytes=0-1023"
                self.send_response(206)
                self.send_header("Content-Range", "bytes 0-1023/4096")
                self.send_header("Content-Length", "1024")
                body = b"x" * 1024
            else:
                self.send_response(200)
                body = b"x" * 65536
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        try:
            get = lambda path: MODULE["probe"](url + path, "direct", 1024, 2, {})
            good, large, failed = get("/range"), get("/oversized"), get("/error")
            assert good["status"] == "ok" and good["http_status"] == 206 and good["bytes"] == 1024
            assert good["mib_per_second"] is not None
            assert large["status"] == "size_limit" and large["bytes"] <= 1024
            assert large["mib_per_second"] is None
            assert failed["status"] == "failed" and failed["http_status"] == 403
        finally:
            server.shutdown()
            thread.join()
