#!/usr/bin/env python3
"""Probe a bounded download or run a command with scoped package routing."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import json
import math
import os
import re
import subprocess
import tempfile
from urllib.parse import urlsplit

DIRECT_HOSTS = ("pypi.org", "files.pythonhosted.org", "download.pytorch.org", "download-r2.pytorch.org")
METRICS = re.compile(r"^download_metrics (\d{3}) ([\d.]+) ([\d.]+)$", re.M)


def download_env(base: Mapping[str, str]) -> dict[str, str]:
    env = dict(base)
    entries = [
        host.strip()
        for key in ("no_proxy", "NO_PROXY")
        for host in env.get(key, "").split(",")
        if host.strip()
    ]
    bypass = ",".join(dict.fromkeys((*entries, *DIRECT_HOSTS)))
    env.update(no_proxy=bypass, NO_PROXY=bypass)
    # Optional explicit proxy for this operation. Credentials, if provided, remain in env.
    if proxy := env.get("SQL_AGENT_DOWNLOAD_PROXY"):
        env.update(http_proxy=proxy, https_proxy=proxy, HTTP_PROXY=proxy, HTTPS_PROXY=proxy)
    elif "http_proxy" not in env and "HTTP_PROXY" in env:
        env["http_proxy"] = env["HTTP_PROXY"]  # curl only accepts the lower-case HTTP variable.
    return env


def probe(url: str, route: str, size: int, seconds: float, env: dict[str, str]) -> dict:
    selected = urlsplit(url).scheme
    use_proxy = any(env.get(key) for key in (
        f"{selected}_proxy", f"{selected.upper()}_PROXY", "all_proxy", "ALL_PROXY"
    ))
    if route == "proxy" and not use_proxy:
        return {"route": route, "status": "proxy_not_configured"}
    cmd = [
        "curl", "-q", "--silent", "--show-error", "--fail", "--location",
        "--proto", "=http,https", "--proto-redir", "=http,https",
        "--connect-timeout", str(min(5, seconds)), "--max-time", str(seconds),
        "--noproxy", "*" if route == "direct" else "",
        "--range", f"0-{size - 1}", "--max-filesize", str(size),
        "--write-out", "%{stderr}\ndownload_metrics %{http_code} %{speed_download} %{time_total}\n",
        "--output", "-", "--url", url,
    ]
    with tempfile.TemporaryFile() as metadata:
        with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=metadata) as process:
            assert process.stdout is not None
            received = 0
            while received <= size:
                chunk = process.stdout.read(min(65536, size + 1 - received))
                if not chunk:
                    break
                received += len(chunk)
            process.stdout.close()
            code = process.wait()
        metadata.seek(0)
        match = METRICS.findall(metadata.read().decode(errors="replace"))
    http, speed, elapsed = match[-1] if match else ("000", "0", "0")
    # Cap is enforced even if a server ignores Range and omits Content-Length.
    valid = code == 0 and 0 < received <= size and http in ("200", "206")
    status = "ok" if valid else "size_limit" if received > size or code == 63 else "failed"
    return {
        "route": route,
        "status": status,
        "http_status": int(http),
        "curl_exit": code,
        "bytes": min(received, size),
        "seconds": float(elapsed),
        "mib_per_second": round(float(speed) / 1048576, 3) if valid else None,
    }


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sample = sub.add_parser("probe", help="sample the same file directly, via proxy, or both")
    sample.add_argument("url")
    sample.add_argument("--route", choices=("direct", "proxy", "both"), default="both")
    sample.add_argument("--bytes", type=int, default=1048576)
    sample.add_argument("--seconds", type=float, default=12)
    run = sub.add_parser("run", help="run an installer without changing the parent shell")
    run.add_argument("command", nargs=argparse.REMAINDER)
    args = cli.parse_args()
    env = download_env(os.environ)
    if args.action == "run":
        command = args.command[1:] if args.command and args.command[0] == "--" else args.command
        if not command:
            cli.error("run requires a command after --")
        os.execvpe(command[0], command, env)
    url = urlsplit(args.url)
    if url.scheme not in {"http", "https"} or not url.hostname or url.username is not None:
        cli.error("use a valid HTTP(S) file URL without embedded credentials")
    if not 1 <= args.bytes <= 16 * 1048576 or not math.isfinite(args.seconds) or not 0 < args.seconds <= 60:
        cli.error("use 1–16777216 bytes and a positive timeout of at most 60 seconds")
    routes = ("direct", "proxy") if args.route == "both" else (args.route,)
    try:
        results = [probe(args.url, route, args.bytes, args.seconds, env) for route in routes]
    except FileNotFoundError:
        cli.error("curl is required for download probes")
    for result in results:
        print(json.dumps(result, ensure_ascii=False))
    return 0 if any(result["status"] == "ok" for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
