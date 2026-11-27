#!/usr/bin/env python3
"""Prepare and verify the pinned M7 D1 single-NPU Renode platform."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import xml.etree.ElementTree as ET
import zlib

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
CORAL_SCRIPT = "scripts/complex/coral_npu/imx8mplus_linux_coral.resc"
BASE_SCRIPT = "scripts/single-node/nxp-imx8mplus_linux.resc"
UPSTREAM_TEST = "tests/peripherals/imx8mplus_linux_coral_demo.robot"


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            value.update(chunk)
    return value.hexdigest()


def capture(command):
    result = subprocess.run(command, text=True, capture_output=True, check=False)
    return {"returncode": result.returncode, "stdout": result.stdout.strip(),
            "stderr": result.stderr.strip()}


def monitor_path(path):
    # Path tokens go into generated files, never into a shell.
    value = str(path.resolve())
    if any(c in value for c in ('"', "\n", "\r")):
        raise ValueError("Renode paths must not contain quotes or newlines")
    return '"' + value + '"'


def prepare(args, output):
    lock = json.loads((HERE / "platform.lock.json").read_text())
    for relative, expected in lock["runtime_files"].items():
        path = args.renode_root / relative
        if not path.is_file() or digest(path) != expected:
            raise RuntimeError(f"Locked Renode file mismatch: {relative}")
    args.assets.mkdir(parents=True, exist_ok=True)
    cache = Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config")))
    cache = cache / "renode/cached_binaries"
    cached = {}
    if cache.is_dir():
        for path in cache.iterdir():
            if path.is_file():
                cached[(path.stat().st_size, digest(path))] = path
    substitutions = {}
    for asset in lock["assets"]:
        path = args.assets / asset["name"]
        if path.exists():
            if path.stat().st_size != asset["bytes"] or digest(path) != asset["sha256"]:
                raise RuntimeError(f"Asset mismatch; retained for inspection: {path}")
        else:
            cached_path = cached.get((asset["bytes"], asset["sha256"]))
            with tempfile.NamedTemporaryFile(dir=args.assets, suffix=".partial",
                                             delete=False) as temporary:
                partial = Path(temporary.name)
                if cached_path:
                    with cached_path.open("rb") as stream:
                        shutil.copyfileobj(stream, temporary)
                else:
                    with urllib.request.urlopen(asset["url"], timeout=60) as stream:
                        shutil.copyfileobj(stream, temporary)
            if partial.stat().st_size != asset["bytes"] or digest(partial) != asset["sha256"]:
                raise RuntimeError(f"Downloaded asset mismatch: {partial}")
            partial.replace(path)
        substitutions[asset["url"]] = path

    def localize(text):
        for url, path in substitutions.items():
            text = text.replace("@" + url, monitor_path(path))
        return text

    # Extract only known members from the verified FAT image, without root/mount.
    guest = output / "guest-assets"
    guest.mkdir()
    sd = next(path for url, path in substitutions.items()
              if "frdm_imx8mplus_linux_bootsd_coralnpu" in url)
    command = ["7z", "x", "-y", "-o" + str(guest), str(sd), *lock["guest_members"]]
    with (output / "guest-extract.log").open("w") as stream:
        subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
    for name, expected in lock["guest_members"].items():
        path = guest / name
        if path.stat().st_size != expected["bytes"] or digest(path) != expected["sha256"]:
            raise RuntimeError(f"Guest member mismatch: {name}")
    kernel = (guest / "Image").read_bytes()
    config_start = kernel.index(b"IKCFG_ST") + 8
    config = zlib.decompress(kernel[config_start:], 16 + zlib.MAX_WBITS)
    (guest / "kernel.config").write_bytes(config)
    with (guest / "dtc.log").open("w") as stream:
        subprocess.run(["dtc", "-I", "dtb", "-O", "dts", "-o",
                        str(guest / "linux.dts"), str(guest / "imx8mp-frdm.dtb")],
                       stdout=stream, stderr=subprocess.STDOUT, check=True)

    base = output / "base.resc"
    base.write_text(localize((args.renode_root / BASE_SCRIPT).read_text()))
    coral = localize((args.renode_root / CORAL_SCRIPT).read_text())
    coral = coral.replace("i @" + BASE_SCRIPT, "include " + monitor_path(base))
    (output / "soc.resc").write_text(coral + "\n")
    upstream = localize((args.renode_root / UPSTREAM_TEST).read_text())
    upstream = upstream.replace("@" + CORAL_SCRIPT, monitor_path(output / "soc.resc"))
    (output / "upstream.robot").write_text(upstream)
    versions = {"renode": capture([str(args.renode_root / "renode"), "--version"]),
                "test_python": capture([str(args.python), "--version"])}
    for name in ["aarch64-linux-gnu-gcc", "aarch64-linux-gnu-g++", "clang-19", "dtc", "cmake"]:
        executable = shutil.which(name)
        versions[name] = capture([executable, "--version"]) if executable else {"missing": True}
    inventory = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "project_commit": capture(["git", "-C", str(ROOT), "rev-parse", "HEAD"])["stdout"],
        "versions": versions, "platform_lock_sha256": digest(HERE / "platform.lock.json"),
        "runtime_files_verified": len(lock["runtime_files"]),
        "assets_verified": len(lock["assets"]),
        "guest_members_verified": len(lock["guest_members"]),
        "local_paths": {"renode": str(args.renode_root), "assets": str(args.assets)},
        "note": "Local inventory contains machine paths; keep under ignored build/."
    }
    (output / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    return substitutions


def run_suite(args, output, name, suite, variables=()):
    results = output / name
    results.mkdir()
    command = [
        str(args.python), "-u", str(args.renode_root / "tests/run_tests.py"),
        "--robot-framework-remote-server-full-directory", str(args.renode_root),
        "--robot-framework-remote-server-name", "renode",
        "--css-file", str(args.renode_root / "tests/robot.css"),
        "--robot-framework-remote-server-port", "0",
        "--results-dir", str(results), "--save-logs", "always",
        "--keep-renode-output", "--test-timeout", "10 minutes",
    ]
    for variable in variables:
        command.extend(["--variable", variable])
    command.append(str(suite))
    started = time.monotonic()
    print(f"Running {name}; log: {results / 'console.log'}", flush=True)
    with (results / "console.log").open("w") as stream:
        result = subprocess.run(command, cwd=ROOT, stdout=stream,
                                stderr=subprocess.STDOUT, check=False)
    tests = []
    report = results / "robot_output.xml"
    if report.is_file():
        for test in ET.parse(report).getroot().iter("test"):
            status = test.find("status")
            tests.append({"name": test.attrib["name"], "status": status.attrib["status"],
                          "start": status.get("starttime"), "end": status.get("endtime")})
    summary = {"suite": name, "returncode": result.returncode,
               "host_wall_seconds": round(time.monotonic() - started, 3), "tests": tests}
    (results / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    if result.returncode != 0 or not tests or any(t["status"] != "PASS" for t in tests):
        raise RuntimeError(f"{name} failed; inspect {results}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["prepare", "verify", "console"])
    parser.add_argument("--renode-root", type=Path, default=ROOT / "tools/renode-1.17.0")
    parser.add_argument("--python", type=Path, default=ROOT / "tools/renode-venv/bin/python")
    parser.add_argument("--assets", type=Path, default=ROOT / "downloads/m7-d1")
    parser.add_argument("--output", type=Path, help="New directory; never overwrite results.")
    parser.add_argument("--suite", choices=["all", "upstream", "project"], default="all")
    args = parser.parse_args()
    args.renode_root = args.renode_root.resolve()
    # Preserve the venv launcher; resolving its symlink loses site-packages.
    args.python = args.python.absolute()
    args.assets = args.assets.resolve()
    output = args.output.resolve() if args.output else ROOT / "build" / (
        "m7-d1-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    output.mkdir(parents=True, exist_ok=False)
    assets = prepare(args, output)
    print(f"Prepared platform and verified assets: {output}", flush=True)
    if args.action == "console":
        return subprocess.call([str(args.renode_root / "renode"), "--console",
                                str(output / "soc.resc")])
    if args.action == "verify":
        summaries = []
        if args.suite in ("all", "upstream"):
            summaries.append(run_suite(args, output, "upstream", output / "upstream.robot"))
        if args.suite in ("all", "project"):
            add = next(path for url, path in assets.items() if "hello_world_add_floats" in url)
            rvv = next(path for url, path in assets.items() if "rvv_add_intrinsic" in url)
            variables = ["SOC_SCRIPT:" + str(output / "soc.resc"),
                         "ADD_BINARY:" + str(add), "RVV_BINARY:" + str(rvv),
                         "EVIDENCE:" + str(output)]
            summaries.append(run_suite(args, output, "project", HERE / "d1.robot", variables))
        (output / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
