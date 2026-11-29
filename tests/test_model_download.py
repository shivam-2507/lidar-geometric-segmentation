"""C16-100 downloads must verify a trusted manifest before publishing files."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(sys.platform != "linux", reason="the downloader uses GNU coreutils")
def test_self_consistent_replacement_bundle_is_rejected(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts/download_c16_100.sh"
    source = tmp_path / "replacement"
    source.mkdir()
    members = ("best.pt", "road-c16.onnx", "road-c16.onnx.json", "config.json",
               "preprocessing.json", "evaluation.json", "README.md", "LICENSE.txt")
    manifest = []
    for name in members:
        payload = name.encode()
        (source / name).write_bytes(payload)
        manifest.append(f"{hashlib.sha256(payload).hexdigest()}  {name}\n")
    (source / "SHA256SUMS").write_text("".join(manifest))

    # Stand in for the network client while exercising the real verification path.
    hf = tmp_path / "hf"
    hf.write_text(
        "#!/bin/sh\n"
        "set -eu\n"
        "while [ \"$1\" != --local-dir ]; do shift; done\n"
        "mkdir -p -- \"$2\"\n"
        "cp -- \"$BUNDLE\"/* \"$2/\"\n"
    )
    hf.chmod(0o755)
    destination = tmp_path / "installed"
    result = subprocess.run(
        ["bash", str(script), "example/model", str(destination), "test-revision"],
        env={**os.environ, "BUNDLE": str(source), "PATH": f"{tmp_path}:{os.environ['PATH']}"},
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "SHA256SUMS: FAILED" in result.stdout
    assert not destination.exists()
    assert not list(tmp_path.glob(".c16-100.*"))
