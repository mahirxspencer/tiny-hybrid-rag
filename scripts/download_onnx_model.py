#!/usr/bin/env python3
"""Download pinned INT8 ONNX weights and tokenizer.json. Run only after approval.

This script is intentionally separate from tiny-rag: ONNXEmbedder never
downloads anything. It fetches two files from a pinned Hugging Face revision,
verifies size plus SHA-256 (weights) or git blob SHA-1 (tokenizer), and stores
them as model.onnx and tokenizer.json in the destination directory.

Examples:
    python scripts/download_onnx_model.py --model bge-small-en-v1.5 --dry-run
    python scripts/download_onnx_model.py --model bge-small-en-v1.5 --dest models/bge-small-en-v1.5
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path
from typing import Any

MODELS: dict[str, dict[str, Any]] = {
    "bge-small-en-v1.5": {
        "repo": "Xenova/bge-small-en-v1.5",
        "revision": "ea104dacec62c0de699686887e3f920caeb4f3e3",
        "note": "INT8 quantized ONNX export; CLS pooling, 384 dims, BGE query prefix",
        "files": [
            {
                "remote": "onnx/model_quantized.onnx",
                "local": "model.onnx",
                "size": 34_014_426,
                "sha256": "6c9c6101a956d62dfb5e7190c538226c0c5bb9cb27b651234b6df063ee7dbfe4",
            },
            {
                "remote": "tokenizer.json",
                "local": "tokenizer.json",
                "size": 711_396,
                "git_blob_sha1": "688882a79f44442ddc1f60d70334a7ff5df0fb47",
            },
        ],
    },
    "all-minilm-l6-v2": {
        "repo": "Xenova/all-MiniLM-L6-v2",
        "revision": "751bff37182d3f1213fa05d7196b954e230abad9",
        "note": "INT8 quantized ONNX export; mean pooling, 384 dims, no query prefix",
        "files": [
            {
                "remote": "onnx/model_quantized.onnx",
                "local": "model.onnx",
                "size": 22_972_370,
                "sha256": "afdb6f1a0e45b715d0bb9b11772f032c399babd23bfc31fed1c170afc848bdb1",
            },
            {
                "remote": "tokenizer.json",
                "local": "tokenizer.json",
                "size": 711_661,
                "git_blob_sha1": "c17ed520ed8438736732a54957a69306b8822215",
            },
        ],
    },
}


def file_url(repo: str, revision: str, remote_path: str) -> str:
    return f"https://huggingface.co/{repo}/resolve/{revision}/{remote_path}"


def _hashes(path: Path) -> tuple[str, str, int]:
    size = path.stat().st_size
    sha256 = hashlib.sha256()
    # A git blob ID is SHA-1 over "blob <byte length>\\0" plus the content.
    git_digest = hashlib.sha1()
    git_digest.update(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            sha256.update(chunk)
            git_digest.update(chunk)
    return sha256.hexdigest(), git_digest.hexdigest(), size


def verify_file(path: Path, spec: dict[str, Any]) -> tuple[bool, str]:
    if not path.is_file():
        return False, "missing"
    actual_size = path.stat().st_size
    if actual_size != spec["size"]:
        return False, f"size {actual_size} != expected {spec['size']}"
    sha256, git_sha1, _size = _hashes(path)
    if "sha256" in spec and sha256 != spec["sha256"]:
        return False, f"sha256 {sha256} != expected {spec['sha256']}"
    if "git_blob_sha1" in spec and git_sha1 != spec["git_blob_sha1"]:
        return False, f"git blob sha1 {git_sha1} != expected {spec['git_blob_sha1']}"
    return True, "ok"


def download_file(url: str, dest: Path, spec: dict[str, Any]) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    temporary = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(
        url, headers={"User-Agent": "tiny-hybrid-rag-downloader/0.1"}
    )
    print(f"Downloading {url}", file=sys.stderr)
    try:
        with urllib.request.urlopen(request, timeout=120) as response, temporary.open(
            "wb"
        ) as handle:
            total = 0
            next_report = 4 * 1024 * 1024
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                handle.write(chunk)
                total += len(chunk)
                if total >= next_report:
                    print(f"  {total / 1048576:.1f} MiB...", file=sys.stderr)
                    next_report += 4 * 1024 * 1024
        ok, reason = verify_file(temporary, spec)
        if not ok:
            raise RuntimeError(f"verification failed for {url}: {reason}")
        os.replace(temporary, dest)
    finally:
        if temporary.exists():
            temporary.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(MODELS), default="bge-small-en-v1.5")
    parser.add_argument(
        "--dest",
        type=Path,
        default=None,
        help="destination directory (default: models/<model>)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print pinned URLs, sizes, and hashes without downloading",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="overwrite existing files even when they already verify",
    )
    args = parser.parse_args(argv)
    model = MODELS[args.model]
    dest = args.dest if args.dest is not None else Path("models") / args.model

    print(f"Model: {args.model} ({model['note']})")
    print(f"Source: https://huggingface.co/{model['repo']} @ {model['revision']}")
    print(f"Destination: {dest}")
    for spec in model["files"]:
        url = file_url(model["repo"], model["revision"], spec["remote"])
        integrity = spec.get("sha256") or spec.get("git_blob_sha1")
        kind = "sha256" if "sha256" in spec else "git-blob-sha1"
        print(f"  {spec['local']} <- {url}")
        print(f"    {spec['size']} bytes, {kind}={integrity}")
    if args.dry_run:
        print("Dry run only: nothing downloaded.")
        return 0

    for spec in model["files"]:
        target = dest / spec["local"]
        url = file_url(model["repo"], model["revision"], spec["remote"])
        if target.exists() and not args.force:
            ok, reason = verify_file(target, spec)
            if ok:
                print(f"Already present and verified: {target}")
                continue
            print(
                f"error: {target} exists but failed verification ({reason}); "
                "use --force to replace it",
                file=sys.stderr,
            )
            return 2
        try:
            download_file(url, target, spec)
        except Exception as exc:  # noqa: BLE001 - user-facing downloader error
            print(f"error: download failed: {exc}", file=sys.stderr)
            return 1
        print(f"Saved {target} ({spec['size']} bytes, verified)")

    print("\nNext steps:")
    print("  pip install -e '.[onnx]'")
    print(
        f"  tiny-rag ingest CORPUS.jsonl --db INDEX_DIR --embedder onnx "
        f"--model-dir {dest} --model-name {args.model}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
