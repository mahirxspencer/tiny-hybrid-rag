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
                "git_blob_sha1": "688882a79f44442ddc1f60d70334a7ff5df0fb47",
            },
            {
                "remote": "tokenizer.json",
                "local": "tokenizer.json",
                "size": 711_396,
                "sha1": "688882a79f44442ddc1f60d70334a7ff5df0fb47",
            },
        ],
    },
}
