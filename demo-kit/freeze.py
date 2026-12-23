#!/usr/bin/env python3
"""freeze.py - Dual LF-normalized SHA-256 sealer & verifier (MANIFEST.sha256 + freeze_manifest.json).

Never hashes weights, binaries, or caches:
  weights_hashed=False, binaries_hashed=False, caches_hashed=False.
"""
from __future__ import annotations

import json
import hashlib
import sys
from pathlib import Path
from typing import Dict, List, Tuple

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "MANIFEST.sha256"
FREEZE_JSON = HERE / "freeze_manifest.json"
SEAL_NAMES = {MANIFEST.name, FREEZE_JSON.name}
ALLOWED_SUFFIXES = {".py", ".json", ".md", ".txt", ".sh", ".ps1", ".awk"}
FORBIDDEN_SUFFIXES = {".bin", ".safetensors", ".gguf", ".mih", ".vxdf", ".pt", ".pth", ".so", ".dll", ".exe"}


def iter_source_files() -> List[Tuple[str, Path]]:
    files: List[Tuple[str, Path]] = []
    for p in sorted(HERE.rglob("*")):
        if "__pycache__" in p.parts or p.name in SEAL_NAMES:
            continue
        if p.is_dir():
            continue
        if p.is_symlink() or not p.is_file():
            raise RuntimeError(f"unexpected non-regular entry: {p}")
        suf = p.suffix.lower()
        if suf in FORBIDDEN_SUFFIXES:
            raise RuntimeError(f"forbidden binary/weight file in demo kit root: {p.name}")
        if suf not in ALLOWED_SUFFIXES:
            raise RuntimeError(f"unexpected file suffix in demo kit root: {p.name}")
        raw = p.read_bytes()
        if b"\x00" in raw:
            raise RuntimeError(f"binary bytes refused in demo kit root: {p.name}")
        raw.decode("utf-8")
        rel = p.relative_to(HERE).as_posix()
        if rel.startswith("/") or ".." in Path(rel).parts:
            raise RuntimeError(f"escaping path refused: {rel}")
        files.append((rel, p))
    return files


def sha256_lf(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def build_map() -> Dict[str, str]:
    return {rel: sha256_lf(p) for rel, p in iter_source_files()}


def seal() -> int:
    fmap = build_map()
    lines = [f"{digest}  {rel}" for rel, digest in fmap.items()]
    MANIFEST.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    jobj = {
        "schema": "haro-freeze-manifest/1.0",
        "kit_id": HERE.name,
        "n_files": len(fmap),
        "hash_mode": "sha256_lf",
        "weights_hashed": False,
        "binaries_hashed": False,
        "caches_hashed": False,
        "files": fmap,
    }
    FREEZE_JSON.write_text(json.dumps(jobj, indent=2, sort_keys=False) + "\n", encoding="utf-8", newline="\n")
    print(
        f"FREEZE_OK n_files={len(fmap)} weights_hashed=False binaries_hashed=False caches_hashed=False",
        flush=True,
    )
    return 0


def verify() -> int:
    for sf in (MANIFEST, FREEZE_JSON):
        if sf.is_symlink() or not sf.is_file() or sf.stat().st_size == 0:
            raise RuntimeError(f"missing, empty, or symlinked seal file: {sf}")
    cur = build_map()

    saved_list: Dict[str, str] = {}
    for raw in MANIFEST.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        digest, rel = line.split("  ", 1)
        if rel in saved_list:
            raise RuntimeError(f"duplicate entry in MANIFEST.sha256: {rel}")
        if rel.startswith("/") or ".." in Path(rel).parts:
            raise RuntimeError(f"escaping path in MANIFEST.sha256: {rel}")
        saved_list[rel] = digest

    jobj = json.loads(FREEZE_JSON.read_text(encoding="utf-8"))
    if jobj.get("weights_hashed") is not False or jobj.get("binaries_hashed") is not False or jobj.get("caches_hashed") is not False:
        raise RuntimeError("freeze_manifest.json violates *_hashed=False invariant")
    saved_json = jobj.get("files")
    if not isinstance(saved_json, dict):
        raise RuntimeError("freeze_manifest.json missing files dict")

    if saved_list != cur:
        raise RuntimeError("MANIFEST.sha256 mismatch against live kit files")
    if saved_json != cur:
        raise RuntimeError("freeze_manifest.json mismatch against live kit files")
    if saved_list != saved_json:
        raise RuntimeError("MANIFEST.sha256 and freeze_manifest.json disagree")

    print(
        f"FREEZE_OK n_files={len(cur)} weights_hashed=False binaries_hashed=False caches_hashed=False",
        flush=True,
    )
    return 0


def main(argv: List[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    cmd = args[0] if args else "verify"
    if cmd in ("seal", "--seal"):
        return seal()
    if cmd in ("verify", "--verify"):
        return verify()
    raise SystemExit("usage: freeze.py [seal|verify|--seal|--verify]")


if __name__ == "__main__":
    raise SystemExit(main())
