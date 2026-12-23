"""Offline import settings for Inkling models. See NOTICE for upstream credits."""
from __future__ import annotations

import os
from pathlib import Path

INKLING_COMMUNITY_SOURCES = {
    "safetensors": {"repo": "thinkingmachines/Inkling-2-Mini", "format": "safetensors"},
    "gguf": {"repo": "unsloth/Inkling-2-Mini-GGUF", "format": "gguf"},
}


def detect_inkling_source_format(path: str | os.PathLike) -> str | None:
    """Detect whether `path` is a `.haro`, official HF `safetensors`, or `.gguf` Inkling-2-Mini source."""
    p = Path(path)
    if p.is_dir():
        if (p / "model.safetensors.index.json").is_file() or (p / "model-00001-of-00001.safetensors").is_file():
            return "safetensors"
        if any(f.suffix.lower() == ".safetensors" and f.name != "mtp.safetensors" for f in p.iterdir() if f.is_file()):
            return "safetensors"
        return None
    if not p.is_file():
        return None
    low = p.name.lower()
    if low.endswith(".haro"):
        return "haro"
    if low.endswith(".safetensors") or low == "model.safetensors.index.json":
        return "safetensors"
    if low.endswith(".gguf"):
        try:
            with p.open("rb") as fh:
                if fh.read(4) == b"GGUF":
                    return "gguf"
        except OSError:
            pass
    return None


def build_inkling_import_args(
    model_path: str | os.PathLike,
    *,
    max_context: int = 131072,
    parallel: int = 1,
    gpus: int = 1,
    ep_split: float | None = None,
    kv: str | None = None,
    vram_reserve_mib: int | None = None,
    cpu_threads: int | None = None,
    dspark_path: str | os.PathLike | None = None,
    vision_path: str | os.PathLike | None = None,
) -> list[str]:
    """Build unified `haro-inkling` engine args for `.haro` (default), official `safetensors`, or `.gguf`."""
    args = ["--native", str(model_path), "--max-context", str(max_context)]
    if parallel > 1:
        args += ["--parallel", str(parallel)]
    if gpus > 1:
        args += ["--gpus", str(gpus)]
        if ep_split is not None:
            args += ["--ep-split", f"{ep_split:.3f}"]
    if kv:
        args += ["--kv", str(kv)]
    if vram_reserve_mib is not None and vram_reserve_mib >= 0:
        args += ["--vram-reserve-mib", str(vram_reserve_mib)]
    if cpu_threads is not None and cpu_threads > 0:
        args += ["--cpu-threads", str(cpu_threads)]
    if dspark_path:
        args += ["--dspark", str(dspark_path)]
    if vision_path:
        args += ["--vision", str(vision_path)]
    return args
