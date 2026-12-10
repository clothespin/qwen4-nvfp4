"""_paths.py - where this repo's tools find the GGUF library and llama.cpp's converter.

This repository vendors both under third_party/strata-gguf-py (frozen at the llama.cpp commit its UPSTREAM.md names,
MIT): the `gguf` package (the GGUF reader/writer and quantizers) and `converter/` (llama.cpp's Hugging Face converter,
which imports `gguf` itself). The NVFP4 conversion runs that converter; the verification tools read and write GGUF
with the reader/writer in tools/strata_gguf.py (Strata's own, MIT, with gguf-py's names).

Nothing here downloads anything: if third_party/strata-gguf-py is missing, the tools say so and stop.
"""
from __future__ import annotations

import sys
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
VENDORED = TOOLS.parent / "third_party" / "strata-gguf-py"


def gguf_py() -> str:
    """The vendored gguf-py (the folder holding the `gguf` package)."""
    if (VENDORED / "gguf").is_dir():
        return str(VENDORED)
    sys.exit("gguf-py was not found: expected it in third_party/strata-gguf-py beside tools/ (this repository vendors it)")


def add_gguf_py() -> None:
    p = gguf_py()
    if p not in sys.path:
        sys.path.insert(0, p)


def converter_dir() -> str:
    """llama.cpp's Hugging Face converter (convert_hf_to_gguf.py and conversion/), vendored beside gguf-py."""
    c = VENDORED / "converter"
    if (c / "convert_hf_to_gguf.py").is_file():
        return str(c)
    sys.exit("llama.cpp's converter was not found: expected third_party/strata-gguf-py/converter in this repository")


def gguf_lib():
    """The GGUF reader/writer and quantizers the verification tools use, with gguf-py's names: tools/strata_gguf.py."""
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))
    import strata_gguf
    return strata_gguf
