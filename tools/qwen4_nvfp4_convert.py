"""tools/qwen4_nvfp4_convert.py - RadixArk's Qwen4-35B-A3B NVFP4 (ModelOpt) checkpoint -> a Strata qwen4exp GGUF.

    python tools/qwen4_nvfp4_convert.py --model <RadixArk/Qwen4-35B-A3B-NVFP4 dir> \
        --reference <a prepared Qwen4-35B-A3B trunk40 GGUF> --outfile <trunk40-NVFP4.gguf>

RadixArk/Qwen4-35B-A3B-NVFP4 is ModelOpt's experts-only recipe: the routed experts of all 40 layers are NVFP4 (group 16,
E4M3 block scales, one F32 weight_scale_2 per expert and projection), the PLE n-gram table is FP8, and everything else
is the BF16 source.  Its tensors use the same names and config keys as Qwen3.8-Flash-Next, so this is
tools/nvfp4_convert.py (the vendored converter's Qwen4ExpTextModel with Strata's type policy) with four differences:

  * the architecture name: the checkpoint says Qwen4MoeForConditionalGeneration, registered here as an alias of
    Qwen4ExpTextModel (the vendored converter has no Qwen4-35B-A3B class of its own; the published GGUFs come from
    mainline llama.cpp and go through tools/qwen4_split_gguf.py instead);
  * the PLE n-gram table: the checkpoint's FP8 copy (shards 1-5, ~20 GB) need not be downloaded.  The converter is
    given a view of the checkpoint whose index lists only the shards that are present and no n-gram shard; the row
    width it would have read from a shard is taken from --reference (the same model's table), and the engine keeps
    reading the table with --ple-gguf from the GGUF build it already has;
  * the vocabulary: the checkpoint ships a tiktoken model and remote tokenizer code, not tokenizer.json.  Nothing is
    imported from the checkpoint: the tokenizer.* metadata is copied from --reference, which is Qwen4-35B-A3B's own;
  * the MTP block is dropped as in nvfp4_convert.py (the DFlash2 drafter, or a separately packed MTP head, drafts);
  * the shared-expert gate `blk.N.ffn_gate_inp_shexp.weight` is written 1-D F32 [n_embd], as in the published GGUFs.

The experts are repacked into ggml's block_nvfp4 without loss (the converter's _nvfp4_pack; tools/nvfp4_verify.py
checks it bit for bit) with the per-expert F32 `blk.N.ffn_{gate,up,down}_exps.scale` tensors iq_pack.py needs.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nvfp4_convert as NC  # noqa: E402  (sets up the vendored gguf-py / converter paths and the type policy)

gguf = NC.gguf
Q4 = NC.Q4
ARCH_ALIAS = "Qwen4MoeForConditionalGeneration"
NGRAM = ".ngram_embedding.shard_"


def make_view(src: pathlib.Path, view: pathlib.Path) -> dict:
    """A directory of symlinks to the checkpoint's present shards and config files, with an index that names only
    tensors in those shards and no PLE n-gram shard.  No code file of the checkpoint is linked."""
    view.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.suffix == ".json" and f.name != "model.safetensors.index.json" or f.suffix == ".safetensors":
            link = view / f.name
            if link.is_symlink() or link.exists():
                link.unlink()
            link.symlink_to(f.resolve())
    index = json.loads((src / "model.safetensors.index.json").read_text())
    wm = index["weight_map"]
    kept = {n: s for n, s in wm.items() if (src / s).exists() and NGRAM not in n}
    missing = sorted({s for n, s in wm.items() if not (src / s).exists()})
    stray = [n for n, s in wm.items() if not (src / s).exists() and NGRAM not in n]
    if stray:
        raise SystemExit(f"qwen4_nvfp4_convert: {len(stray)} non-PLE tensors are in shards that are not here "
                         f"({sorted({wm[n] for n in stray})}); download them first")
    (view / "model.safetensors.index.json").write_text(json.dumps({"metadata": index.get("metadata", {}), "weight_map": kept}))
    return {"tensors_kept": len(kept), "tensors_dropped": len(wm) - len(kept), "shards_absent": missing}


def reference_fields(ref: pathlib.Path):
    r = gguf.GGUFReader(str(ref))
    return r, {k: f for k, f in r.fields.items()}


def install(ref: pathlib.Path) -> None:
    NC.install_policy()
    import conversion
    from conversion.base import ModelBase
    conversion.TEXT_MODEL_MAP[ARCH_ALIAS] = "qwen4exp"          # get_model_class imports the module named here ...
    ModelBase.register(ARCH_ALIAS)(Q4.Qwen4ExpTextModel)       # ... then looks the class up in the registry
    conversion.MMPROJ_MODEL_MAP[ARCH_ALIAS] = "qwen4exp"        # --mmproj: the vision tower (an unmodified Qwen3-VL ViT)
    ModelBase.register(ARCH_ALIAS)(Q4.Qwen4ExpVisionModel)
    _, fields = reference_fields(ref)
    row_dim = int(fields["qwen4exp.embedding_length_per_layer_input"].contents())
    cls = Q4.Qwen4ExpTextModel
    base_init = cls.__init__

    def __init__(self, *args, **kwargs):
        base_init(self, *args, **kwargs)
        self._ple_row_dim = row_dim          # the n-gram table's row width (no shard is read here)

    def set_vocab(self):
        # Qwen4-35B-A3B's own tokenizer, as the reference GGUF carries it (nothing from the checkpoint is executed)
        for key, f in fields.items():
            if not key.startswith("tokenizer."):
                continue
            vtype = f.types[0]
            if vtype == gguf.GGUFValueType.ARRAY:
                self.gguf_writer.add_key_value(key, f.contents(), vtype, sub_type=f.types[-1])
            else:
                self.gguf_writer.add_key_value(key, f.contents(), vtype)

    base_modify = cls.modify_tensors

    def modify_tensors(self, data_torch, name, bid):
        # the shared-expert gate is [1, n_embd] in the checkpoint; the published GGUFs (and the engine's q4_lite path)
        # have it as a 1-D F32 vector of n_embd, so it is written the same way (1-D tensors are F32 in the writer)
        for new_name, data in base_modify(self, data_torch, name, bid):
            if new_name.endswith("ffn_gate_inp_shexp.weight"):
                data = data.reshape(-1)
            yield new_name, data

    cls.__init__ = __init__
    cls.set_vocab = set_vocab
    cls.modify_tensors = modify_tensors


def release_metadata(model_id: str) -> dict:
    """The authorship fields the converter's folder-name heuristics would take from the temporary view dir ("...-Strata.view"),
    derived from the release's own model id instead: {"general.basename": "Qwen4", "general.finetune": "NVFP4-Strata",
    "general.size_label": "35B-A3B"} for "Qwen4-35B-A3B-NVFP4-Strata".  Empty fields are dropped."""
    _, _, basename, finetune, _, size_label = gguf.Metadata.get_model_id_components(model_id, 0)
    return {k: v for k, v in ((gguf.Keys.General.BASENAME, basename), (gguf.Keys.General.FINETUNE, finetune),
                              (gguf.Keys.General.SIZE_LABEL, size_label)) if v}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="RadixArk/Qwen4-35B-A3B-NVFP4 (shards 6-11 suffice)")
    ap.add_argument("--reference", required=True, help="a prepared Qwen4-35B-A3B trunk GGUF (tokenizer and PLE row width)")
    ap.add_argument("--outfile", required=True)
    ap.add_argument("--name", default=None,
                    help="general.name of the output (default: a title for the trunk, or for the vision projector with --mmproj)")
    ap.add_argument("--model-id", default="Qwen4-35B-A3B-NVFP4-Strata",
                    help="the release's model id: general.basename, general.finetune and general.size_label are taken from it")
    ap.add_argument("--mmproj", action="store_true", help="write the vision projector (the checkpoint's BF16 vision tower) instead")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.name is None:
        a.name = "Qwen4-35B-A3B vision (RadixArk, BF16)" if a.mmproj else "Qwen4-35B-A3B NVFP4 (RadixArk) for Strata"
    src, out, ref = pathlib.Path(a.model), pathlib.Path(a.outfile), pathlib.Path(a.reference)
    out.parent.mkdir(parents=True, exist_ok=True)
    view = out.parent / (out.stem + ".view")
    info = make_view(src, view)
    print(f"qwen4_nvfp4_convert: view {view}: {info}", flush=True)
    install(ref)
    import convert_hf_to_gguf as C  # noqa: E402  (after the classes are patched)
    if not os.environ.get("TMPDIR"):
        tempfile.tempdir = str(out.parent)
    # the converter's folder-name heuristics would read the temp view dir ("...-Strata.view") into general.finetune;
    # the release's own model id gives the three authorship fields instead
    meta = out.parent / (out.stem + ".metadata.json")
    meta.write_text(json.dumps(release_metadata(a.model_id), indent=2) + "\n")
    sys.argv = ["convert_hf_to_gguf.py", str(view), "--outtype", "bf16" if a.mmproj else "q8_0", "--outfile", str(out),
                "--use-temp-file", "--model-name", a.name, "--metadata", str(meta)]
    if a.mmproj:
        sys.argv.append("--mmproj")
    if a.dry_run:
        sys.argv.append("--dry-run")
    t0 = time.time()
    rc = C.main()
    took = time.time() - t0
    if not a.dry_run:
        meta_text = meta.read_text() if meta.exists() else ""
        meta.unlink(missing_ok=True)
        manifest = {"source": str(src.resolve()), "reference": str(ref.resolve()), "view": info,
                    "model_id": a.model_id, "metadata": json.loads(meta_text or "{}"),
                    "policy": "tools/nvfp4_convert.py (BF16 small projections, Q8_0 the rest, NVFP4 experts + F32 .scale)",
                    "ple_table": "not written: --ple-gguf the reference build's PLE GGUF", "mtp": "dropped",
                    "seconds": round(took, 1)}
        out.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"qwen4_nvfp4_convert: done in {took:.0f} s", flush=True)
    return rc or 0


if __name__ == "__main__":
    raise SystemExit(main())
