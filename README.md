# qwen4-nvfp4

Convert [RadixArk's NVFP4 build of Qwen4-35B-A3B](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) (NVIDIA
ModelOpt, experts-only NVFP4) into GGUF files that run **NVFP4 weights on any NVIDIA card, with no FP4 hardware**:
Turing, Ampere, Ada and Blackwell (compute capability 7.5 and up). The 4-bit values are decoded in software by the
engine (UE4M3 block scales, E2M1 codes, int8 dots), so an RTX 4090 runs them at full speed. This repository holds the
converter, the lossless-repack proofs, the n-gram (PLE) table packer and the DFlash2 drafter packer; it is the
pipeline behind the published release
[clothes-pin/Qwen4-35B-A3B-NVFP4-Strata](https://huggingface.co/clothes-pin/Qwen4-35B-A3B-NVFP4-Strata).

Nothing here is Strata-specific beyond the output's tensor layout (Strata's `qwen4exp` GGUF layout and engine pack);
the converter itself is llama.cpp's, and the GGUFs it writes are the ones Strata's engine reads.

## What it produces

| Tool | Output | Notes |
|---|---|---|
| `tools/qwen4_nvfp4_convert.py` | the model GGUF (routed experts NVFP4, the rest Q8_0 / BF16) | `--mmproj` writes the vision projector instead |
| `tools/ple_fp8_pack.py` | the n-gram (PLE) table as FP8, byte for byte from the checkpoint | one-tensor GGUF, `strata.ple.format = f8_e4m3` |
| `tools/nvfp4_verify.py` | a proof, not a file | every checkpoint scale byte + sampled experts dequantize bit for bit |
| `tools/nvfp4_verify_gguf.py` | a proof, not a file | the written GGUF against the checkpoint: expert order, scale order, type policy, PLE table |
| `tools/dflash2_pack.py` | the DFlash2 draft model as an engine pack | from RadixArk's Qwen4 DFlash2 checkpoint (or Flash-Next's) |

The engine pack itself (`experts.bin`, `index.txt`, ...) is Strata's `tools/iq_pack.py`, run on the converted GGUF:

```sh
python <strata>/terminal/tools/iq_pack.py --gguf <model>.gguf --out <pack> --compat-bf16
```

## How to run it

1. A Python 3.10+ virtualenv with the requirements (`pip install -r requirements.txt`; a CPU torch build is enough
   for conversion):

   ```sh
   python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
   ```

2. Download the checkpoint (all 11 shards; shards 1-5 are the FP8 PLE table only, and `qwen4_nvfp4_convert.py`
   drops them, so shards 6-11 suffice for the model):

   ```sh
   hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir <checkpoint>
   ```

3. A **reference** Qwen4-35B-A3B trunk GGUF. The checkpoint ships a tiktoken model and remote tokenizer code, and
   nothing from it is executed: the tokenizer metadata and the PLE row width are copied from a reference GGUF of the
   same model (any Qwen4-35B-A3B trunk40 build, e.g. Unsloth's UD-IQ4_XS trunk after `qwen4_split_gguf.py`, or a
   Strata-prepared one). No tensor of it is copied.

4. Convert:

   ```sh
   .venv/bin/python tools/qwen4_nvfp4_convert.py --model <checkpoint> --reference <ref.gguf> --outfile <model>.gguf
   .venv/bin/python tools/qwen4_nvfp4_convert.py --mmproj --model <checkpoint> --reference <ref.gguf> --outfile mmproj.gguf
   .venv/bin/python tools/ple_fp8_pack.py --model <checkpoint> --out <ple>.gguf
   ```

5. Prove it:

   ```sh
   .venv/bin/python tools/nvfp4_verify.py --model <checkpoint> --experts 6 --scan-all
   .venv/bin/python tools/nvfp4_verify_gguf.py --model <checkpoint> --gguf <model>.gguf --ple-gguf <ple>.gguf
   ```

6. The draft model (optional; DFlash2 needs Strata engine 0.1.77 or newer):

   ```sh
   hf download RadixArk/Qwen4-35B-A3B-Dflash2 --revision e2d573467f835d61d460885e34eb2b0fdd52f187 --local-dir <dflash2>
   python tools/dflash2_pack.py <dflash2>/model.safetensors <dflash2>/config.json <out>.pack --source RadixArk/Qwen4-35B-A3B-Dflash2
   ```

`examples/strata-configs/` holds the two run configs the published release ships (one request at a time up to
1,048,576 tokens of context, and three requests at once); replace `<DIR>` with the download folder and run them with
`strata serve --config`.

## What was measured (the release this pipeline produced)

On the RadixArk checkpoint above, with the released Strata engine 0.1.77 on an RTX 4090 (24 GB, `sm_89`):

- **Lossless experts:** `nvfp4_verify.py --scan-all` on the checkpoint: 30,720 scale tensors (1.88 GiB of scale
  bytes) with no sign bit and no NaN; sampled experts from layers 0-38 dequantize bit for bit, checkpoint and GGUF
  alike ("RESULT: lossless").
- **Quality** (Strata's yardstick, 4,995 positions, against Unsloth's UD-Q8_K_XL run the same way): top-1 90.63%,
  mean KL 0.094, perplexity 6.272 (Q8_0: 6.336) — level with UD-IQ4_XS (90.01% / 0.087 / 6.302).
- **Speed:** decode 229-237 tok/s with one request and 228-259 tok/s across three, against UD-IQ4_XS's 236-244 and
  249-283. NVFP4 is not a speed win on pre-Blackwell cards (the per-16 scales are applied in FP32 after every int8
  step; see [Strata's NVFP4 page](https://github.com/Niko1221/Strata/blob/main/docs/NVFP4.md)); it is a quality
  build: RadixArk's own quantization, repacked without loss, with the model's FP8 n-gram table.

## Layout

- `tools/` — the pipeline. `qwen4_nvfp4_convert.py` and `nvfp4_convert.py` run the vendored converter with the type
  policy the engine needs; `strata_gguf*.py` / `strata_quants*.py` are Strata's GGUF reader/writer and quantizers
  (MIT), vendored so the verification tools need no Strata checkout; `_paths.py` points the tools at the vendored
  converter.
- `third_party/strata-gguf-py/` — llama.cpp's `gguf-py` and Hugging Face converter, frozen at the commit its
  `UPSTREAM.md` names (MIT, byte-identical to upstream).
- `examples/strata-configs/` — the release's two run configs.

## License

MIT (see `LICENSE`), as Strata's tools. The model weights are not in this repository: the checkpoint and the DFlash2
drafter are Apache-2.0 (Qwen team; RadixArk). See `NOTICE`.
