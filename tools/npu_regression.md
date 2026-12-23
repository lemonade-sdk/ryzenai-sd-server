# Native server text-to-image regression

Use a Windows Ryzen AI system compatible with the selected checkpoints,
`xrt-smi` on PATH, and a Release server with matching ONNX Runtime and
Ryzen AI deployment DLLs. Install `huggingface_hub`, `Pillow`, `requests`
and `tokenizers` in a Python 3.11+ environment. Some public repositories
require individual access approval; use your existing Hugging Face login.

From the repository root, start with one model and a new, short output path:

```powershell
$server = "build/bin/Release/ryzenai-sd-server.exe"
python -B -u tools/npu_regression.py --server $server --out ../turbo-run --models sdxl-turbo
python -B -u tools/npu_regression.py --server $server --out ../full-run
```

The default run uses the nine entries in [npu_regression.json](npu_regression.json)
in order. Each entry lists the repository, immutable revision, server variant,
square resolution, steps and guidance. `--models` accepts one or more keys.
`--before-server` optionally runs a trusted comparison executable on the same
files first. Its results under `before/` do not count toward success.
`--reference` compares the first Turbo PNG with an earlier sample.

The runner checks free space, verifies checkpoint files against Hub metadata
and starts one local server at a time. `--reuse` accepts a read-only Hub cache
on the same NTFS volume as the output. For long Dynamic Dispatch metadata
paths the runner creates temporary short hard links to the verified files;
it does not convert the model. A successful run removes only its own temporary
download after saving and checking the results. A failure leaves the private
download directory printed at startup for inspection and continues with the
remaining models. The final status is nonzero if any model failed.

Each result directory contains the server log, XRT reports and two PNGs
(lemons and a blue teapot, seed 42). Save stdout for request timings,
hashes and cleanup details. Check images visually: distinct pixels and
completed NPU work do not establish quality or full-NPU execution.

## Conditioning and optional inputs

- Playground v2.5 uses the EDM DPM++ 2M midpoint schedule and per-channel
  VAE normalization. These constants are specific to the supported config.
- FLUX.1 Schnell and the SD3 family require T5 and SentencePiece. On Windows,
  `text_encoder_3_int4/model.onnx` without a Dynamic Dispatch cache uses
  DirectML on adapter 0. Use a DirectML-enabled ORT SDK and runtime with
  graph assignment reporting. Quantized projections must run on DirectML;
  auxiliary nodes can run on CPU. The transformer and decoder use the NPU.
  The runner checks token IDs against the fast tokenizer, requires different
  embeddings for different prompts, and repeats the first prompt to check
  both the T5 output signature and the PNG bytes.
- To exercise your own compatible SD3-family checkpoint, supply a local
  `--sd3-config` JSON file **outside the repository** and explicitly select
  `--models sd3` or `--models sd35`. Keys are `sd3` and/or `sd35`; each
  value is an array of Hub repository ID, full 40-character revision,
  square resolution, step count and guidance. The runner expects shared
  components in `common/` and the denoiser under `normal/transformer/`.
  When launching the server manually use `--variant sd35` if the model
  path does not identify version 3.5.

For numeric checks without model downloads:

```powershell
cmake --build build --config Release --target scheduler-check
& build/bin/Release/scheduler-check.exe
```
