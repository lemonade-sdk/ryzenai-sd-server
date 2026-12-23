"""Run pinned text-to-image checkpoints through the native server, one at a time."""

import argparse
import base64
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import requests
from PIL import Image, ImageChops, ImageStat

MODELS = json.loads(Path(__file__).with_suffix(".json").read_text(encoding="utf-8"))
SD3_MODELS = {"sd3", "sd35"}
DML_T5_MODELS = SD3_MODELS | {"flux1-schnell"}
PROMPTS = (
    "Still life photograph of three fresh bright yellow lemons and green leaves on a white ceramic plate, rustic wood table, soft window sunlight, detailed citrus peel, no people, no text",
    "Studio still life photograph of a single glossy cobalt blue ceramic teapot with a curved handle and a long spout on black slate, dark background, soft side lighting, no people, no text",
)
SEED = 42


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def free(root):
    return shutil.disk_usage(root).free


def verify(path, entry):
    if not path.is_file() or path.stat().st_size != entry.size:
        return False
    if entry.lfs:
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest() == entry.lfs.sha256
    return hashlib.sha1(f"blob {entry.size}\0".encode() + path.read_bytes()).hexdigest() == entry.blob_id


def read_sd3_config(path):
    """Load local SD3-family entries without changing the checked-in list."""
    from huggingface_hub.utils import validate_repo_id

    entries = json.loads(path.read_text(encoding="utf-8"))
    check(isinstance(entries, dict) and entries and entries.keys() <= SD3_MODELS,
          "expected a JSON object keyed by sd3 or sd35")
    models = {}
    for variant, settings in entries.items():
        repo, revision, width, steps, cfg = settings
        validate_repo_id(repo)
        check(re.fullmatch(r"[0-9a-f]{40}", revision), "expected a full revision")
        check(type(width) is int and width > 0 and width % 8 == 0, "invalid square resolution")
        check(type(steps) is int and steps > 0, "invalid step count")
        check(type(cfg) in (int, float) and 0 <= cfg < float("inf"), "invalid CFG")
        models[variant] = [repo, revision, variant, width, steps, cfg]
    return models


def prepare(name, out, reuse):
    from huggingface_hub import hf_hub_download, model_info

    repo, revision = MODELS[name][:2]
    info = model_info(repo, revision=revision, files_metadata=True)
    check(info.sha == revision, "revision mismatch")
    files = info.siblings
    if name in SD3_MODELS:
        # Only the text-to-image components; omit inpainting and ControlNet.
        files = [f for f in files if f.rfilename.startswith(("common/", "normal/transformer/"))]
    check(files and all(not Path(f.rfilename).anchor and ".." not in Path(f.rfilename).parts
                        for f in files), "missing or invalid checkpoint paths")
    size = sum(f.size for f in files)
    rel = Path("models--" + repo.replace("/", "--")) / "snapshots" / revision
    existing = reuse / rel if reuse else None
    print(f"{repo}@{revision} bytes={size} free={free(out)}", flush=True)
    if existing and existing.is_dir() and all(verify(existing / f.rfilename, f) for f in files):
        return existing, None, size, files
    if free(out) < size * 2 + 5 * 2**30:
        raise RuntimeError("insufficient disk; skipped before download")
    # Keep Windows DD filenames within MAX_PATH, including the longest revision paths.
    owned = Path(tempfile.mkdtemp(prefix="hf-", dir=out.parent))
    print("Private staging:", owned, flush=True)

    def download(entry):
        for attempt in range(3):
            try:
                p = hf_hub_download(repo, entry.rfilename, revision=revision, cache_dir=owned)
                check(verify(Path(p), entry), "hash mismatch: " + entry.rfilename)
                return
            except Exception as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status in (401, 403) or attempt == 2:
                    raise RuntimeError(f"{entry.rfilename}: {type(exc).__name__} HTTP={status}") from None
                time.sleep(2 ** attempt)

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(download, sorted(files, key=lambda f: -f.size)))
    return owned / rel, owned, size, files


def check_checkpoint_config(snapshot, name):
    root = snapshot / "common" if name in SD3_MODELS else snapshot
    sched = json.loads((root / "scheduler/scheduler_config.json").read_text())
    vae = json.loads((root / "vae_decoder/config.json").read_text())
    print("Checkpoint scheduler:", sched)
    if name == "playground-v25":
        expected = dict(_class_name="EDMDPMSolverMultistepScheduler", sigma_min=.002, sigma_max=80,
                        sigma_data=.5, rho=7, prediction_type="epsilon", algorithm_type="dpmsolver++",
                        solver_order=2, solver_type="midpoint", final_sigmas_type="zero", thresholding=False)
        check(expected.items() <= sched.items(), "unsupported Playground scheduler")
        check(vae["scaling_factor"] == .5 and vae["latents_mean"] == [-1.6574, 1.886, -1.383, 2.5155]
              and vae["latents_std"] == [8.4927, 5.9022, 6.5498, 5.2299], "Playground VAE mismatch")
    else:
        shift, scale, bias = (1, .3611, .1159) if name == "flux1-schnell" else (3, 1.5305, .0609)
        check(sched["_class_name"] == "FlowMatchEulerDiscreteScheduler" and sched["shift"] == shift
              and not sched.get("use_dynamic_shifting", False), "unexpected FlowMatch scheduler")
        check((vae["scaling_factor"], vae["shift_factor"]) == (scale, bias), "VAE mismatch")


def run_checkpoint(exe, snapshot, files, name, out, reference, baseline):
    def generate(path):
        if baseline:
            before = out / "before"
            before.mkdir()
            print("Before:", baseline, flush=True)
            try:
                render(baseline, path, name, before, reference, before_run=True)
            except (RuntimeError, requests.RequestException) as err:
                print("Baseline refused generation:", err)
        print("Current:", exe, flush=True)
        render(exe, path, name, out, reference)
        if name in DML_T5_MODELS:
            t5_files = [f for f in files if "text_encoder_3_int4/model.onnx" in f.rfilename]
            check(len(t5_files) == 2 and all(verify(path / f.rfilename, f) for f in t5_files),
                  "T5 source descriptor or weights changed")
            print("Verified original T5 ONNX and external data unchanged after server exit")

    if name in DML_T5_MODELS or name == "playground-v25":
        check_checkpoint_config(snapshot, name)
    elif name != "flux2-klein-4b":
        return generate(snapshot)
    # Shorten long Dynamic Dispatch metadata paths in HF snapshots.
    # Preserve the "3.5" marker used to distinguish SD3.5 from SD3.
    prefix = "sd3.5" if name == "sd35" else MODELS[name][2]
    with tempfile.TemporaryDirectory(prefix=prefix + "-", dir=out.parent) as folder:
        short = Path(folder)
        longest = max(len(str(short / f.rfilename)) for f in files)
        check(longest < 260, "choose a shorter --out path")
        for entry in files:
            dest = short / entry.rfilename
            dest.parent.mkdir(exist_ok=True, parents=True)
            source = (snapshot / entry.rfilename).resolve(strict=True)
            dest.hardlink_to(source)
            check(dest.samefile(source), "snapshot link mismatch")
        print(f"Linked {len(files)} verified files: {snapshot} -> {short} max_path={longest}")
        generate(short)
    print("Released temporary hard links:", short)


def context_counts(pid, path):
    raw = subprocess.check_output(["xrt-smi", "examine", "-r", "aie-partitions"],
                                  text=True, timeout=20)
    path.write_text(raw)
    check("NPU" in raw, "unexpected NPU")
    lines = raw.splitlines()
    values = {}
    for i, line in enumerate(lines):
        cols = [v.strip() for v in line.split("|")]
        if len(cols) < 8 or cols[1] != str(pid):
            continue
        next_row = [v.strip() for v in lines[i + 1].split("|")]
        check(next_row[1] == "ryzenai-sd-server.exe", "unexpected XRT process name")
        check(cols[3] == next_row[3] and cols[6] == "0", "incomplete or failed NPU work")
        values[cols[2]] = int(next_row[3])
    print(f"$ xrt-smi examine -r aie-partitions\n{raw}Server PID={pid} completed={values}", flush=True)
    return values


def verify_t5(snapshot, name, prompt, text):
    # Compare the server's SentencePiece IDs with the checkpoint's separate
    # fast tokenizer export, including EOS, truncation and padding.
    from tokenizers import Tokenizer

    flux = name == "flux1-schnell"
    length = 256 if flux else 83
    folder = "tokenizer_2" if flux else "common/tokenizer_3"
    tokenizer = Tokenizer.from_file(str(snapshot / folder / "tokenizer.json"))
    tokenizer.no_padding()
    tokenizer.no_truncation()
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids[:length - 1] + [1]
    token_hash = 14695981039346656037
    for value in ids + [0] * (length - len(ids)):
        token_hash = ((token_hash ^ value) * 1099511628211) & ((1 << 64) - 1)
    match = re.search(rf"T5 output encoder_outputs fp16 \[1,{length},4096\] tokens=(\d+) rms=\S+ signature=(\d+)", text)
    check(match and int(match[1]) == token_hash and "using zeros" not in text and "CLIP fallback" not in text,
          "T5 conditioning or token mismatch")
    print(f"T5 token IDs matched {folder}/tokenizer.json: {len(ids)} tokens including EOS, padded to {length}")
    return match[2]


def render(exe, snapshot, name, out, reference, before_run=False):
    repo, _, variant, width, steps, cfg = MODELS[name]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    client = requests.Session()
    client.trust_env = False
    cmd = [str(exe), "--server", "--model-path", str(snapshot), "--listen-port", str(port),
           "--dd-root", str(exe.parent), "--dd-plugins-root", "", "--verbose",
           "-W", str(width), "-H", str(width), "-n", str(steps), "-g", str(cfg)]
    env = os.environ.copy()
    for key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "DD_PLUGINS_ROOT", "DISPLAY", "WAYLAND_DISPLAY"):
        env.pop(key, None)
    env["HF_HUB_OFFLINE"] = "1"
    log = out / "server.log"
    print("$", subprocess.list2cmdline(cmd), flush=True)
    t = time.perf_counter()
    with log.open("wb") as stream:
        proc = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, cwd=exe.parent,
                                creationflags=subprocess.CREATE_NO_WINDOW, env=env)
        try:
            while time.perf_counter() - t < 180:
                if proc.poll() is not None:
                    print("Server startup failed:", log.read_text(errors="replace")[-1500:])
                    raise RuntimeError(f"server exited: {proc.returncode}")
                try:
                    health = client.get(url + "/health", timeout=3)
                    if health.ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(.2)
            else:
                raise RuntimeError("server startup timeout")
            check(Path(health.json()["model_path"]) == snapshot, "wrong model loaded")
            info = client.get(url + "/v1/internal/model_info", timeout=10).json()
            print("GET /v1/internal/model_info", info, f"startup_s={time.perf_counter()-t:.3f}")
            text = log.read_text(errors="replace")
            check(f"Creating variant components for: {variant}\n" in text, "wrong registry variant")
            if not before_run and sys.platform == "win32":
                budgets = re.findall(r"Estimated shared memory: ([\d.]+) GiB, threshold: 25 GiB", text)
                check(len(budgets) == int(variant == "flux1-schnell"), "unexpected DD memory check")
                keys = re.findall(r"fusion_opt_enable_shared_const_buffers=1 onnx_custom_ops_const_key=(.+)", text)
                expected = []
                if budgets and float(budgets[0]) < 25:
                    dd = snapshot / "transformer/dynamic/dd"
                    if not (dd / "replaced.onnx").exists():
                        dd = snapshot / "transformer/dd"
                    expected = [dd.as_posix()]
                check(keys == expected, f"wrong shared constant keys: {keys}, expected {expected}")
            ep = [line for line in text.splitlines() if "Appending RyzenAI EP" in line]
            dit = name in DML_T5_MODELS or name == "flux2-klein-4b"
            for comp in ("transformer" if dit else "unet", "vae_decoder"):
                check(any(f"/{comp}/" in line for line in ep), "missing RyzenAI EP: " + comp)
            print("Registry:", variant, "RyzenAI EP:", *ep, sep="\n")
            for line in text.splitlines():
                if any(key in line for key in ("Loading text_encoder", "T5 tokenizer", "Scheduler class:", "INT4 T5")):
                    print(line)
            direct_t5 = name in DML_T5_MODELS and not before_run
            if direct_t5:
                check("text_encoder_3_int4/model.onnx" in text.replace("\\", "/")
                      and re.search(r"T5 tokenizer: .* vocab=[1-9]\d+ eos=1 pad=0", text)
                      and re.search(r"INT4 T5 DmlExecutionProvider MatMulNBits=[1-9]\d*", text),
                      "missing original INT4 T5, DML projections or SentencePiece vocabulary")
            images = []
            t5_signatures = {}
            previous = context_counts(proc.pid, out / "before.txt")
            cases = list(zip(("a", "b"), PROMPTS))
            if direct_t5:
                cases.append(("repeat-a", PROMPTS[0]))
            for label, prompt in cases:
                tag = json.dumps({"steps": steps, "cfg_scale": cfg, "seed": SEED})
                payload = {"model": repo, "size": f"{width}x{width}", "n": 1,
                           "prompt": f"{prompt} <sd_cpp_extra_args>{tag}</sd_cpp_extra_args>",
                           "response_format": "b64_json"}
                print("POST", url + "/v1/images/generations", json.dumps(payload), flush=True)
                start = time.perf_counter()
                try:
                    response = client.post(url + "/v1/images/generations", json=payload, timeout=360)
                except requests.RequestException:
                    print("Server request failed:", log.read_text(errors="replace")[-1200:])
                    raise
                seconds = time.perf_counter() - start
                print(f"HTTP {response.status_code} latency_s={seconds:.3f}", flush=True)
                if not response.ok:
                    print(response.text[:500], log.read_text(errors="replace")[-1200:])
                response.raise_for_status()
                result = response.json()
                raw = base64.b64decode(result["data"][0]["b64_json"], validate=True)
                with Image.open(io.BytesIO(raw)) as im:
                    check(im.format == "PNG" and im.size == (width, width), "unexpected image format/size")
                    im.verify()
                image = Image.open(io.BytesIO(raw)).convert("RGB")
                check(max(ImageStat.Stat(image).stddev) > 5, "near-blank image")
                dest = out / (label + ".png")
                dest.write_bytes(raw)
                check(dest.read_bytes() == raw, "PNG write failed")
                if label != "repeat-a":
                    images.append(image)
                now = context_counts(proc.pid, out / (label + ".txt"))
                check(previous.keys() <= now.keys(), "NPU context vanished")
                delta = {k: v - previous.get(k, 0) for k, v in now.items()}
                check(sum(v > 0 for v in delta.values()) >= 2 and min(delta.values()) >= 0,
                      f"expected work on two NPU contexts: {delta}")
                previous = now
                text = log.read_text(errors="replace").split("[REQUEST]")[-1]
                check(prompt in text and f"seed: {SEED}\n" in text, "prompt/seed mismatch")
                print(f"{dest.name} PNG {image.size} sha256={hashlib.sha256(raw).hexdigest()}",
                      "XRT completed delta", delta, "errors=0", result["timing"], flush=True)
                if name in DML_T5_MODELS or name == "playground-v25":
                    for line in text.splitlines():
                        if any(key in line for key in ("schedule (", "EDM DPM", "VAE channel", "VAE pre-",
                                                       "T5", "prompt_embeds", "using zeros", "zero embeddings")):
                            print(line)
                    if not before_run:
                        if name == "playground-v25":
                            check("EDM DPM++ 2M midpoint" in text and "VAE channel normalization scale=0.5" in text,
                                  "missing Playground conditioning")
                        else:
                            shift = 1 if name == "flux1-schnell" else 3
                            check(f"FlowMatch schedule (shift={shift}," in text, "wrong FlowMatch shift")
                            if name in SD3_MODELS:
                                check("prompt_embeds: [2, 160, 4096]" in text and "pooled: [2, 2048]" in text,
                                      "unexpected SD3 conditioning shape")
                                check("VAE pre-scaling: scaling_factor=1.5305 shift_factor=0.0609" in text,
                                      "unexpected SD3 VAE normalization")
                            t5_signatures[label] = verify_t5(snapshot, name, prompt, text)
            if direct_t5:
                check(t5_signatures["a"] != t5_signatures["b"], "unchanged T5 output")
                check(t5_signatures["a"] == t5_signatures["repeat-a"], "DML T5 repeat mismatch")
                check((out / "a.png").read_bytes() == (out / "repeat-a.png").read_bytes(),
                      "DML PNG repeat mismatch")
                print("Repeated prompt A: identical DML T5 signature and PNG bytes")
            diff = ImageStat.Stat(ImageChops.difference(*images)).mean
            check(max(diff) > 1, "images not distinct")
            print("Fixed seed", SEED, "A/B mean absolute RGB difference", diff)
            if name == "sdxl-turbo" and reference:
                print("Turbo prior run PNG byte equality:", reference.read_bytes() == (out/"a.png").read_bytes())
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait(timeout=20)
            client.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="New results directory")
    parser.add_argument("--reuse", type=Path, help="Optional read-only HF hub cache")
    parser.add_argument("--reference", type=Path, help="Optional previous Turbo A PNG")
    parser.add_argument("--models", nargs="+", choices=[*MODELS, *sorted(SD3_MODELS)], default=list(MODELS))
    parser.add_argument("--sd3-config", type=Path, help="External SD3/SD3.5 JSON; select entries via --models")
    parser.add_argument("--before-server", type=Path, help="Optional comparison server on the same weights")
    args = parser.parse_args()
    os.environ.update(HF_HUB_DISABLE_XET="1", HF_HUB_DOWNLOAD_TIMEOUT="150",
                      HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DISABLE_TELEMETRY="1")
    if args.sd3_config:
        try:
            MODELS.update(read_sd3_config(args.sd3_config))
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            parser.error(f"invalid --sd3-config: {exc}")
    if not set(args.models) <= MODELS.keys():
        parser.error("sd3 and sd35 require a corresponding entry in --sd3-config")
    if len(set(args.models)) != len(args.models):
        parser.error("select each checkpoint only once")
    root = args.out.resolve()
    exe = args.server.resolve(strict=True)
    root.mkdir(parents=True, exist_ok=False)
    hw = subprocess.check_output(["xrt-smi", "examine"], text=True, timeout=20)
    check(re.search(r"\|\s*NPU\b", hw), "requires an NPU visible to XRT")
    print("$", subprocess.list2cmdline([sys.executable, "-B", "-u", *sys.argv]))
    print("$ xrt-smi examine")
    print("\n".join(x for x in hw.splitlines() if "NPU" in x))
    failed = []
    for name in args.models:
        out = root / name
        out.mkdir()
        repo, revision = MODELS[name][:2]
        try:
            snapshot, owned, size, files = prepare(name, out, args.reuse)
            print("Verified", len(files), "files:", repo, revision, flush=True)
            run_checkpoint(exe, snapshot.resolve(), files, name, out, args.reference,
                           args.before_server.resolve(strict=True) if args.before_server else None)
            if owned:
                before = free(out)
                shutil.rmtree(owned)
                print("Released private cache", owned, repo, f"snapshot_bytes={size}",
                      f"reclaimed_bytes={free(out)-before}", flush=True)
            else:
                print("Retained read-only cache:", snapshot, flush=True)
        except Exception as err:
            failed.append(name)
            detail = str(err).partition("\n")[0][:250] if isinstance(err, RuntimeError) else ""
            print("FAILED", name, type(err).__name__, detail, flush=True)
    print("Failed:", failed, "free_bytes:", free(root), flush=True)
    return int(bool(failed))


if __name__ == "__main__":
    sys.exit(main())
