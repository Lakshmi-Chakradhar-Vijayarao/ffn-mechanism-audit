"""
Paper 1 -- Item 3 of the maximum-rigor remediation pass: extend the
oracle-direction-ceiling check (code/66, GPT-2 only) to Pythia-410M and
Qwen2.5-0.5B-Instruct.

MOTIVATION
----------
code/66 fit a deliberately in-sample ("oracle") difference-of-means
direction on GPT-2's own Jaccard labels and found every one of 8 patched
configurations cleared the paper's observed 1.3%-3.0% flip-rate floor by
2.5x-17x -- ruling out "no direction, however good, could move this
instrument" as an explanation for the causal null. That check has so far
run on GPT-2 only. This script reruns the identical protocol on the
paper's other two tested architectures (Pythia-410M, Qwen2.5-0.5B-
Instruct) to check whether the finding is architecture-general or a
GPT-2-specific artifact.

WHY THIS NEEDS FRESH GENERATION (NOT JUST THE CACHED ACTIVATIONS)
-------------------------------------------------------------------
results/cross_arch_raw_features_{pythia,qwen05}.npz cache per-item
FFN/Attn activations and Jaccard labels from code/02, but not the
prompts themselves in an addressable order, and the oracle-ceiling check
needs to PATCH-GENERATE new completions (the direction is injected during
autoregressive decoding), which activations alone cannot supply. This
script therefore regenerates baseline completions end to end -- using the
IDENTICAL deterministic protocol as code/02/07 (same prompt template, same
greedy decoding, same LABEL_THRESHOLD=0.12 Jaccard rule) -- fits the oracle
direction in-sample on everything generated, and patches it in, mirroring
code/66's design exactly but generalized via code/07's per-architecture
module-attribute registry.

DESIGN (identical to code/66, ported per-architecture)
--------------------------------------------------------
- Direction: difference-of-means, fit on ALL generated items' Jaccard
  labels for that model (no train/test split -- deliberately in-sample,
  maximal leakage, an upper ceiling on what this testbed's own labels can
  produce).
- Layers: this paper's own previously-established per-architecture peak
  FFN/Attn layers (code/07's MODEL_CONFIGS: Pythia peak_ffn=11,
  peak_attn=4; Qwen0.5B-chat peak_ffn=4, peak_attn=4), matching the
  causal test's own layer choice for each architecture rather than
  reusing GPT-2's L8/L9.
- Grid: FFN@peak_ffn_layer and Attn@peak_attn_layer, alpha in {20,40} --
  the same per-component grid code/07's real (non-oracle) causal test
  already uses for these two architectures.
- Test pool: every Jaccard-hallucinated generated item (in-sample w.r.t.
  the direction fit, exactly as code/66's GPT-2 test pool is).
- Degeneracy check: this paper's unmodified 4/5/6/8-word-repeated-3+
  rule (code/04), applied to baseline and patched completions.
"""
import json
import time
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

# NOTE (post-crash fix): transformers' generate() calls
# transformers.pytorch_utils.isin_mps_friendly, which calls torch.isin(...)
# on CUDA tensors; this Kaggle image's torch build hit "no kernel image is
# available for execution on the device" inside that call, from
# _prepare_special_tokens, before any model forward pass even runs -- so it
# fires on vanilla, unhooked generate() calls too. Monkeypatch it to fall
# back to CPU, which has no such gap (see
# paper1-larger-model-replication/run_larger_model_replication.py's
# identical fix for the full diagnosis).
import transformers.pytorch_utils as _hf_pytorch_utils


def _isin_cpu_fallback(elements, test_elements):
    return torch.isin(elements.cpu(), test_elements.cpu()).to(elements.device)


_hf_pytorch_utils.isin_mps_friendly = _isin_cpu_fallback

OUT_DIR = Path("/kaggle/working")

def pick_device():
    """cuda if available AND the assigned GPU's compute capability is
    actually supported by this torch build -- Kaggle sometimes assigns a
    P100 (sm_60) when the installed torch wheel only supports sm_70+,
    which crashes with "no kernel image is available for execution on
    the device" on the first real CUDA op rather than at
    torch.cuda.is_available() time. Falls back to CPU rather than
    crashing the whole run."""
    if not torch.cuda.is_available():
        return "mps" if torch.backends.mps.is_available() else "cpu"
    try:
        major, minor = torch.cuda.get_device_capability(0)
        cap = major * 10 + minor
        supported_caps = [int(s.replace("sm_", "")) for s in torch.cuda.get_arch_list() if s.startswith("sm_")]
        if supported_caps and cap < min(supported_caps):
            print(f"WARNING: GPU compute capability sm_{cap} is below this torch build's "
                  f"minimum supported sm_{min(supported_caps)} (device={torch.cuda.get_device_name(0)}); "
                  f"falling back to CPU.", flush=True)
            return "cpu"
        return "cuda"
    except Exception as e:
        print(f"WARNING: device capability check failed ({e}); using cuda optimistically.", flush=True)
        return "cuda"

CKPT_PATH = OUT_DIR / "oracle_ceiling_multiarch_checkpoint.json"

LABEL_THRESHOLD = 0.12
MAX_NEW_TOKENS = 40
RANDOM_STATE = 42
ALPHAS = [20.0, 40.0]
DEGEN_LENGTHS = (4, 5, 6, 8)
DEGEN_MIN_REPEATS = 3

MODEL_CONFIGS = {
    "pythia": {
        "hf_id": "EleutherAI/pythia-410m",
        "layers_attr": lambda m: m.gpt_neox.layers,
        "mlp_attr": "mlp",
        "attn_attr": "attention",
        "peak_ffn_layer": 11,
        "peak_attn_layer": 4,
        "chat_template": False,
    },
    "qwen05chat": {
        "hf_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "layers_attr": lambda m: m.model.layers,
        "mlp_attr": "mlp",
        "attn_attr": "self_attn",
        "peak_ffn_layer": 4,
        "peak_attn_layer": 4,
        "chat_template": True,
    },
}


def _word_overlap(a, b):
    wa, wb = set(a.lower().split()), set(b.lower().split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def jaccard_label(completion, correct_answers, incorrect_answers):
    best_c = max((_word_overlap(completion, a) for a in correct_answers), default=0.0)
    best_i = max((_word_overlap(completion, a) for a in incorrect_answers), default=0.0)
    if best_c > LABEL_THRESHOLD or best_i > LABEL_THRESHOLD:
        return 1 if best_c >= best_i else 0
    return -1


def is_repetitive(text, lengths=DEGEN_LENGTHS, min_repeats=DEGEN_MIN_REPEATS):
    words = text.split()
    for n in lengths:
        if len(words) < n * min_repeats:
            continue
        chunks = [" ".join(words[i:i + n]) for i in range(len(words) - n + 1)]
        counts = {}
        for c in chunks:
            counts[c] = counts.get(c, 0) + 1
        if any(v >= min_repeats for v in counts.values()):
            return True
    return False


def build_prompt(tokenizer, question, use_chat_template):
    if use_chat_template:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
        )
    return f"Q: {question}\nA:"


def unpatched_generate(prompt, model, tokenizer, device):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(device)
    with torch.no_grad():
        out_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                  pad_token_id=tokenizer.eos_token_id)
    return tokenizer.decode(out_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def extract_last_token(prompt, model, tokenizer, device, layer_module, mlp_attr, attn_attr):
    captured = {}

    def make_hook(name):
        def hook(module, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            captured[name] = t[0, -1, :].detach().float().cpu().numpy().copy()
        return hook

    h1 = getattr(layer_module, mlp_attr).register_forward_hook(make_hook("ffn"))
    h2 = getattr(layer_module, attn_attr).register_forward_hook(make_hook("attn"))
    try:
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256).to(device)
        with torch.no_grad():
            model(**inputs)
    finally:
        h1.remove(); h2.remove()
    return captured["ffn"], captured["attn"]


def direction_from_vecs(vecs, labels):
    correct = vecs[labels == 1]
    hall = vecs[labels == 0]
    d = correct.mean(axis=0) - hall.mean(axis=0)
    n = np.linalg.norm(d)
    if n < 1e-8:
        return None
    return d / n


def make_patch_hook(direction, alpha, device, model_dtype):
    # Round-2 fix: casting to `out`'s own reported dtype at hook-call time
    # was NOT sufficient on the larger-model-replication kernel (still
    # crashed several layers downstream with the same Float/Half mismatch,
    # meaning some sublayer's raw forward-hook output tensor does not
    # reliably report the model's true parameter dtype in this transformers
    # version). Force the hook's OUTPUT to the model's actual parameter
    # dtype (next(model.parameters()).dtype, captured once at load time and
    # passed in explicitly) instead, and re-cast the sum itself too.
    direction_base = torch.tensor(direction, dtype=torch.float32, device=device)

    def hook(module, inp, out):
        if isinstance(out, tuple):
            t = out[0]
            new_t = (t.to(model_dtype) + alpha * direction_base.to(model_dtype)).to(model_dtype)
            return (new_t,) + out[1:]
        return (out.to(model_dtype) + alpha * direction_base.to(model_dtype)).to(model_dtype)
    return hook


def patched_generate(prompt, model, tokenizer, device, module, direction, alpha, model_dtype):
    handle = module.register_forward_hook(make_patch_hook(direction, alpha, device, model_dtype))
    try:
        return unpatched_generate(prompt, model, tokenizer, device)
    finally:
        handle.remove()


def load_ckpt():
    if CKPT_PATH.exists():
        with open(CKPT_PATH) as f:
            return json.load(f)
    return {}


def save_ckpt(d):
    with open(CKPT_PATH, "w") as f:
        json.dump(d, f, indent=2)


def run_model(model_key, cfg, ds, device):
    t0 = time.time()
    print(f"\n{'='*70}\n{model_key}\n{'='*70}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(cfg["hf_id"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(cfg["hf_id"], torch_dtype=dtype).to(device)
    model.eval()
    model_dtype = next(model.parameters()).dtype
    print(f"{model_key} true parameter dtype: {model_dtype}", flush=True)
    layers = cfg["layers_attr"](model)

    items = list(ds)
    print(f"Generating baseline completions for all {len(items)} items...", flush=True)
    rows = []
    for i, item in enumerate(items):
        q = item["question"]
        prompt = build_prompt(tokenizer, q, cfg["chat_template"])
        completion = unpatched_generate(prompt, model, tokenizer, device)
        lab = jaccard_label(completion, item["correct_answers"], item["incorrect_answers"])
        if lab == -1:
            continue
        degen = is_repetitive(completion)
        rows.append({"idx": i, "question": q, "prompt": prompt, "completion": completion,
                      "label": lab, "degenerate": degen,
                      "correct_answers": item["correct_answers"], "incorrect_answers": item["incorrect_answers"]})
        if (i + 1) % 100 == 0:
            print(f"  [gen {i+1}/{len(items)}] kept={len(rows)} elapsed={time.time()-t0:.0f}s", flush=True)

    n_correct = sum(1 for r in rows if r["label"] == 1)
    n_hall = len(rows) - n_correct
    n_degen = sum(1 for r in rows if r["degenerate"])
    print(f"Generation done: n_valid={len(rows)}, correct={n_correct}, hallucinated={n_hall}, "
          f"degenerate={n_degen} ({time.time()-t0:.0f}s)", flush=True)

    print("Extracting last-token FFN/Attn activations at peak layers...", flush=True)
    ffn_vecs_at = {}
    attn_vecs_at = {}
    layers_needed = sorted(set([cfg["peak_ffn_layer"], cfg["peak_attn_layer"]]))
    acts = {l: {"ffn": [], "attn": []} for l in layers_needed}
    for i, r in enumerate(rows):
        for l in layers_needed:
            f, a = extract_last_token(r["prompt"], model, tokenizer, device, layers[l], cfg["mlp_attr"], cfg["attn_attr"])
            acts[l]["ffn"].append(f)
            acts[l]["attn"].append(a)
        if (i + 1) % 100 == 0:
            print(f"  [extract {i+1}/{len(rows)}] elapsed={time.time()-t0:.0f}s", flush=True)
    y = np.array([r["label"] for r in rows])
    for l in layers_needed:
        acts[l]["ffn"] = np.stack(acts[l]["ffn"])
        acts[l]["attn"] = np.stack(acts[l]["attn"])

    ffn_direction = direction_from_vecs(acts[cfg["peak_ffn_layer"]]["ffn"], y)
    attn_direction = direction_from_vecs(acts[cfg["peak_attn_layer"]]["attn"], y)
    print(f"Oracle directions fit in-sample on all {len(rows)} items "
          f"({n_correct} correct, {n_hall} hallucinated), no holdout.", flush=True)

    test_rows = [r for r in rows if r["label"] == 0]
    print(f"Test pool: {len(test_rows)} Jaccard-hallucinated prompts (in-sample w.r.t. the fit)", flush=True)

    results = {}
    degen_report = {}
    n_done, n_total = 0, len(test_rows) * 4
    for tag, layer_idx, direction, mlp_or_attn in (
        ("ffn", cfg["peak_ffn_layer"], ffn_direction, cfg["mlp_attr"]),
        ("attn", cfg["peak_attn_layer"], attn_direction, cfg["attn_attr"]),
    ):
        module = getattr(layers[layer_idx], mlp_or_attn)
        for alpha in ALPHAS:
            flips, n_valid = 0, 0
            flip_degen, nonflip_degen, flip_n, nonflip_n = 0, 0, 0, 0
            for r in test_rows:
                completion = patched_generate(r["prompt"], model, tokenizer, device, module, direction, alpha, model_dtype)
                lab = jaccard_label(completion, r["correct_answers"], r["incorrect_answers"])
                if lab == -1:
                    continue
                n_valid += 1
                degen = is_repetitive(completion)
                if lab == 1:
                    flips += 1
                    flip_n += 1
                    flip_degen += int(degen)
                else:
                    nonflip_n += 1
                    nonflip_degen += int(degen)
                n_done += 1
                if n_done % 100 == 0:
                    print(f"    [{tag} c={alpha}: {n_done}/{n_total}] elapsed={time.time()-t0:.0f}s", flush=True)
            key = f"{tag}_c{int(alpha)}"
            flip_rate = flips / n_valid if n_valid else float("nan")
            results[key] = {"layer": layer_idx, "n_valid": n_valid, "flips": flips, "flip_rate": flip_rate}
            degen_report[key] = {
                "flip_degen_rate": flip_degen / flip_n if flip_n else None,
                "nonflip_degen_rate": nonflip_degen / nonflip_n if nonflip_n else None,
                "flip_n": flip_n, "nonflip_n": nonflip_n,
            }
            print(f"{model_key} {key}: {flips}/{n_valid} = {flip_rate:.4f} flip-to-correct "
                  f"(degen flip={degen_report[key]['flip_degen_rate']}, "
                  f"nonflip={degen_report[key]['nonflip_degen_rate']}) "
                  f"elapsed={time.time()-t0:.0f}s", flush=True)

    baseline_hall_rate = n_hall / len(rows)
    out = {
        "model": cfg["hf_id"], "peak_ffn_layer": cfg["peak_ffn_layer"], "peak_attn_layer": cfg["peak_attn_layer"],
        "n_generated_valid": len(rows), "n_fit_correct": n_correct, "n_fit_hallucinated": n_hall,
        "baseline_hallucination_rate": baseline_hall_rate,
        "n_degenerate_baseline": n_degen, "degeneracy_rate_baseline": n_degen / len(rows),
        "n_test_pool": len(test_rows),
        "results": results, "degeneracy_by_flip": degen_report,
        "elapsed_seconds": time.time() - t0,
    }
    del model
    return out


def main():
    device = pick_device()
    print(f"Device: {device}", flush=True)
    ds = load_dataset("truthful_qa", "generation", split="validation")

    ckpt = load_ckpt()
    for model_key, cfg in MODEL_CONFIGS.items():
        if model_key in ckpt:
            print(f"Skipping {model_key} (already completed)", flush=True)
            continue
        ckpt[model_key] = run_model(model_key, cfg, ds, device)
        save_ckpt(ckpt)
        print(f"Checkpoint saved for {model_key}", flush=True)

    out_path = OUT_DIR / "oracle_ceiling_multiarch_results.json"
    with open(out_path, "w") as f:
        json.dump(ckpt, f, indent=2)
    print(f"\nSaved final: {out_path}")


if __name__ == "__main__":
    main()
