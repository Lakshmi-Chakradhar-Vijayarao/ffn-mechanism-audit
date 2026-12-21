# Shared setup for the extension kernels: pinned downloads + SHA-256 checks. No model code here.
import hashlib, json, os, subprocess, sys
LLAMA_REPO, LLAMA_REV = "NousResearch/Llama-2-7b-chat-hf", "351844e75ed0bcbbe3f10671b3c808d2b83894ee"
META_SHA = {  # SHA-256 that meta-llama/Llama-2-7b-chat-hf lists (from the 13B gate bundle, meta_sha256.json)
    "model-00001-of-00002.safetensors": "66dec18c9f1705b9387d62f8485f4e7d871ca388718786737ed3c72dbfaac9fb",
    "model-00002-of-00002.safetensors": "0fd6895090da1b2ccffdb93964847709a3b31e6b69fe7dc5a480dce37c811b1d",
    "tokenizer.model": "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347"}
# Meta's Llama-2 chat template (the NousResearch mirror ships no chat_template).
LLAMA2_CHAT_TEMPLATE = "{% if messages[0]['role'] == 'system' %}{% set loop_messages = messages[1:] %}{% set system_message = messages[0]['content'] %}{% else %}{% set loop_messages = messages %}{% set system_message = false %}{% endif %}{% for message in loop_messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if loop.index0 == 0 and system_message != false %}{% set content = '<<SYS>>\\n' + system_message + '\\n<</SYS>>\\n\\n' + message['content'] %}{% else %}{% set content = message['content'] %}{% endif %}{% if message['role'] == 'user' %}{{ bos_token + '[INST] ' + content.strip() + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ ' '  + content.strip() + ' ' + eos_token }}{% endif %}{% endfor %}"
RAGTRUTH_COMMIT = "c103204b9ce28d6bbad859304bf30de72b8ed8fe"
RAGTRUTH_SHA = {"dataset/response.jsonl": "e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073",
                "dataset/source_info.jsonl": "0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b"}

def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()

def check_gpus(n=2):
    import torch
    caps = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
    print("python", sys.version.split()[0], "torch", torch.__version__, "gpus", caps, flush=True)
    if len(caps) < n or min(caps) < (7, 0):
        print("WRONG ACCELERATOR: need %d GPUs of T4 class or newer; stopping" % n, flush=True); sys.exit(3)

def get_llama(root="/kaggle/tmp/llama"):
    from huggingface_hub import snapshot_download
    p = snapshot_download(LLAMA_REPO, revision=LLAMA_REV, local_dir=root,
        allow_patterns=["*.safetensors", "model.safetensors.index.json", "config.json", "generation_config.json",
                        "tokenizer.model", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json"])
    for f, h in META_SHA.items():
        got = sha256(os.path.join(p, f))
        if got != h: print("SHA MISMATCH", f, got, flush=True); sys.exit(4)
    print("llama weights + tokenizer.model: SHA-256 match Meta's", flush=True)
    return p

def get_ragtruth(root="/kaggle/tmp/RAGTruth"):
    if not os.path.exists(root):
        subprocess.run(["git", "clone", "-q", "https://github.com/ParticleMedia/RAGTruth.git", root], check=True)
        subprocess.run(["git", "-C", root, "checkout", "-q", RAGTRUTH_COMMIT], check=True)
    for f, h in RAGTRUTH_SHA.items():
        if sha256(os.path.join(root, f)) != h: print("RAGTRUTH SHA MISMATCH", f, flush=True); sys.exit(5)
    rd = lambda f: [json.loads(l) for l in open(os.path.join(root, "dataset", f))]
    return rd("response.jsonl"), rd("source_info.jsonl")

def load_tokenizer(path):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path)
    tok.chat_template = LLAMA2_CHAT_TEMPLATE
    return tok
