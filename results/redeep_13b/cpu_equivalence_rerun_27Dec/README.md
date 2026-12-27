> Paper D v2 reports these re-run values (0/60 head mismatches; PKS bit-identical with eager attention, max relative difference 1.62e-6 with SDPA). Outputs only: the scratch scripts named below were not kept.

# CPU equivalence re-run, 27 Dec 2026

Purpose: make Paper D appendix claim (0/54 head mismatches, PKS rel. diff < 1.1e-6) traceable. Original 15 Dec output was not saved.

Setup (scratch work dir, not kept): Python 3.12, CPU torch; ReDeEP repo github.com/Jeryi-Sun/ReDEeP-ICLR commit 4d081915b8fb4430fda65c411da61540cc73cc57 (forked transformers 4.42.0.dev0 via sys.path, own venv); new_run.py in a second venv with transformers 4.46.3 (see versions.txt). Tokenizer files from NousResearch/Llama-2-7b-chat-hf (tokenizer only, no weights). Data: ReDeEP's Google Drive dataset zip (response_spans.jsonl, source_info_spans.jsonl). Tiny random Llama: 4 layers, hidden 64, 4 heads, seed 0, created by ref_run.py. Knowledge layers start=0, number=4 (all 4 layers; the 7B/13B values 0-32 / 8-40 are not applicable to a 4-layer model). copy_heads hard-coded in scripts (6 heads).

Inputs: 5 llama-2-7b-chat test responses, ids 16149, 16155, 16689, 13917, 16359 (the 5 shortest by prompt+response length among those with >=2 response spans). 10 response spans total. The original 15 Dec selection is unknown, so the cell count is 60 here rather than 54.

Commands (W = work dir):
  venv_ref/bin/python -I ref_run.py W/redeep W 0 4 ref.json
  venv_new/bin/python -I new_run.py W 0 4 eager new_eager.json   (and sdpa -> new_sdpa.json)
  venv_new/bin/python -I compare.py ref.json new_eager.json   (and new_sdpa.json)

Results:
- eager: spans True, labels True, key order True, head cells mismatched 0/60, max rel diff PKS 0.00e+00 (bit-identical)
- sdpa:  spans True, labels True, key order True, head cells mismatched 0/60, max rel diff PKS 1.62e-06

Caveats: the head-cell comparison uses a stand-in similarity function (sim) of text lengths, so it tests span selection / argmax-over-prompt-spans, not BGE. The paper's 1.1e-6 is consistent in magnitude with the sdpa mode (paper says model forward uses SDPA), but the original run's mode and inputs cannot be recovered.

Files: ref.json, new_eager.json, new_sdpa.json, *_stdout.txt, compare_*.txt, versions.txt, input_resp.json, input_src.json.

sha256:
016bd072e6234bccb51b5e17adba66b590f6b5a782b03f306211da4224d3b3e0  input_resp.json
1fa449943cb9dc9f5e8dc0279116e790d4d9dd300a21c1fe4f489f00c4a78873  input_src.json
ec62a42ffc33d11fd75a933267081a0bec25ceed6146282e4531a9531f0d329d  new_eager.json
97ea14cfabdda63ad74cd89ab6863d2bfd70f96fb0839c71bfeb544203c7fdcc  new_sdpa.json
ec62a42ffc33d11fd75a933267081a0bec25ceed6146282e4531a9531f0d329d  ref.json
df536a5333e206253b958cf8c507d9a67b27f4fd9b1e3632c46b94adf6f7a3f6  compare_eager.txt
b11ad647b5029656bbc699cae0dff9d7c1b9ece241b053abf669ed90d02054d0  compare_sdpa.txt
49098289e0c166a657ea59be2c8418df31f8a259fe0f0f03bb185beca0aecf91  new_eager_stdout.txt
48a80c276aaa1a7e2745cd6bb34e90e79632a4e6c800524b342920774c3c6985  new_sdpa_stdout.txt
d44223d2e1524a402600559a5288153ae94620b38775b6bb7518b082a5d3edc7  ref_stdout.txt
547348506d42e8c35d1b634fe8aec46eb0a682898ed0e0a4a926b1e2963b6279  versions.txt
