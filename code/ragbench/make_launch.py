"""Build the four Kaggle launch copies (Amendment 1 item 4): I1 inputs embedded, fixed shard subsets."""
import json, pathlib
H = pathlib.Path(__file__).resolve().parent
SH = {"a": ["finqa", "cuad", "covidqa", "delucionqa", "emanual", "hotpotqa"],
      "b": ["pubmedqa", "tatqa", "techqa", "hagrid", "msmarco", "expertqa"]}
OWN = {"lettucedetect": "<kaggle-username>", "hhem": "<kaggle-username>"}
for det in ("lettucedetect", "hhem"):
    src = (H / f"kernel_{det}/score.py").read_text()
    i1 = (H / f"kernel_{det}/i1_inputs.json").read_text()
    old_i1 = 'json.load(open(HERE / "i1_inputs.json"))'; assert src.count(old_i1) == 1
    old_subs = 'subs = ["covidqa"] if args.dry else SUBS'; assert src.count(old_subs) == 1
    old_suf = 'suf = "_dry" if args.dry else ""'; assert src.count(old_suf) == 1
    for sh, subs in SH.items():
        t = src.replace(old_i1, "json.loads(I1_JSON)")
        t = t.replace(old_subs, f'subs = ["covidqa"] if args.dry else [s for s in SUBS if s in {subs!r}]')
        t = t.replace(old_suf, f'suf = ("_dry" if args.dry else "") + "_shard{sh}"')
        t = t.replace("\ndef main():", f"\nI1_JSON = {i1!r}\nSHARD = {sh!r}\n\ndef main():", 1)
        d = H / "launch" / f"{det}_{sh}"; d.mkdir(parents=True, exist_ok=True)
        (d / "score.py").write_text(t)
        kid = f"{OWN[det]}/ragbench-sb-{det}-{sh}"
        json.dump({"id": kid, "title": f"ragbench-sb-{det}-{sh}", "code_file": "score.py", "language": "python",
                   "kernel_type": "script", "is_private": "true", "enable_gpu": "true", "enable_tpu": "false",
                   "enable_internet": "true", "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
                   "model_sources": []}, open(d / "kernel-metadata.json", "w"), indent=1)
        print(kid, len(t))
