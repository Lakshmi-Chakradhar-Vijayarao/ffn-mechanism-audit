"""Merge the two shard score files of one detector (Amendment 1 item 4).
python3 merge_shards.py <out.json> <shardA.json> <shardB.json>"""
import json, sys
out, a, b = sys.argv[1], json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
assert a["meta"]["detector"] == b["meta"]["detector"]
ka, kb = set(a["scores"]), set(b["scores"]); assert not (ka & kb), "shards overlap"
meta = dict(a["meta"]); meta["shards"] = [a["meta"], b["meta"]]; meta["n_rows"] = len(ka | kb)
meta["n_truncated"] = a["meta"]["n_truncated"] + b["meta"]["n_truncated"]
meta["truncated_by_subset"] = {**a["meta"]["truncated_by_subset"], **b["meta"]["truncated_by_subset"]}
meta["n_score_errors"] = a["meta"]["n_score_errors"] + b["meta"]["n_score_errors"]
assert meta["n_rows"] == 11802, meta["n_rows"]
json.dump({"meta": meta, "scores": {**a["scores"], **b["scores"]}}, open(out, "w"))
print("merged", meta["detector"], meta["n_rows"], "rows; truncated", meta["n_truncated"], "; errors", meta["n_score_errors"])
