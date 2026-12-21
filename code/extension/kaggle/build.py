import json, os, sys
H = os.path.dirname(os.path.abspath(__file__))
def build(name, owner, body, gpu=True):
    d = os.path.join(H, "push", name); os.makedirs(d, exist_ok=True)
    src = open(os.path.join(H, "common.py")).read() + "\n" + open(os.path.join(H, body)).read()
    open(os.path.join(d, "run.py"), "w").write(src)
    json.dump({"id": f"{owner}/{name}", "title": name, "code_file": "run.py", "language": "python",
               "kernel_type": "script", "is_private": True, "enable_gpu": gpu, "enable_tpu": False,
               "enable_internet": True, "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
               "model_sources": []}, open(os.path.join(d, "kernel-metadata.json"), "w"), indent=1)
    print("built", d)
if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2], sys.argv[3])
