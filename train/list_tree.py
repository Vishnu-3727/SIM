import json, sys
from huggingface_hub import HfApi
api = HfApi()
for rid in ("rocochallenge2025/ecm2027_sim_data", "sgeaichallenge/ecm2027_sim_data"):
    try:
        files = [(f.path, f.size) for f in api.list_repo_tree(rid, repo_type="dataset", recursive=True) if hasattr(f, "size") and f.size is not None]
        print("repo ok:", rid, len(files), "files"); json.dump(files, open(sys.argv[1], "w")); break
    except Exception as e:
        print("repo FAIL:", rid, type(e).__name__, str(e)[:120])
