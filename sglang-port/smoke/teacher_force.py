import json
import urllib.request
from pathlib import Path
from tokenizers import Tokenizer

root = Path("/data/specpilot-c500-logs")
def load_output(mode):
    log = root / f"{mode}-smoke.log"
    return next(json.loads(line) for line in log.read_text().splitlines() if line.startswith("{"))
baseline = load_output("ar")
ar_ids = baseline["result"]["output_ids"]
tok = Tokenizer.from_file("/data/specpilot-data/shared/models/Qwen3.8-27B/tokenizer.json")
prompt_ids = tok.encode(baseline["request"]["text"]).ids
assert len(prompt_ids) == baseline["result"]["meta_info"]["prompt_tokens"]

with urllib.request.urlopen("http://127.0.0.1:30000/server_info", timeout=10) as response:
    server_info = json.load(response)
verify_width = server_info.get("speculative_num_draft_tokens")
with_logprobs = verify_width != 32

for mode in ("stock", "final"):
    ids = load_output(mode)["result"]["output_ids"]
    difference = next(((i, a, b) for i, (a, b) in enumerate(zip(ar_ids, ids)) if a != b), None)
    if difference is None:
        continue
    pos, ar_token, other_token = difference
    body = {"input_ids": prompt_ids + ar_ids[:pos], "return_logprob": with_logprobs, "top_logprobs_num": 5 if with_logprobs else 0,
            "sampling_params": {"temperature": 0, "max_new_tokens": 1, "ignore_eos": True}}
    req = urllib.request.Request("http://127.0.0.1:30000/generate",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        result = json.load(response)
    print(json.dumps(dict(compare_to=mode, verify_width=verify_width, first_position=pos + 1, ar_token=ar_token, other_token=other_token,
                          request=body, result=result), ensure_ascii=False), flush=True)
