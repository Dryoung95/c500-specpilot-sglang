import json
import random
import sys
import time
from pathlib import Path

import requests

root = Path(__file__).resolve().parent.parent
baseline = root / "c500-c1-iteration-04/norm-native-reduction/results.jsonl"
tasks = {r["id"]:r for r in map(json.loads, baseline.open())}
ids = ["mmlu/all/test/1","mmlu/all/test/8","mmlu/all/test/10","gsm8k/main/2",
       "gsm8k/main/12","gsm8k/main/16","HumanEval/2","HumanEval/5","HumanEval/7"]


def request(session, prompt, length):
    start = time.monotonic()
    response = session.post("http://127.0.0.1:30103/generate", json={
        "input_ids":prompt, "sampling_params":{
            "temperature":0, "top_k":1, "ignore_eos":True, "max_new_tokens":length,
        }}, timeout=180)
    response.raise_for_status()
    result = response.json()
    assert len(result["output_ids"]) == length
    return dict(elapsed_s=time.monotonic()-start, output_ids=result["output_ids"],
                rounds=result["meta_info"]["spec_verify_ct"],
                accepted=result["meta_info"]["spec_accepted_drafts"])


with requests.Session() as session, (Path(sys.argv[1])/"screen.jsonl").open("x") as out:
    rng = random.Random(10102)
    request(session, [rng.randrange(1000,20000) for _ in range(512)], 128)
    for task in ids:
        record = tasks[task]
        for offset in (0,128):
            prompt = record["input_ids"] + record["output_ids"][:offset]
            result = dict(id=task, offset=offset, **request(session,prompt,128))
            print(json.dumps(result), file=out, flush=True)
            print(task, offset, result["rounds"], round(result["elapsed_s"],3), flush=True)
