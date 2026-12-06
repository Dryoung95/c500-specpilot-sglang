import gzip
import json
import os
import re
import time
from pathlib import Path

import requests
from transformers import AutoTokenizer

work = Path(__file__).parent
manifest = work / "manifest.json"
if not manifest.exists():
    import pyarrow.parquet as pq

    table = pq.ParquetFile(work / "mmlu-hf-mirror.com.parquet")
    mmlu = next(table.iter_batches(batch_size=100)).to_pylist()
    gsm = (work / "gsm8k.jsonl").read_text().splitlines()[:100]
    with gzip.open(work / "humaneval.jsonl.gz", "rt") as handle:
        code = [json.loads(next(handle)) for _ in range(30)]
    items = []
    for i, row in enumerate(mmlu):
        choices = "\n".join(f"{letter}. {choice}" for letter, choice in zip("ABCD", row["choices"]))
        items.append(dict(id=f"mmlu/all/test/{i}", prompt=f"{row['question']}\n{choices}\nGive your final choice as \\boxed{{A}}, \\boxed{{B}}, \\boxed{{C}}, or \\boxed{{D}}.", answer="ABCD"[row["answer"]]))
    for i, line in enumerate(gsm):
        row = json.loads(line)
        items.append(dict(id=f"gsm8k/main/{i}", prompt=row["question"]+"\nGive your final numerical answer in \\boxed{}.", answer=row["answer"].rsplit("####",1)[1].strip()))
    for row in code:
        items.append(dict(id=row["task_id"], prompt="Complete the Python function below. Return the complete function in a Python code block.\n\n"+row["prompt"], test=row["test"], entry_point=row["entry_point"]))
    assert len(items) == 230
    manifest.write_text(json.dumps(items,ensure_ascii=False,indent=2)+"\n")

items = json.loads(manifest.read_text())
model_path = os.environ.get("SPECPILOT_QUALITY_MODEL", "/data/specpilot-data/shared/models/Qwen3.8-27B")
tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
output = work / "results.jsonl"
done = {json.loads(line)["id"] for line in output.read_text().splitlines()} if output.exists() else set()
with requests.Session() as session, output.open("a") as handle:
    for item in items:
        if item["id"] in done:
            continue
        ids = tokenizer.apply_chat_template([dict(role="user",content=item["prompt"])],add_generation_prompt=True,tokenize=True)
        start = time.monotonic()
        response = session.post("http://127.0.0.1:30103/generate",json=dict(input_ids=ids,sampling_params=dict(temperature=0,top_k=1,max_new_tokens=2048)),timeout=240)
        response.raise_for_status()
        result = response.json()
        text = result["text"].rsplit("</think>",1)[-1]
        boxed = re.findall(r"\\boxed\{([^{}]*)\}",text)
        answer = boxed[-1].strip() if boxed else None
        expected = item.get("answer")
        correct = None
        if expected is not None:
            correct = answer is not None and answer.strip().replace(",","") == expected.replace(",","")
        record = dict(id=item["id"],elapsed_s=time.monotonic()-start,input_ids=ids,prediction=answer,correct=correct,**result)
        handle.write(json.dumps(record,ensure_ascii=False)+"\n")
        handle.flush()
        print(item["id"],len(result["output_ids"]),correct,round(record["elapsed_s"],2),flush=True)
