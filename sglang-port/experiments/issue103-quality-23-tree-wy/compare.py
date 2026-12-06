import json
from collections import defaultdict
from pathlib import Path

root = Path(__file__).parent
base = root.parent / 'issue103-quality-23'
assert (root / 'manifest.json').read_bytes() == (base / 'manifest.json').read_bytes()
items = [item['id'] for item in json.loads((root / 'manifest.json').read_text())]

def read(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r['id'] for r in rows] == items
    return rows

groups = defaultdict(list)
for a, b in zip(read(base / 'results.jsonl'), read(root / 'results.jsonl')):
    assert a['input_ids'] == b['input_ids']
    for r in (a, b):
        assert len(r['output_ids']) == r['meta_info']['completion_tokens']
    groups[a['id'].split('/')[0]].append(dict(
        id=a['id'], seconds=[a['elapsed_s'], b['elapsed_s']],
        tokens=[len(r['output_ids']) for r in (a,b)], correct=[a['correct'], b['correct']],
        predictions=[a['prediction'], b['prediction']],
        truncated=[r['meta_info']['finish_reason']['type']=='length' for r in (a,b)],
        exact=a['output_ids']==b['output_ids']))
all_rows = [r for rows in groups.values() for r in rows]
for suite, rows in [*groups.items(), ('overall', all_rows)]:
    sums = {key:[sum(r[key][i] for r in rows) for i in (0,1)] for key in ('seconds','tokens','truncated')}
    scored = [r for r in rows if all(x is not None for x in r['correct'])]
    sums.update(requests=len(rows), scored=len(scored),
                correct=[sum(r['correct'][i] for r in scored) for i in (0,1)],
                exact=sum(r['exact'] for r in rows),
                latency_speedup=sums['seconds'][0]/sums['seconds'][1],
                throughput=[n/t for n,t in zip(sums['tokens'],sums['seconds'])])
    print(suite,json.dumps(sums))
(root / 'comparison-rows.json').write_text(json.dumps(all_rows,indent=2)+'\n')
