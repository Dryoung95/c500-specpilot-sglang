"""Check whether standalone WY replay requires the serving tensor layout."""

import json
import sys
from pathlib import Path

import torch

from check_replayed_inputs import reference
from replay_gdn_paths import compare_outputs, gdn, inputs


def check(path):
    data = torch.load(path, weights_only=True)
    expected = reference(data)
    server = data["stages"][(2, "gdn_wy_output")]
    results = {"server_vs_cpu": compare_outputs(server, expected)}
    gdn._K_GDN_WY = True
    gdn._ORDER_WY_GATES = 0
    args = inputs(data)
    contiguous_views = {name: args[name].contiguous() for name in ("q", "k", "v")}
    slot_zero = {
        "cache_indices": torch.zeros_like(args["cache_indices"]),
        "ssm_states": data["replay"]["state"].cuda(),
    }
    ancestors = data["replay"]["ancestors"].cuda()
    for layout, changes in (("strided", {}), ("contiguous", contiguous_views)):
        for slot, state in (("slot_0", slot_zero), ("slot_1", {})):
            opts = {**args, **changes, **state, "ancestors": ancestors}
            actual = gdn.gdn_tree_paths_verify(**opts)[0].cpu()
            results[f"{layout}_{slot}"] = compare_outputs(actual, server)
    return results


if __name__ == "__main__":
    torch.set_num_threads(1)
    with torch.inference_mode():
        print(json.dumps(check(Path(sys.argv[1])), indent=2))
