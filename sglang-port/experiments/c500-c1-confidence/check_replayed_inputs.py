"""Compare captured WY output with a CPU GDN recurrence on captured inputs."""

import json
import sys
from pathlib import Path

import torch


def reference(capture):
    args = capture["replay"]
    parents = args["parents"][0].tolist()
    q, key, value = (args[name][0].double() for name in ("q", "k", "v"))
    per_head = value.shape[1] // key.shape[1]
    key = (key * (key.square().sum(-1, keepdim=True) + 1e-6).rsqrt()).repeat_interleave(per_head, dim=1)
    q = (q * (q.square().sum(-1, keepdim=True) + 1e-6).rsqrt()).repeat_interleave(per_head, dim=1)
    q *= key.shape[-1] ** -0.5
    log_decay = -args["a_log"].double().exp() * torch.nn.functional.softplus(args["a"].double() + args["dt_bias"].double())
    beta = args["b"].double().sigmoid()
    state = args["state"][0].double()
    states = []
    output = []
    for i, parent in enumerate(parents):
        prev = state if i == 0 else states[parent]
        decayed = prev * log_decay[i].exp().view(-1, 1, 1)
        update = (value[i] - (decayed * key[i].unsqueeze(1)).sum(-1)) * beta[i].unsqueeze(-1)
        current = decayed + update.unsqueeze(-1) * key[i].unsqueeze(1)
        states.append(current)
        output.append((current * q[i].unsqueeze(1)).sum(-1))
    return torch.stack(output).to(torch.bfloat16)


def check(path):
    capture = torch.load(path, weights_only=True)
    accepted = capture["path"]
    expected = reference(capture)
    observed = capture["stages"][(2, "gdn_wy_output")]
    error = (expected.float() - observed.float()).abs()
    return {"max_abs": error.max().item(), "different": int((expected != observed).sum()),
            "max_abs_on_path": error[accepted].max().item(), "max_observed": observed.float().abs().max().item()}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps({name: check(Path(name)) for name in sys.argv[1:]}, indent=2))
