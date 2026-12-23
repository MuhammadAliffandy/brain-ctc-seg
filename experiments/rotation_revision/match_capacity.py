"""Create a new plan with a parameter-matched plain control from measured C8 capacity."""

import argparse
import copy
import json
from pathlib import Path

from .models import build_model
from .protocol import read_plan


def plain_parameters(channels, base):
    def double(incoming, outgoing):
        return 9 * incoming * outgoing + 9 * outgoing * outgoing + 4 * outgoing
    total = double(channels, base)
    for i in range(4):
        total += double(base * 2**i, base * 2**(i+1))
        total += double(base * (2**(4-i) + 2**(3-i)), base * 2**(3-i))
    return total + 2 * base + 2


def matched_plan(plan, tolerance):
    plan = copy.deepcopy(plan)
    reference = build_model(plan["arms"]["ct_se2_rot"])
    target = sum(p.numel() for p in reference.parameters() if p.requires_grad)
    del reference
    # Monotonic parameter count permits a bounded binary search for the nearest width.
    lo, hi = 1, 1
    while plain_parameters(3, hi) < target:
        hi *= 2
        if hi > 8192:
            raise ValueError("Reference model exceeds the supported width search")
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if plain_parameters(3, mid) < target:
            lo = mid
        else:
            hi = mid
    width = min([lo, hi], key=lambda value: abs(plain_parameters(3, value) - target))
    observed = plain_parameters(3, width)
    ratio = max(target, observed) / min(target, observed)
    if ratio > 1 + tolerance:
        raise ValueError(f"Nearest integer width cannot meet capacity tolerance: ratio {ratio}")
    for name in ["plain_no_rot", "plain_rot"]:
        plan["arms"][name]["base_channels"] = width
    plan["capacity_match"] = {"reference_arm": "ct_se2_rot", "reference_parameters": target,
        "plain_parameters": observed, "plain_width": width, "ratio": ratio, "tolerance": tolerance}
    return plan


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--tolerance", type=float, required=True)
    args = parser.parse_args()
    if not 0 <= args.tolerance < 1:
        parser.error("tolerance must be in [0, 1)")
    output = Path(args.output)
    result = matched_plan(read_plan(args.plan), args.tolerance)
    with output.open("x") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result["capacity_match"], indent=2))
