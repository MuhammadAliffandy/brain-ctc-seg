"""Memory-bounded evaluation of escnn 1.0.11's generalized He variances.

The expansion's repeated representation blocks share the same variance template.
Compute that template once instead of materializing one Python dict per weight.
The basis order, variance formula and subsequent torch.randn_like are unchanged.
"""

from collections import Counter, defaultdict
from contextlib import contextmanager
import importlib.metadata
import math

import numpy as np
import torch


def block_he_variances(manager):
    inputs = Counter(representation.name for representation in manager._in_reprs)
    outputs = Counter(representation.name for representation in manager._out_reprs)
    input_kinds, basis_count, attributes = defaultdict(set), Counter(), {}
    for pair in manager._representations_pairs:
        block = getattr(manager, f"block_expansion_{manager._escape_pair(pair)}")
        attrs = list(block.get_basis_info())
        attributes[pair] = attrs
        for attr in attrs:
            key = (pair[1], attr["out_irrep_idx"])
            input_kinds[key].add(attr["in_irrep"])
            basis_count[(key, attr["in_irrep"])] += inputs[pair[0]]
    # Match assignment of a Python float into the original default-dtype tensor.
    dtype = torch.get_default_dtype()
    if dtype not in [torch.float32, torch.float64]:
        raise ValueError("Registered initialization supports float32/float64 master weights")
    array = np.empty(manager.dimension(), dtype=np.float32 if dtype == torch.float32 else np.float64)
    offset = 0
    for pair in manager._representations_pairs:
        attrs = attributes[pair]
        template = np.array([1. / math.sqrt(len(input_kinds[(pair[1], a["out_irrep_idx"])]) *
            basis_count[((pair[1], a["out_irrep_idx"]), a["in_irrep"])]) for a in attrs], dtype=array.dtype)
        count = inputs[pair[0]] * outputs[pair[1]] * len(template)
        array[offset:offset+count].reshape(-1, len(template))[:] = template
        offset += count
    if offset != manager.dimension():
        raise ValueError("escnn block layout changed; initialization refused")
    return torch.from_numpy(array)


@contextmanager
def memory_bounded_he():
    """Patch only during single-threaded model construction, then restore escnn."""
    if importlib.metadata.version("escnn") != "1.0.11":
        raise RuntimeError("Block-wise initialization is registered only for escnn==1.0.11")
    import escnn.nn as enn
    original = enn.init._generalized_he_init_variances
    enn.init._generalized_he_init_variances = block_he_variances
    try:
        yield
    finally:
        enn.init._generalized_he_init_variances = original
