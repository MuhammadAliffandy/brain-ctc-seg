"""Activation recomputation with one BatchNorm update per real forward.

The default checkpoint context would update running statistics twice. Snapshot
only normalization buffers on recomputation and restore them even on early exit.
No parameter, layer, batch size or input grid is changed.
"""

from contextlib import contextmanager, nullcontext

import torch
from torch.utils.checkpoint import checkpoint


@contextmanager
def preserve_running_statistics(module):
    names = {"running_mean", "running_var", "num_batches_tracked"}
    buffers = [(buffer, buffer.detach().clone()) for name, buffer in module.named_buffers()
               if name.rsplit(".", 1)[-1] in names]
    try:
        yield
    finally:
        with torch.no_grad():
            for buffer, saved in buffers:
                buffer.copy_(saved)


def stage(module, *inputs, enabled=False):
    if not enabled or not module.training or not torch.is_grad_enabled():
        return module(*inputs)
    geometric = not isinstance(inputs[0], torch.Tensor)
    if geometric:
        from escnn.nn import GeometricTensor
        types = tuple(value.type for value in inputs)
        tensors = tuple(value.tensor for value in inputs)
        output_type = []

        def function(*values):
            result = module(*(GeometricTensor(value, field) for value, field in zip(values, types)))
            if not output_type:
                output_type.append(result.type)
            return result.tensor
    else:
        tensors, function = inputs, module
    value = checkpoint(function, *tensors, use_reentrant=False,
                       context_fn=lambda: (nullcontext(), preserve_running_statistics(module)))
    return GeometricTensor(value, output_type[0]) if geometric else value
