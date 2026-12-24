import copy
import importlib.util
import unittest

import torch

from experiments.rotation_revision.models import build_model


class ActivationCheckpointTests(unittest.TestCase):
    def compare(self, arm):
        torch.manual_seed(42)
        original = build_model(arm).train()
        checked = copy.deepcopy(original).train()
        checked.activation_checkpointing = True
        image = torch.randn(2, arm['slices'], 32, 32)
        expected = original(image)
        observed = checked(image)
        torch.testing.assert_close(expected, observed, rtol=0, atol=0)
        expected.square().mean().backward()
        observed.square().mean().backward()
        for (name, a), (_, b) in zip(original.named_parameters(), checked.named_parameters()):
            self.assertIsNotNone(a.grad, name)
            torch.testing.assert_close(a.grad, b.grad, rtol=1e-5, atol=1e-7)
        for name, a in original.named_buffers():
            if name.rsplit('.', 1)[-1] in {'running_mean', 'running_var', 'num_batches_tracked'}:
                torch.testing.assert_close(a, dict(checked.named_buffers())[name], rtol=0, atol=0)

    def test_plain_forward_gradients_and_batchnorm_buffers(self):
        self.compare({'architecture':'plain_matched_unet','slices':3,'base_channels':2})

    @unittest.skipUnless(importlib.util.find_spec('escnn'), 'escnn required: run in Colab')
    def test_se2_forward_gradients_and_batchnorm_buffers(self):
        self.compare({'architecture':'se2','slices':3,'base_channels':1,'group_order':8,
                      'initialization_backend':'escnn_block_he_v1'})


if __name__ == '__main__':
    unittest.main()
