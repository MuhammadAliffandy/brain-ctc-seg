import importlib.util
import unittest

import torch


@unittest.skipUnless(importlib.util.find_spec("escnn"), "escnn not installed locally; run these tests in Colab")
class EscnnInitializationTests(unittest.TestCase):
    def test_variances_and_seeded_weights_match_original_including_mixed_fields(self):
        from escnn import gspaces
        import escnn.nn as enn
        from experiments.rotation_revision.initialization import block_he_variances, memory_bounded_he
        for order in [4, 8]:
            group = gspaces.rot2dOnR2(N=order)
            types = [enn.FieldType(group, [group.trivial_repr]*3),
                     enn.FieldType(group, [group.regular_repr]*3),
                     enn.FieldType(group, [group.trivial_repr, group.regular_repr, group.trivial_repr])]
            for incoming in types:
                for outgoing in types:
                    layer = enn.R2Conv(incoming, outgoing, 3, padding=1, initialize=False)
                    manager = layer.basisexpansion
                    original = enn.init._generalized_he_init_variances(manager)
                    torch.testing.assert_close(original, block_he_variances(manager), rtol=0, atol=0)
                    with torch.random.fork_rng(devices=[]):
                        first = torch.empty(manager.dimension())
                        second = torch.empty_like(first)
                        torch.manual_seed(42)
                        enn.init.generalized_he_init(first, manager)
                        torch.manual_seed(42)
                        with memory_bounded_he():
                            enn.init.generalized_he_init(second, manager)
                        torch.testing.assert_close(first, second, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
