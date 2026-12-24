"""Four-level matched-topology control and legacy-key-compatible C8 model."""

import torch
from torch import nn

from .memory import stage


class PlainDouble(nn.Module):
    def __init__(self, incoming, outgoing):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False), nn.BatchNorm2d(outgoing), nn.ReLU(),
            nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False), nn.BatchNorm2d(outgoing), nn.ReLU())

    def forward(self, x):
        return self.double_conv(x)


class PlainDown(nn.Module):
    def __init__(self, incoming, outgoing):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = PlainDouble(incoming, outgoing)

    def forward(self, x):
        return self.conv(self.pool(x))


class PlainUp(nn.Module):
    def __init__(self, incoming, outgoing):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = PlainDouble(incoming + outgoing, outgoing)

    def forward(self, x, skip):
        return self.conv(torch.cat([skip, self.up(x)], dim=1))


class PlainMatchedUNet(nn.Module):
    def __init__(self, channels, base):
        super().__init__()
        self.inc = PlainDouble(channels, base)
        for i in range(4):
            setattr(self, f"down{i+1}", PlainDown(base * 2**i, base * 2**(i+1)))
            setattr(self, f"up{i+1}", PlainUp(base * 2**(4-i), base * 2**(3-i)))
        self.outc = nn.Conv2d(base, 2, 1)

    def forward(self, x):
        enabled = getattr(self, "activation_checkpointing", False)
        skips = [stage(self.inc, x, enabled=enabled)]
        for i in range(4):
            skips.append(stage(getattr(self, f"down{i+1}"), skips[-1], enabled=enabled))
        x = skips[-1]
        for i in range(4):
            x = stage(getattr(self, f"up{i+1}"), x, skips[-2-i], enabled=enabled)
        return self.outc(x)


def equivariant_model(channels, base, group_order):
    # Local classes keep escnn optional for manifest checks and plain-model tests.
    from escnn import gspaces
    import escnn.nn as enn

    class DoubleEquivariantConv(nn.Module):
        def __init__(self, incoming, outgoing):
            super().__init__()
            self.double_conv = enn.SequentialModule(
                enn.R2Conv(incoming, outgoing, 3, padding=1, bias=False),
                enn.InnerBatchNorm(outgoing), enn.ReLU(outgoing, inplace=True),
                enn.R2Conv(outgoing, outgoing, 3, padding=1, bias=False),
                enn.InnerBatchNorm(outgoing), enn.ReLU(outgoing, inplace=True))

        def forward(self, x):
            return self.double_conv(x)

    class Down(nn.Module):
        def __init__(self, incoming, outgoing):
            super().__init__()
            self.pool = enn.PointwiseMaxPool(incoming, kernel_size=2)
            self.conv = DoubleEquivariantConv(incoming, outgoing)

        def forward(self, x):
            return self.conv(self.pool(x))

    class Up(nn.Module):
        def __init__(self, incoming, outgoing):
            super().__init__()
            self.up = enn.R2Upsampling(incoming, scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleEquivariantConv(incoming + outgoing, outgoing)

        def forward(self, x, skip):
            return self.conv(enn.tensor_directsum([skip, self.up(x)]))

    class OutConv(nn.Module):
        def __init__(self, incoming):
            super().__init__()
            self.conv = enn.R2Conv(incoming, enn.FieldType(incoming.gspace, 2 * [incoming.gspace.trivial_repr]), 1)

        def forward(self, x):
            return self.conv(x)

    class SE2_CNNET(nn.Module):
        def __init__(self):
            super().__init__()
            self.r2_act = gspaces.rot2dOnR2(N=group_order)
            self.feat_type_in = enn.FieldType(self.r2_act, channels * [self.r2_act.trivial_repr])
            features = [enn.FieldType(self.r2_act, base * 2**i * [self.r2_act.regular_repr]) for i in range(5)]
            for i, feature in enumerate(features):
                setattr(self, f"feat_type_{i+1}", feature)
            self.inc = DoubleEquivariantConv(self.feat_type_in, features[0])
            for i in range(4):
                setattr(self, f"down{i+1}", Down(features[i], features[i+1]))
                setattr(self, f"up{i+1}", Up(features[4-i], features[3-i]))
            self.outc = OutConv(features[0])

        def forward(self, x):
            enabled = getattr(self, "activation_checkpointing", False)
            skips = [stage(self.inc, enn.GeometricTensor(x, self.feat_type_in), enabled=enabled)]
            for i in range(4):
                skips.append(stage(getattr(self, f"down{i+1}"), skips[-1], enabled=enabled))
            x = skips[-1]
            for i in range(4):
                x = stage(getattr(self, f"up{i+1}"), x, skips[-2-i], enabled=enabled)
            return self.outc(x).tensor

    return SE2_CNNET()


def build_model(arm):
    if arm["architecture"] == "plain_matched_unet":
        return PlainMatchedUNet(arm["slices"], arm["base_channels"])
    if arm["architecture"] == "se2":
        if arm.get("initialization_backend") == "escnn_block_he_v1":
            from .initialization import memory_bounded_he
            with memory_bounded_he():
                return equivariant_model(arm["slices"], arm["base_channels"], arm["group_order"])
        if arm.get("initialization_backend", "escnn_default") != "escnn_default":
            raise ValueError("Unknown initialization backend")
        return equivariant_model(arm["slices"], arm["base_channels"], arm["group_order"])
    raise ValueError(f"Unsupported architecture: {arm['architecture']}")
