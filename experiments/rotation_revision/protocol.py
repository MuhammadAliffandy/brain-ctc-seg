"""Protocol validation and the shared loss used by the new controlled runs."""

import json
import math

import torch
from torch import nn
from torch.nn import functional as F


def read_plan(path):
    with open(path) as handle:
        plan = json.load(handle)
    required = {"protocol_id", "preprocessing", "optimizer", "lr", "weight_decay", "epochs", "batch_size", "accumulation",
                "workers", "scheduler_factor", "scheduler_patience", "min_lr", "class_weights", "flip_p",
                "rotation_limit_deg", "rotation_p", "seeds", "threshold", "evaluation_angles", "lesion_iou_threshold",
                "connectivity", "bootstrap_repeats", "arms", "amp"}
    if required - plan.keys():
        raise ValueError(f"Missing plan fields: {sorted(required - plan.keys())}")
    if plan["preprocessing"] not in ["native_grid_joint_stack_minmax", "a8_clahe_controlled_v1"] or plan["optimizer"] != "AdamW":
        raise ValueError("Unsupported preprocessing or optimizer")
    if plan["preprocessing"] == "a8_clahe_controlled_v1":
        spec = plan.get("augmentation", {})
        expected = {"elastic_p", "elastic_alpha", "elastic_sigma", "clahe_train_p", "clahe_train_clip", "clahe_eval_clip", "clahe_tiles"}
        if set(spec) != expected:
            raise ValueError("Specify every parameter of the registered A8 augmentation")
        if any(not 0 <= spec[key] <= 1 for key in ["elastic_p", "clahe_train_p"]):
            raise ValueError("Invalid augmentation probabilities")
        if any(not 0 < spec[key] < float('inf') for key in ["elastic_alpha", "elastic_sigma", "clahe_eval_clip"]):
            raise ValueError("Invalid augmentation magnitude")
        if len(spec["clahe_train_clip"]) != 2 or not 0 < spec["clahe_train_clip"][0] <= spec["clahe_train_clip"][1] < float('inf'):
            raise ValueError("Specify a valid training CLAHE range")
        if len(spec["clahe_tiles"]) != 2 or any(type(v) is not int or v < 1 for v in spec["clahe_tiles"]):
            raise ValueError("Invalid CLAHE tile grid")
    elif "augmentation" in plan:
        raise ValueError("Augmentation settings cannot be silently ignored by the minmax profile")
    if type(plan["amp"]) is not bool:
        raise ValueError("amp must be an explicit boolean")
    if type(plan.get("activation_checkpointing", False)) is not bool:
        raise ValueError("activation_checkpointing must be boolean and common to every arm")
    if "result_scope" in plan and plan["result_scope"] != "provisional_scan_disjoint":
        raise ValueError("Unrecognized explicit result scope")
    if plan.get("result_scope") == "provisional_scan_disjoint":
        if not plan.get("cohort_description") or plan["bootstrap_repeats"] != 0:
            raise ValueError("Provisional scan-disjoint runs need a cohort description and disabled patient bootstrap")
        if any(arm["loss"] != "focal_dice_boundary" for arm in plan["arms"].values()):
            raise ValueError("Provisional controlled runs use the same loss in every arm, including Mod")
    for field in ["epochs", "batch_size", "accumulation", "scheduler_patience"]:
        if type(plan[field]) is not int or plan[field] <= 0:
            raise ValueError(f"{field} must be a positive integer")
    if type(plan["workers"]) is not int or plan["workers"] < 0 or type(plan["bootstrap_repeats"]) is not int or plan["bootstrap_repeats"] < 0:
        raise ValueError("Invalid workers/bootstrap count")
    for field in ["lr", "min_lr", "rotation_limit_deg"]:
        if not 0 < float(plan[field]) < float("inf"):
            raise ValueError(f"Invalid {field}")
    for field in ["flip_p", "rotation_p", "threshold", "lesion_iou_threshold", "scheduler_factor"]:
        if not 0 <= float(plan[field]) <= 1:
            raise ValueError(f"Invalid {field}")
    if not 0 < plan["scheduler_factor"] < 1 or not 0 < plan["lesion_iou_threshold"] <= 1 or not 0 < plan["threshold"] < 1:
        raise ValueError("Scheduler, overlap and probability thresholds must be valid")
    if not math.isfinite(plan["weight_decay"]) or plan["weight_decay"] < 0 or len(plan["class_weights"]) != 2 or any(not 0 < v < float('inf') for v in plan["class_weights"]):
        raise ValueError("Invalid weight decay or class weights")
    if plan["connectivity"] not in [1, 2, 3] or not plan["evaluation_angles"] or 0 not in plan["evaluation_angles"]:
        raise ValueError("Specify 3D connectivity 1/2/3 and evaluation angles including zero")
    if any(not 0 <= a < 360 for a in plan["evaluation_angles"]):
        raise ValueError("Angles must be in [0, 360)")
    if len(set(plan["evaluation_angles"])) != len(plan["evaluation_angles"]):
        raise ValueError("Evaluation angles must be unique")
    if not plan["seeds"] or len(set(plan["seeds"])) != len(plan["seeds"]) or any(type(s) is not int or s < 0 for s in plan["seeds"]):
        raise ValueError("Specify unique nonnegative integer seeds")
    for arm in plan["arms"].values():
        if arm["architecture"] not in ["se2", "plain_matched_unet"] or arm["slices"] not in [1, 3, 5]:
            raise ValueError("Unsupported architecture or context size")
        if type(arm["base_channels"]) is not int or arm["base_channels"] < 1 or type(arm["rotation"]) is not bool:
            raise ValueError("Invalid model width or rotation switch")
        if arm["loss"] not in ["focal_dice", "focal_dice_boundary"]:
            raise ValueError("Unsupported loss")
        if arm["architecture"] == "se2" and arm["group_order"] not in [4, 8]:
            raise ValueError("Supported finite rotation groups: C4 or C8")
        if arm.get("initialization_backend", "escnn_default") not in ["escnn_default", "escnn_block_he_v1"]:
            raise ValueError("Unsupported initialization backend")
        if "initialization_backend" in arm and arm["architecture"] != "se2":
            raise ValueError("escnn initialization backend is valid only for SE2 models")
    expected = {"plain_no_rot": ("plain_matched_unet", False), "plain_rot": ("plain_matched_unet", True),
                "ct_se2_no_rot": ("se2", False), "ct_se2_rot": ("se2", True)}
    for name, (architecture, rotation) in expected.items():
        arm = plan["arms"][name]
        if arm["architecture"] != architecture or arm["rotation"] != rotation or arm["slices"] != 3 or arm["loss"] != "focal_dice_boundary":
            raise ValueError(f"Controlled arm differs from the registered 2×2 design: {name}")
    for first, second in [("plain_no_rot", "plain_rot"), ("ct_se2_no_rot", "ct_se2_rot")]:
        a, b = dict(plan["arms"][first]), dict(plan["arms"][second])
        a.pop("rotation"); b.pop("rotation")
        if a != b:
            raise ValueError("Within-architecture controls must differ only in the rotation switch")
    return plan


class SharedLoss(nn.Module):
    def __init__(self, loss, class_weights):
        super().__init__()
        self.loss = loss
        self.register_buffer("class_weights", torch.tensor(class_weights, dtype=torch.float32))

    def forward(self, logits, mask):
        # A full 512×512 grid can overflow fp16 probability sums in Dice.
        # Keep the shared loss reductions in float32 for every arm under AMP.
        logits = logits.float()
        ce = F.cross_entropy(logits, mask, reduction="none")
        focal = (.75 * (1 - torch.exp(-ce)) ** 3 * ce).mean()
        probability = logits.softmax(1)[:, 1]
        target = mask.float()
        intersection = (probability * target).sum((1, 2))
        dice = 1 - ((2 * intersection + 1e-5) / (probability.sum((1, 2)) + target.sum((1, 2)) + 1e-5)).mean()
        loss = .5 * focal + 2 * dice
        if self.loss == "focal_dice_boundary":
            foreground = target[:, None]
            boundary = (F.max_pool2d(foreground, 5, 1, 2) + F.max_pool2d(-foreground, 5, 1, 2))[:, 0]
            weighted_ce = F.cross_entropy(logits, mask, weight=self.class_weights, reduction="none")
            loss = loss + .5 * (weighted_ce * (1 + 5 * boundary)).mean()
        return loss
