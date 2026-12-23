"""Patient-level segmentation, lesion matching and physical-volume summaries."""

import numpy as np
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else None


def confusion(prediction, target, valid=None):
    prediction, target = prediction.astype(bool), target.astype(bool)
    if valid is not None:
        prediction, target = prediction[valid], target[valid]
    return {"tp": int(np.sum(prediction & target)), "fp": int(np.sum(prediction & ~target)),
            "fn": int(np.sum(~prediction & target)), "tn": int(np.sum(~prediction & ~target))}


def segmentation(counts):
    tp, fp, fn, tn = [counts[k] for k in ["tp", "fp", "fn", "tn"]]
    return {"dice": ratio(2 * tp, 2 * tp + fp + fn) if tp + fp + fn else 1.0,
            "iou": ratio(tp, tp + fp + fn) if tp + fp + fn else 1.0,
            "pixel_precision": ratio(tp, tp + fp), "pixel_sensitivity": ratio(tp, tp + fn),
            "pixel_accuracy": ratio(tp + tn, tp + fp + fn + tn)}


def lesion_metrics(prediction, target, overlap, connectivity):
    structure = ndimage.generate_binary_structure(3, connectivity)
    ground, ng = ndimage.label(target, structure)
    proposed, npred = ndimage.label(prediction, structure)
    gsize, psize = np.bincount(ground.ravel()), np.bincount(proposed.ravel())
    intersection_mask = (ground > 0) & (proposed > 0)
    if intersection_mask.any():
        pairs, counts = np.unique(np.stack([ground[intersection_mask], proposed[intersection_mask]], axis=1), axis=0, return_counts=True)
        ious = counts / (gsize[pairs[:, 0]] + psize[pairs[:, 1]] - counts)
        edges = pairs[ious >= overlap] - 1
    else:
        edges = np.empty((0, 2), dtype=int)
    gdegree, pdegree = np.zeros(ng, int), np.zeros(npred, int)
    if len(edges):
        np.add.at(gdegree, edges[:, 0], 1)
        np.add.at(pdegree, edges[:, 1], 1)
        graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(ng, npred)).tocsr()
        matched = maximum_bipartite_matching(graph, perm_type="column")
        tp = int(np.sum(matched >= 0))
        recovered = int(sum(gdegree[g] == 1 and pdegree[p] == 1 for g, p in enumerate(matched) if p >= 0))
    else:
        tp, recovered = 0, 0
    return {"gt_lesions": int(ng), "pred_lesions": int(npred), "lesion_tp": tp,
            "lesion_fp": int(npred - tp), "lesion_fn": int(ng - tp),
            "recovered_tracks": recovered, "fragmented_tracks": int(np.sum(gdegree > 1)),
            "merged_tracks": int(np.sum(pdegree > 1))}


def hd95(prediction, target, spacing_zyx):
    if not prediction.any() and not target.any():
        return 0.0, "both_empty"
    if not prediction.any() or not target.any():
        return None, "one_empty"
    structure = ndimage.generate_binary_structure(3, 1)
    p_border = prediction ^ ndimage.binary_erosion(prediction, structure=structure)
    g_border = target ^ ndimage.binary_erosion(target, structure=structure)
    to_ground = ndimage.distance_transform_edt(~g_border, sampling=spacing_zyx)
    distances_p = to_ground[p_border]
    del to_ground
    to_prediction = ndimage.distance_transform_edt(~p_border, sampling=spacing_zyx)
    return float(np.percentile(np.concatenate([distances_p, to_prediction[g_border]]), 95)), "both_nonempty"


def scan_metrics(prediction, target, spacing_xyz, overlap, connectivity):
    prediction, target = prediction.astype(bool), target.astype(bool)
    voxel_ml = float(np.prod(spacing_xyz) / 1000)
    distance, distance_status = hd95(prediction, target, tuple(reversed(spacing_xyz)))
    structure = ndimage.generate_binary_structure(2, min(connectivity, 2))
    correct = sum(ndimage.label(p, structure)[1] == ndimage.label(g, structure)[1] for p, g in zip(prediction, target))
    counts = confusion(prediction, target)
    return {**counts, **segmentation(counts), **lesion_metrics(prediction, target, overlap, connectivity),
            "gt_volume_ml": float(target.sum() * voxel_ml), "pred_volume_ml": float(prediction.sum() * voxel_ml),
            "hd95_mm": distance, "hd95_status": distance_status,
            "correct_slice_counts": int(correct), "slice_count": len(target)}


def agreement(rows):
    values = np.array([[r["gt_volume_ml"], r["pred_volume_ml"]] for r in rows], float)
    differences = values[:, 1] - values[:, 0]
    bias = float(differences.mean())
    sd = float(differences.std(ddof=1)) if len(values) > 1 else None
    icc = None
    if len(values) > 1:
        n, k = values.shape
        row_mean, col_mean, mean = values.mean(1), values.mean(0), values.mean()
        ms_rows = k * np.sum((row_mean - mean) ** 2) / (n - 1)
        ms_cols = n * np.sum((col_mean - mean) ** 2) / (k - 1)
        ms_error = np.sum((values - row_mean[:, None] - col_mean + mean) ** 2) / ((n - 1) * (k - 1))
        denominator = ms_rows + (k - 1) * ms_error + k * (ms_cols - ms_error) / n
        if denominator > 0:
            icc = float((ms_rows - ms_error) / denominator)
    return {"scan_volume_icc_2_1": icc, "volume_bias_ml": bias,
            "volume_loa_lower_ml": bias - 1.96 * sd if sd is not None else None,
            "volume_loa_upper_ml": bias + 1.96 * sd if sd is not None else None}


def summarize(rows):
    if not rows:
        raise ValueError("No evaluated scans")
    summed = {k: sum(r[k] for r in rows) for k in ["tp", "fp", "fn", "tn", "lesion_tp", "lesion_fp", "lesion_fn",
              "gt_lesions", "pred_lesions", "recovered_tracks", "fragmented_tracks", "merged_tracks", "correct_slice_counts", "slice_count"]}
    tp, fp, fn = [summed[k] for k in ["lesion_tp", "lesion_fp", "lesion_fn"]]
    paired_distances = [r["hd95_mm"] for r in rows if r["hd95_status"] == "both_nonempty"]
    return {**segmentation(summed), **agreement(rows), "scan_count": len(rows),
            "patient_mean_dice": float(np.mean([r["dice"] for r in rows])),
            "lesion_sensitivity": ratio(tp, tp + fn), "lesion_precision": ratio(tp, tp + fp),
            "lesion_f1": ratio(2 * tp, 2 * tp + fp + fn), "false_positive_lesions_per_scan": fp / len(rows),
            "reference_tracks_recovered_fraction": ratio(summed["recovered_tracks"], summed["gt_lesions"]),
            "fragmented_reference_tracks_fraction": ratio(summed["fragmented_tracks"], summed["gt_lesions"]),
            "merged_prediction_tracks_fraction": ratio(summed["merged_tracks"], summed["pred_lesions"]),
            "slice_lesion_count_accuracy": ratio(summed["correct_slice_counts"], summed["slice_count"]),
            "median_hd95_both_nonempty_mm": float(np.median(paired_distances)) if paired_distances else None,
            "hd95_one_empty_scans": sum(r["hd95_status"] == "one_empty" for r in rows),
            "hd95_both_empty_scans": sum(r["hd95_status"] == "both_empty" for r in rows), **summed}


def bootstrap_summary(rows, repeats, seed):
    groups = {}
    for row in rows:
        groups.setdefault(row["subject_id"], []).append(row)
    keys = list(groups)
    if len(keys) < 2 or repeats == 0:
        return {}
    rng = np.random.default_rng(seed)
    fields = ["patient_mean_dice", "lesion_sensitivity", "lesion_precision", "lesion_f1", "false_positive_lesions_per_scan",
              "scan_volume_icc_2_1", "volume_bias_ml", "volume_loa_lower_ml", "volume_loa_upper_ml",
              "slice_lesion_count_accuracy", "reference_tracks_recovered_fraction"]
    samples = {field: [] for field in fields}
    for _ in range(repeats):
        draw = [r for i in rng.integers(0, len(keys), len(keys)) for r in groups[keys[i]]]
        summary = summarize(draw)
        for field in fields:
            if summary[field] is not None:
                samples[field].append(summary[field])
    return {field: {"lower": float(np.percentile(values, 2.5)), "upper": float(np.percentile(values, 97.5)),
                    "defined_replicates": len(values)} for field, values in samples.items() if values}
