import os
import time

import numpy as np
import torch

from lib.datasets.util import transform
from lib.keypoint_detection import accuracy_from_dists, get_max_preds, prepare_pck
from lib.meter import AverageMeter, AverageMeterList, ProgressMeter


FLY_OKS_SIGMAS = np.array(
    [0.05, 0.04, 0.04, 0.07, 0.07, 0.06, 0.06, 0.07, 0.07, 0.08, 0.07, 0.07, 0.06],
    dtype=np.float32,
)


def _as_numpy(value):
    if torch.is_tensor(value):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _meta_value(meta, key, batch_idx):
    value = meta[key]
    if torch.is_tensor(value):
        return value[batch_idx]
    return value[batch_idx]


def _heatmaps(output):
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def _decode_predictions_to_original(pred_heatmaps, centers, scales, out_res):
    pred_hm, maxvals = get_max_preds(pred_heatmaps)
    pred_orig = np.zeros_like(pred_hm, dtype=np.float32)
    for batch_idx in range(pred_hm.shape[0]):
        center = centers[batch_idx]
        scale = scales[batch_idx]
        for kp_idx in range(pred_hm.shape[1]):
            pred_orig[batch_idx, kp_idx] = transform(
                pred_hm[batch_idx, kp_idx] + 1,
                center,
                scale,
                [out_res, out_res],
                invert=1,
            )
    return pred_orig, maxvals[..., 0]


def _bbox_from_sample(dataset, sample_idx, image_width, image_height):
    sample = dataset.samples[sample_idx]
    bbox_norm = sample.get("bbox_norm")
    if bbox_norm is not None:
        cx, cy, bw, bh = [float(v) for v in bbox_norm]
        return [
            float((cx - bw / 2.0) * image_width),
            float((cy - bh / 2.0) * image_height),
            float(bw * image_width),
            float(bh * image_height),
        ]
    keypoints = sample.get("keypoints")
    if keypoints is None:
        keypoints = np.asarray(sample.get("keypoints_norm"), dtype=np.float32).copy()
        keypoints[:, 0] *= image_width
        keypoints[:, 1] *= image_height
    visible = keypoints[:, 2] > 0
    if visible.sum() == 0:
        return [0.0, 0.0, float(image_width), float(image_height)]
    xs = keypoints[visible, 0]
    ys = keypoints[visible, 1]
    return [float(xs.min()), float(ys.min()), float(xs.max() - xs.min()), float(ys.max() - ys.min())]


def _evaluate_fly_coco_map(dataset, detections, images, annotations):
    if dataset.num_keypoints != len(FLY_OKS_SIGMAS):
        return None
    try:
        from xtcocotools.coco import COCO
        from xtcocotools.cocoeval import COCOeval
    except ImportError:
        return {"error": "xtcocotools is not available"}

    keypoint_names = getattr(dataset, "keypoints_name", ["kp_{}".format(idx) for idx in range(dataset.num_keypoints)])
    coco_gt = {
        "info": {"description": "In-memory fly validation GT"},
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [
            {
                "id": 1,
                "name": "fly",
                "supercategory": "fly",
                "keypoints": list(keypoint_names),
                "skeleton": [],
            }
        ],
    }
    coco = COCO()
    coco.dataset = coco_gt
    coco.createIndex()
    coco_dt = coco.loadRes(detections)
    evaluator = COCOeval(coco, coco_dt, iouType="keypoints", sigmas=FLY_OKS_SIGMAS)
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    return {
        "AP@[0.50:0.95]": float(evaluator.stats[0]),
        "AP@0.50": float(evaluator.stats[1]),
        "AP@0.75": float(evaluator.stats[2]),
        "AR@[0.50:0.95]": float(evaluator.stats[5]),
        "AR@0.50": float(evaluator.stats[6]),
        "AR@0.75": float(evaluator.stats[7]),
    }


def validate_fly(val_loader, model, criterion, visualize, args, device, return_details=False):
    batch_time = AverageMeter("Time", ":6.3f")
    losses = AverageMeter("Loss", ":.2e")
    acc = AverageMeterList(list(range(val_loader.dataset.num_keypoints)), ":3.2f", ignore_val=-1)
    progress = ProgressMeter(len(val_loader), [batch_time, losses], prefix="Test: ")
    model.eval()

    primary_thr = float(getattr(args, "pck_thr", 0.5))
    thresholds = [float(thr) for thr in getattr(args, "pck_thresholds", [primary_thr])]
    if primary_thr not in thresholds:
        thresholds = [primary_thr] + thresholds
    threshold_acc = {
        thr: AverageMeterList(list(range(val_loader.dataset.num_keypoints)), ":3.2f", ignore_val=-1)
        for thr in thresholds
    }
    eval_map = bool(getattr(args, "eval_map", False))
    map_images, map_annotations, map_detections = [], [], []
    image_size_cache = {}
    ann_id = 1

    with torch.no_grad():
        end = time.time()
        for i, (x, label, weight, meta) in enumerate(val_loader):
            x = x.to(device)
            label = label.to(device)
            weight = weight.to(device)
            y = _heatmaps(model(x))
            loss = criterion(y, label, weight)
            losses.update(loss.item(), x.size(0))

            idx, dists, pred = prepare_pck(y.cpu().numpy(), label.cpu().numpy())
            for thr in thresholds:
                acc_per_points, _, _ = accuracy_from_dists(dists, idx, thr=thr)
                threshold_acc[thr].update(acc_per_points, x.size(0))
                if thr == primary_thr:
                    acc.update(acc_per_points, x.size(0))

            if eval_map:
                centers = _as_numpy(meta["center"])
                scales = _as_numpy(meta["scale"])
                pred_orig, pred_scores = _decode_predictions_to_original(y.cpu().numpy(), centers, scales, args.out_res)
                pts_batch = _as_numpy(meta["pts"])
                indexes = _as_numpy(meta["index"]).astype(int).reshape(-1)
                for batch_idx in range(x.size(0)):
                    image_path = _meta_value(meta, "image_path", batch_idx)
                    if image_path not in image_size_cache:
                        from PIL import Image
                        with Image.open(image_path) as image:
                            image_size_cache[image_path] = (image.width, image.height)
                    image_width, image_height = image_size_cache[image_path]
                    image_id = len(map_images) + 1
                    map_images.append({"id": image_id, "file_name": os.path.basename(image_path), "width": int(image_width), "height": int(image_height), "path": image_path})
                    gt_points = pts_batch[batch_idx].copy()
                    gt_points[:, 2] = np.where(gt_points[:, 2] > 0, 2.0, 0.0)
                    gt_bbox = _bbox_from_sample(val_loader.dataset, int(indexes[batch_idx]), image_width, image_height)
                    map_annotations.append({"id": ann_id, "image_id": image_id, "category_id": 1, "bbox": gt_bbox, "area": float(max(gt_bbox[2], 1.0) * max(gt_bbox[3], 1.0)), "iscrowd": 0, "num_keypoints": int((gt_points[:, 2] > 0).sum()), "keypoints": gt_points.reshape(-1).astype(float).tolist()})
                    ann_id += 1
                    pred_points = pred_orig[batch_idx]
                    scores = pred_scores[batch_idx]
                    flat_pred = []
                    for kp_idx in range(pred_points.shape[0]):
                        flat_pred.extend([float(pred_points[kp_idx, 0]), float(pred_points[kp_idx, 1]), 1.0])
                    xs, ys = pred_points[:, 0], pred_points[:, 1]
                    map_detections.append({"image_id": image_id, "category_id": 1, "keypoints": flat_pred, "score": float(np.mean(scores)), "bbox": [float(xs.min()), float(ys.min()), float(xs.max() - xs.min()), float(ys.max() - ys.min())]})

            batch_time.update(time.time() - end)
            end = time.time()
            if i % args.val_print_freq == 0:
                progress.display(i)
                if visualize is not None:
                    visualize(x[0], pred[0] * args.image_size / args.heatmap_size, "val_{}_pred.jpg".format(i))
                    visualize(x[0], meta["keypoint2d"][0], "val_{}_label.jpg".format(i))

    grouped_accuracy = val_loader.dataset.group_accuracy(acc.average())
    if not return_details:
        return grouped_accuracy
    details = {
        "grouped_accuracy_by_threshold": {
            "{:g}".format(thr): {
                name: float(value)
                for name, value in val_loader.dataset.group_accuracy(threshold_acc[thr].average()).items()
            }
            for thr in sorted(threshold_acc)
        }
    }
    if eval_map:
        details["coco_map"] = _evaluate_fly_coco_map(val_loader.dataset, map_detections, map_images, map_annotations)
    return grouped_accuracy, details
