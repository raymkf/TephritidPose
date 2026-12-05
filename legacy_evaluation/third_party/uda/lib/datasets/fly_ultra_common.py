from __future__ import print_function, absolute_import

import os
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image

from .keypoint_dataset import Fly13KeypointDataset
from .util import color_normalize, crop_ori, draw_labelmap_ori, im_to_numpy, load_image_ori, to_torch, transform


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
FLY_MEAN = torch.tensor([0.3999, 0.3909, 0.3871], dtype=torch.float32)
FLY_STD = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
CROP_SCALE = 1.25
KEYPOINT_BOX_PADDING = 20.0


def _clip_bbox_xyxy(bbox_xyxy, image_width, image_height):
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy]
    x1 = min(max(x1, 0.0), float(image_width - 1))
    y1 = min(max(y1, 0.0), float(image_height - 1))
    x2 = min(max(x2, 0.0), float(image_width - 1))
    y2 = min(max(y2, 0.0), float(image_height - 1))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def _load_yaml_config(yaml_path):
    with open(yaml_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if "TEPHRITID_DATASET" in os.environ:
        config["path"] = os.path.join(os.environ["TEPHRITID_DATASET"], config.get("path", ""))
    if config.get("nc") != 1:
        raise ValueError(f"{yaml_path} must define nc: 1")
    if list(config.get("kpt_shape", [])) != [13, 3]:
        raise ValueError(f"{yaml_path} must define kpt_shape: [13, 3]")
    keypoints = config.get("keypoints", [])
    if len(keypoints) != 13:
        raise ValueError(f"{yaml_path} must define 13 keypoints")
    flip_idx = config.get("flip_idx", [])
    if len(flip_idx) != 13:
        raise ValueError(f"{yaml_path} must define 13 flip_idx entries")
    return config


def _build_image_map(images_dir):
    image_map = {}
    for image_name in os.listdir(images_dir):
        image_path = os.path.join(images_dir, image_name)
        if not os.path.isfile(image_path):
            continue
        stem, ext = os.path.splitext(image_name)
        if ext.lower() in IMAGE_EXTENSIONS:
            image_map[stem] = image_path
    return image_map


def _bbox_to_center_scale(bbox_xyxy, image_width, image_height):
    x1, y1, x2, y2 = _clip_bbox_xyxy(bbox_xyxy, image_width, image_height)
    w = max(float(x2 - x1), 1.0)
    h = max(float(y2 - y1), 1.0)
    center = torch.tensor([(x1 + x2) / 2.0, (y1 + y2) / 2.0], dtype=torch.float32)
    scale = max(w, h) / 200.0 * CROP_SCALE
    if scale <= 0:
        scale = max(image_width, image_height) / 200.0
    return center, scale


def _keypoints_to_box(keypoints_xyv, image_width, image_height):
    visible = keypoints_xyv[:, 2] > 0
    if visible.sum() < 2:
        return None
    x_vis = keypoints_xyv[visible, 0]
    y_vis = keypoints_xyv[visible, 1]
    x1 = max(float(np.min(x_vis)) - KEYPOINT_BOX_PADDING, 0.0)
    y1 = max(float(np.min(y_vis)) - KEYPOINT_BOX_PADDING, 0.0)
    x2 = min(float(np.max(x_vis)) + KEYPOINT_BOX_PADDING, float(image_width - 1))
    y2 = min(float(np.max(y_vis)) + KEYPOINT_BOX_PADDING, float(image_height - 1))
    return np.array([x1, y1, x2, y2], dtype=np.float32)


def _resolve_bbox(sample, image_width, image_height):
    bbox_xyxy = sample["bbox_xyxy"]
    if bbox_xyxy is None:
        keypoint_box = _keypoints_to_box(sample["keypoints"], image_width, image_height)
        if keypoint_box is None:
            return None, None
        bbox_xyxy = keypoint_box
    return _bbox_to_center_scale(bbox_xyxy, image_width, image_height)


def _generate_heatmaps(keypoints_xyv, center, scale, inp_res, out_res, sigma, label_type):
    nparts = keypoints_xyv.shape[0]
    pts = torch.tensor(keypoints_xyv, dtype=torch.float32)
    tpts = pts.clone()
    tpts_inpres = pts.clone()
    target = torch.zeros(nparts, out_res, out_res)
    target_weight = pts[:, 2].clone().view(nparts, 1)

    for idx in range(nparts):
        if tpts[idx, 2] > 0 and tpts[idx, 1] > 0:
            tpts[idx, 0:2] = to_torch(transform(tpts[idx, 0:2] + 1, center, scale, [out_res, out_res], rot=0))
            tpts_inpres[idx, 0:2] = to_torch(transform(tpts_inpres[idx, 0:2] + 1, center, scale, [inp_res, inp_res], rot=0))
            target[idx], vis = draw_labelmap_ori(target[idx], tpts[idx] - 1, sigma, type=label_type)
            target_weight[idx, 0] *= vis
        else:
            target_weight[idx, 0] = 0

    meta = {
        "center": center,
        "scale": scale,
        "pts": pts,
        "tpts": tpts,
        "keypoint2d": tpts_inpres,
    }
    return target, target_weight, meta


class BaseFlyUltralyticsDataset(Fly13KeypointDataset):
    split_key = None
    yaml_arg = None
    allow_detection_only = False

    def __init__(self, is_train=True, **kwargs):
        self.is_train = is_train
        self.inp_res = kwargs["inp_res"]
        self.out_res = kwargs["out_res"]
        self.sigma = kwargs["sigma"]
        self.label_type = kwargs["label_type"]
        yaml_path = kwargs[self.yaml_arg]
        self.dataset_name = Path(yaml_path).stem
        self.config = _load_yaml_config(yaml_path)
        self.keypoints_name = self.config["keypoints"]
        self.flip_idx = tuple(self.config["flip_idx"])
        self.mean = FLY_MEAN.clone()
        self.std = FLY_STD.clone()
        samples = self._load_samples()
        super(BaseFlyUltralyticsDataset, self).__init__(root=yaml_path, samples=samples)

    def _split_images_dir(self):
        split_dir = self.config[self.split_key]
        if not os.path.isabs(split_dir):
            split_dir = os.path.join(self.config.get("path", ""), split_dir)
        return os.path.abspath(split_dir)

    def _split_labels_dir(self):
        images_dir = self._split_images_dir()
        return os.path.join(os.path.dirname(images_dir), "labels")

    def _load_samples(self):
        images_dir = self._split_images_dir()
        labels_dir = self._split_labels_dir()
        image_map = _build_image_map(images_dir)
        samples = []
        if not os.path.isdir(labels_dir):
            raise FileNotFoundError(f"Missing labels directory: {labels_dir}")

        for label_name in sorted(os.listdir(labels_dir)):
            if not label_name.endswith(".txt"):
                continue
            label_path = os.path.join(labels_dir, label_name)
            image_path = image_map.get(Path(label_name).stem)
            if image_path is None:
                continue
            with open(label_path, "r", encoding="utf-8") as handle:
                for row_idx, raw_line in enumerate(handle):
                    line = raw_line.strip()
                    if not line:
                        continue
                    values = [float(item) for item in line.split()]
                    pose_expected = 5 + 13 * 3
                    detect_expected = 5
                    if len(values) not in (pose_expected, detect_expected):
                        raise ValueError(f"Unexpected label format in {label_path}: {len(values)} values")
                    if len(values) == detect_expected and not self.allow_detection_only:
                        raise ValueError(f"Detection-only label is not allowed for {label_path}")
                    bbox = values[1:5]
                    keypoints = None
                    if len(values) == pose_expected:
                        keypoints = np.array(values[5:], dtype=np.float32).reshape(13, 3)
                        keypoints[:, 2] = (keypoints[:, 2] > 0).astype(np.float32)
                    samples.append(
                        {
                            "image_path": image_path,
                            "label_path": label_path,
                            "row_idx": row_idx,
                            "bbox_norm": np.array(bbox, dtype=np.float32),
                            "bbox_xyxy": None,
                            "keypoints_norm": keypoints,
                        }
                    )
        if not samples:
            raise RuntimeError(f"No samples found in {labels_dir}")
        return samples

    def _load_sample_image_and_keypoints(self, index):
        sample = self.samples[index]
        image = load_image_ori(sample["image_path"])
        _, image_height, image_width = image.shape
        cx, cy, bw, bh = sample["bbox_norm"]
        bbox_xyxy = _clip_bbox_xyxy(
            [
                (cx - bw / 2.0) * image_width,
                (cy - bh / 2.0) * image_height,
                (cx + bw / 2.0) * image_width,
                (cy + bh / 2.0) * image_height,
            ],
            image_width,
            image_height,
        )
        keypoints = None
        if sample["keypoints_norm"] is not None:
            keypoints = sample["keypoints_norm"].copy()
            keypoints[:, 0] *= image_width
            keypoints[:, 1] *= image_height
        sample = dict(sample)
        sample["bbox_xyxy"] = bbox_xyxy
        sample["keypoints"] = keypoints
        return sample, image, image_width, image_height

    def __getitem__(self, index):
        sample, image, image_width, image_height = self._load_sample_image_and_keypoints(index)
        if sample["keypoints"] is None:
            raise RuntimeError(f"Sample {sample['label_path']}#{sample['row_idx']} has no keypoint labels")
        center, scale = _resolve_bbox(sample, image_width, image_height)
        if center is None:
            raise RuntimeError(f"Sample {sample['label_path']}#{sample['row_idx']} has no valid bbox/keypoints")
        inp = crop_ori(image, center, scale, [self.inp_res, self.inp_res], rot=0)
        inp = color_normalize(inp, self.mean, self.std)
        target, target_weight, meta = _generate_heatmaps(
            sample["keypoints"], center, scale, self.inp_res, self.out_res, self.sigma, self.label_type
        )
        meta["index"] = index
        meta["image_path"] = sample["image_path"]
        meta["label_path"] = sample["label_path"]
        return inp, target, target_weight, meta


class FlyUltralyticsMTDataset(BaseFlyUltralyticsDataset):
    allow_detection_only = True

    def __init__(self, is_train=True, transforms_stu=None, transforms_tea=None, k=1, **kwargs):
        self.transforms_stu = transforms_stu
        self.transforms_tea = transforms_tea
        self.k = k
        super(FlyUltralyticsMTDataset, self).__init__(is_train=is_train, **kwargs)

    def __getitem__(self, index):
        sample, image, image_width, image_height = self._load_sample_image_and_keypoints(index)
        center, scale = _resolve_bbox(sample, image_width, image_height)
        if center is None:
            raise RuntimeError(f"Sample {sample['label_path']}#{sample['row_idx']} has no valid bbox/keypoints")

        cropped = crop_ori(image, center, scale, [self.inp_res, self.inp_res], rot=0)
        cropped_uint8 = im_to_numpy(cropped * 255).astype(np.uint8)
        keypoints_input = np.zeros((13, 3), dtype=np.float32)
        if sample["keypoints"] is not None:
            keypoints_input[:, 2] = sample["keypoints"][:, 2]
            for idx in range(13):
                if sample["keypoints"][idx, 2] > 0:
                    keypoints_input[idx, 0:2] = transform(sample["keypoints"][idx, 0:2] + 1, center, scale, [self.inp_res, self.inp_res], rot=0)

        valid_keypoints = keypoints_input.copy()
        intrinsic_matrix = np.zeros((3, 3), dtype=np.float32)
        student_image = Image.fromarray(cropped_uint8)
        student_image, student_data = self.transforms_stu(student_image, keypoint2d=valid_keypoints[:, :2], intrinsic_matrix=intrinsic_matrix)
        pts_stu = torch.tensor(student_data["keypoint2d"], dtype=torch.float32)
        image_stu = color_normalize(student_image, self.mean, self.std)

        target_ori = torch.zeros(13, self.out_res, self.out_res)
        target_stu = torch.zeros(13, self.out_res, self.out_res)
        target_weight_ori = torch.tensor(keypoints_input[:, 2], dtype=torch.float32).view(13, 1)
        target_weight_stu = torch.tensor(keypoints_input[:, 2], dtype=torch.float32).view(13, 1)
        tpts_ori = torch.tensor(keypoints_input, dtype=torch.float32)
        tpts_stu = torch.cat([pts_stu, torch.tensor(keypoints_input[:, 2:3], dtype=torch.float32)], dim=1)
        tpts_inpres_stu = pts_stu.clone()

        for idx in range(13):
            if target_weight_ori[idx, 0] > 0:
                target_ori[idx], vis_ori = draw_labelmap_ori(target_ori[idx], tpts_ori[idx] * self.out_res / self.inp_res - 1, self.sigma, type=self.label_type)
                target_weight_ori[idx, 0] *= vis_ori
            if target_weight_stu[idx, 0] > 0:
                target_stu[idx], vis_stu = draw_labelmap_ori(
                    target_stu[idx], tpts_stu[idx] * self.out_res / self.inp_res - 1, self.sigma, type=self.label_type
                )
                target_weight_stu[idx, 0] *= vis_stu

        meta_stu = {
            "index": index,
            "center": center,
            "scale": scale,
            "aug_param_stu": student_data["aug_param"],
            "target_ori": target_ori,
            "pts": pts_stu,
            "tpts": tpts_stu,
            "keypoint2d": tpts_inpres_stu,
            "target_weight_ori": target_weight_ori,
            "image_path": sample["image_path"],
            "label_path": sample["label_path"],
        }

        images_tea = []
        targets_tea = []
        target_weights_tea = []
        metas_tea = []
        for _ in range(self.k):
            teacher_image = Image.fromarray(cropped_uint8)
            teacher_image, teacher_data = self.transforms_tea(
                teacher_image, keypoint2d=valid_keypoints[:, :2], intrinsic_matrix=intrinsic_matrix
            )
            pts_tea = torch.tensor(teacher_data["keypoint2d"], dtype=torch.float32)
            image_tea = color_normalize(teacher_image, self.mean, self.std)
            target_tea = torch.zeros(13, self.out_res, self.out_res)
            target_weight_tea = torch.tensor(keypoints_input[:, 2], dtype=torch.float32).view(13, 1)
            tpts_tea = torch.cat([pts_tea, torch.tensor(keypoints_input[:, 2:3], dtype=torch.float32)], dim=1)
            tpts_inpres_tea = pts_tea.clone()
            for idx in range(13):
                if target_weight_tea[idx, 0] > 0:
                    target_tea[idx], vis_tea = draw_labelmap_ori(
                        target_tea[idx], tpts_tea[idx] * self.out_res / self.inp_res - 1, self.sigma, type=self.label_type
                    )
                    target_weight_tea[idx, 0] *= vis_tea
            meta_tea = {
                "index": index,
                "center": center,
                "scale": scale,
                "aug_param_tea": teacher_data["aug_param"],
                "pts": pts_tea,
                "tpts": tpts_tea,
                "keypoint2d": tpts_inpres_tea,
                "image_path": sample["image_path"],
                "label_path": sample["label_path"],
            }
            images_tea.append(image_tea)
            targets_tea.append(target_tea)
            target_weights_tea.append(target_weight_tea)
            metas_tea.append(meta_tea)

        return image_stu, target_stu, target_weight_stu, meta_stu, images_tea, targets_tea, target_weights_tea, metas_tea


class FlyUltralyticsSourceDataset(BaseFlyUltralyticsDataset):
    yaml_arg = "source_yaml"
    split_key = "train"


class FlyUltralyticsSourceValDataset(BaseFlyUltralyticsDataset):
    yaml_arg = "source_yaml"

    def __init__(self, is_train=True, **kwargs):
        self.split_key = "train" if is_train else kwargs.get("source_eval_split", "val")
        super(FlyUltralyticsSourceValDataset, self).__init__(is_train=is_train, **kwargs)


class FlyUltralyticsTargetDataset(BaseFlyUltralyticsDataset):
    yaml_arg = "target_yaml"

    def __init__(self, is_train=True, **kwargs):
        self.split_key = "train" if is_train else kwargs.get("eval_split", "test")
        super(FlyUltralyticsTargetDataset, self).__init__(is_train=is_train, **kwargs)


class FlyUltralyticsTargetMTDataset(FlyUltralyticsMTDataset):
    yaml_arg = "target_yaml"
    split_key = "train"
