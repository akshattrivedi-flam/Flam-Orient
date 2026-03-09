import random
from typing import Dict, List, Optional, Tuple

import gradio as gr
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFilter
from huggingface_hub import hf_hub_download
from transformers import AutoImageProcessor

from paths import DINO_LARGE
from render.core import Mat4d, Vec3d, Vec4d, look_at, perspective_project
from vision_tower import DINOv2_MLP


save_path = "./"
device = "cpu"

ckpt_path = hf_hub_download(
    repo_id="Viglong/Orient-Anything",
    filename="ronormsigma1/dino_weight.pt",
    repo_type="model",
    cache_dir=save_path,
)
print(ckpt_path)

dino = DINOv2_MLP(
    dino_mode="large",
    in_dim=1024,
    out_dim=360 + 180 + 360 + 2,
    evaluate=True,
    mask_dino=False,
    frozen_back=False,
)
dino.eval()
print("model create")
dino.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
dino = dino.to(device)
print("weight loaded")
val_preprocess = AutoImageProcessor.from_pretrained(DINO_LARGE, cache_dir=save_path)

_rembg_module = None


def _get_rembg():
    global _rembg_module
    if _rembg_module is None:
        import rembg

        _rembg_module = rembg
    return _rembg_module


def _remove_background(image: Image.Image):
    return _get_rembg().remove(image)


def _resize_foreground(image: Image.Image, ratio: float) -> Image.Image:
    image_np = np.array(image)
    assert image_np.shape[-1] == 4
    alpha = np.where(image_np[..., 3] > 0)
    y1, y2, x1, x2 = alpha[0].min(), alpha[0].max(), alpha[1].min(), alpha[1].max()
    fg = image_np[y1:y2, x1:x2]
    size = max(fg.shape[0], fg.shape[1])
    ph0, pw0 = (size - fg.shape[0]) // 2, (size - fg.shape[1]) // 2
    ph1, pw1 = size - fg.shape[0] - ph0, size - fg.shape[1] - pw0
    new_image = np.pad(
        fg,
        ((ph0, ph1), (pw0, pw1), (0, 0)),
        mode="constant",
        constant_values=((0, 0), (0, 0), (0, 0)),
    )
    new_size = int(new_image.shape[0] / ratio)
    ph0, pw0 = (new_size - size) // 2, (new_size - size) // 2
    ph1, pw1 = new_size - size - ph0, new_size - size - pw0
    new_image = np.pad(
        new_image,
        ((ph0, ph1), (pw0, pw1), (0, 0)),
        mode="constant",
        constant_values=((0, 0), (0, 0), (0, 0)),
    )
    return Image.fromarray(new_image)


def background_preprocess(input_image: Image.Image, do_remove_background: bool) -> Image.Image:
    if do_remove_background:
        input_image = _remove_background(input_image)
        input_image = _resize_foreground(input_image, 0.85)
    return input_image


def get_crop_images(img: Image.Image, num: int = 3):
    cropped_images = []
    width, height = img.size
    for _ in range(num):
        crop_width = random.randint(int(width * 0.8), int(width * 0.95))
        crop_height = random.randint(int(height * 0.8), int(height * 0.95))
        left = random.randint(0, width - crop_width)
        top = random.randint(0, height - crop_height)
        cropped_images.append(img.crop((left, top, left + crop_width, top + crop_height)))
    return cropped_images


def remove_outliers_and_average(tensor: torch.Tensor, threshold: float = 1.5):
    q1 = torch.quantile(tensor, 0.25)
    q3 = torch.quantile(tensor, 0.75)
    iqr = q3 - q1
    lower_bound = q1 - threshold * iqr
    upper_bound = q3 + threshold * iqr
    non_outliers = tensor[(tensor >= lower_bound) & (tensor <= upper_bound)]
    if len(non_outliers) == 0:
        return tensor.mean().item()
    return non_outliers.mean().item()


def remove_outliers_and_average_circular(tensor: torch.Tensor, threshold: float = 1.5):
    radians = tensor * torch.pi / 180.0
    x_coords = torch.cos(radians)
    y_coords = torch.sin(radians)
    mean_x = torch.mean(x_coords)
    mean_y = torch.mean(y_coords)
    differences = torch.sqrt((x_coords - mean_x) ** 2 + (y_coords - mean_y) ** 2)
    q1 = torch.quantile(differences, 0.25)
    q3 = torch.quantile(differences, 0.75)
    iqr = q3 - q1
    lower_bound = q1 - threshold * iqr
    upper_bound = q3 + threshold * iqr
    non_outliers = tensor[(differences >= lower_bound) & (differences <= upper_bound)]
    if len(non_outliers) == 0:
        mean_angle = torch.atan2(mean_y, mean_x) * 180.0 / torch.pi
        return (mean_angle + 360) % 360
    radians = non_outliers * torch.pi / 180.0
    mean_x = torch.mean(torch.cos(radians))
    mean_y = torch.mean(torch.sin(radians))
    mean_angle = torch.atan2(mean_y, mean_x) * 180.0 / torch.pi
    return (mean_angle + 360) % 360


def get_3angle(image: Image.Image, dino, val_preprocess, model_device: str):
    image_inputs = val_preprocess(images=image)
    image_inputs["pixel_values"] = torch.from_numpy(np.array(image_inputs["pixel_values"])).to(model_device)
    with torch.no_grad():
        dino_pred = dino(image_inputs)
    gaus_ax_pred = torch.argmax(dino_pred[:, 0:360], dim=-1)
    gaus_pl_pred = torch.argmax(dino_pred[:, 360 : 360 + 180], dim=-1)
    gaus_ro_pred = torch.argmax(dino_pred[:, 360 + 180 : 360 + 180 + 360], dim=-1)
    confidence = F.softmax(dino_pred[:, -2:], dim=-1)[0][0]
    angles = torch.zeros(4)
    angles[0] = gaus_ax_pred
    angles[1] = gaus_pl_pred - 90
    angles[2] = gaus_ro_pred - 180
    angles[3] = confidence
    return angles


def get_3angle_infer_aug(origin_img: Image.Image, rm_bkg_img: Image.Image, dino, val_preprocess, model_device: str):
    image = get_crop_images(origin_img, num=3) + get_crop_images(rm_bkg_img, num=3)
    image_inputs = val_preprocess(images=image)
    image_inputs["pixel_values"] = torch.from_numpy(np.array(image_inputs["pixel_values"])).to(model_device)
    with torch.no_grad():
        dino_pred = dino(image_inputs)
    gaus_ax_pred = torch.argmax(dino_pred[:, 0:360], dim=-1).to(torch.float32)
    gaus_pl_pred = torch.argmax(dino_pred[:, 360 : 360 + 180], dim=-1).to(torch.float32)
    gaus_ro_pred = torch.argmax(dino_pred[:, 360 + 180 : 360 + 180 + 360], dim=-1).to(torch.float32)
    gaus_ax_pred = remove_outliers_and_average_circular(gaus_ax_pred)
    gaus_pl_pred = remove_outliers_and_average(gaus_pl_pred)
    gaus_ro_pred = remove_outliers_and_average(gaus_ro_pred)
    confidence = torch.mean(F.softmax(dino_pred[:, -2:], dim=-1), dim=0)[0]
    angles = torch.zeros(4)
    angles[0] = gaus_ax_pred
    angles[1] = gaus_pl_pred - 90
    angles[2] = gaus_ro_pred - 180
    angles[3] = confidence
    return angles


def _project_point(point_xyz: Tuple[float, float, float], cam_loc: Tuple[float, float, float], width: int, height: int):
    model_matrix = Mat4d([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    view_matrix = look_at(Vec3d(cam_loc[0], cam_loc[1], cam_loc[2]), Vec3d(0, 0, 0))
    projection_matrix = perspective_project(0.5, 0.5, 3, 1000)

    v = Vec4d(point_xyz[0], point_xyz[1], point_xyz[2], 1)
    clip = projection_matrix * view_matrix * model_matrix * v
    clip_value = clip.value
    w = clip_value[3, 0]
    ndc_x = clip_value[0, 0] / w
    ndc_y = clip_value[1, 0] / w
    x = width * 0.5 * ndc_x + width * 0.5
    y = height * 0.5 * ndc_y + height * 0.5
    return np.array([float(x), float(y)], dtype=np.float32)


def _rotate_2d_points(points: np.ndarray, degrees: float, center: Tuple[float, float]) -> np.ndarray:
    rad = np.radians(degrees)
    c = float(np.cos(rad))
    s = float(np.sin(rad))
    cx, cy = center
    shifted = points - np.array([cx, cy], dtype=np.float32)
    rot = np.empty_like(shifted)
    rot[:, 0] = c * shifted[:, 0] - s * shifted[:, 1]
    rot[:, 1] = s * shifted[:, 0] + c * shifted[:, 1]
    return rot + np.array([cx, cy], dtype=np.float32)


def _foreground_bbox(img: Image.Image) -> Tuple[int, int, int, int]:
    mask, _ = _foreground_mask_and_weights(img)
    h, w = mask.shape
    ys, xs = np.where(mask)
    if ys.size > 0 and xs.size > 0:
        # Robust bounds: ignore fringe/outlier pixels near edges.
        x0 = int(np.floor(np.percentile(xs, 2.0)))
        x1 = int(np.ceil(np.percentile(xs, 98.0)))
        y0 = int(np.floor(np.percentile(ys, 1.0)))
        y1 = int(np.ceil(np.percentile(ys, 99.0)))
        x0 = max(0, min(w - 1, x0))
        x1 = max(0, min(w - 1, x1))
        y0 = max(0, min(h - 1, y0))
        y1 = max(0, min(h - 1, y1))
        if x1 <= x0 or y1 <= y0:
            return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())
        return x0, y0, x1, y1
    return 0, 0, w - 1, h - 1


def _foreground_center(img: Image.Image) -> np.ndarray:
    mask, weights = _foreground_mask_and_weights(img)
    h, w = mask.shape
    ys, xs = np.where(mask)
    if ys.size > 0 and xs.size > 0:
        ws = weights[ys, xs]
        denom = float(np.sum(ws))
        if denom > 1e-6:
            cx = float(np.sum(xs * ws) / denom)
            cy = float(np.sum(ys * ws) / denom)
            return np.array([cx, cy], dtype=np.float32)
    return np.array([w / 2.0, h / 2.0], dtype=np.float32)


def _foreground_mask_and_weights(img: Image.Image):
    arr = np.array(img)
    h, w = arr.shape[:2]

    if img.mode == "RGBA" and arr.shape[-1] == 4:
        alpha = arr[:, :, 3].astype(np.float32)
        mask = alpha > 12
        return mask, np.clip(alpha, 1.0, 255.0)

    rgb = np.array(img.convert("RGB"), dtype=np.float32)
    b = max(2, min(h, w) // 20)
    border = np.concatenate(
        [rgb[:b, :, :].reshape(-1, 3), rgb[-b:, :, :].reshape(-1, 3), rgb[:, :b, :].reshape(-1, 3), rgb[:, -b:, :].reshape(-1, 3)],
        axis=0,
    )
    bg_color = np.median(border, axis=0)
    color_dist = np.linalg.norm(rgb - bg_color[None, None, :], axis=2)

    p60 = float(np.percentile(color_dist, 60))
    p90 = float(np.percentile(color_dist, 90))
    threshold = max(12.0, p60 + 0.35 * (p90 - p60))
    mask = color_dist > threshold

    # Clean small holes/fragments in the estimated mask.
    mask_img = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
    mask_img = mask_img.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    mask = np.array(mask_img) > 0

    fg_ratio = float(np.mean(mask))
    if fg_ratio < 0.01 or fg_ratio > 0.97:
        # Fallback to luminance-based separation if color distance is uninformative.
        gray = (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)
        border_gray = np.concatenate(
            [gray[:b, :].reshape(-1), gray[-b:, :].reshape(-1), gray[:, :b].reshape(-1), gray[:, -b:].reshape(-1)], axis=0
        )
        bg_gray = float(np.median(border_gray))
        gray_dist = np.abs(gray - bg_gray)
        gthr = max(8.0, float(np.percentile(gray_dist, 85)))
        mask = gray_dist > gthr
        mask_img = Image.fromarray((mask.astype(np.uint8) * 255), mode="L")
        mask_img = mask_img.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
        mask = np.array(mask_img) > 0

    if not np.any(mask):
        mask = np.ones((h, w), dtype=bool)
    return mask, np.clip(color_dist, 1.0, None).astype(np.float32)


def _oriented_box_points(
    draw_img: Image.Image,
    azimuth_deg: float,
    polar_deg: float,
    rotation_deg: float,
    geometry_img: Optional[Image.Image] = None,
) -> Dict[int, Tuple[int, int]]:
    ref_img = geometry_img if geometry_img is not None else draw_img
    x0, y0, x1, y1 = _foreground_bbox(ref_img)
    bw = max(8.0, float(x1 - x0 + 1))
    bh = max(8.0, float(y1 - y0 + 1))
    target_center = _foreground_center(ref_img)

    def _normalize(v: np.ndarray) -> np.ndarray:
        n = float(np.linalg.norm(v))
        if n < 1e-6:
            return np.array([1.0, 0.0], dtype=np.float32)
        return (v / n).astype(np.float32)

    # Stable 2D projected axes from predicted pose.
    phi = np.radians(azimuth_deg)
    theta = np.radians(float(np.clip(polar_deg, -75.0, 75.0)))
    gamma = np.radians(-rotation_deg)
    ax_x = np.array(
        [
            -1 * np.sin(phi) * np.cos(gamma) - np.cos(phi) * np.sin(theta) * np.sin(gamma),
            np.sin(phi) * np.sin(gamma) - np.cos(phi) * np.sin(theta) * np.cos(gamma),
        ],
        dtype=np.float32,
    )
    ax_y = np.array(
        [
            -1 * np.cos(phi) * np.cos(gamma) + np.sin(phi) * np.sin(theta) * np.sin(gamma),
            np.cos(phi) * np.sin(gamma) + np.sin(phi) * np.sin(theta) * np.cos(gamma),
        ],
        dtype=np.float32,
    )
    ax_z = np.array([np.cos(theta) * np.sin(gamma), np.cos(theta) * np.cos(gamma)], dtype=np.float32)

    # Convert to image coords (y down).
    basis = [_normalize(np.array([ax_x[0], -ax_x[1]], dtype=np.float32)),
             _normalize(np.array([ax_y[0], -ax_y[1]], dtype=np.float32)),
             _normalize(np.array([ax_z[0], -ax_z[1]], dtype=np.float32))]

    # Choose vertical axis by largest absolute y component.
    vidx = int(np.argmax([abs(float(b[1])) for b in basis]))
    vdir = basis[vidx]
    if abs(float(vdir[1])) < 0.35:
        vdir = np.array([0.0, 1.0], dtype=np.float32)
    else:
        vdir = vdir * (1.0 if float(vdir[1]) > 0 else -1.0)

    remain = [i for i in range(3) if i != vidx]
    hidx = remain[int(np.argmax([abs(float(basis[i][0])) for i in remain]))]
    didx = remain[1] if remain[0] == hidx else remain[0]
    hdir = basis[hidx] * (1.0 if float(basis[hidx][0]) > 0 else -1.0)
    ddir = basis[didx]

    # Fit tightly to silhouette.
    half_h = 0.50 * bh
    half_w = 0.49 * bw
    # Depth from pose and object slenderness. Cans should have shallow depth.
    slender = bh / max(bw, 1e-6)
    depth_factor = 0.18 if slender > 1.6 else 0.26
    depth = depth_factor * half_w * (0.6 + 0.4 * abs(float(np.cos(phi))))

    center = target_center.astype(np.float32)
    signs = [
        (-1.0, -1.0, -1.0),
        (+1.0, -1.0, -1.0),
        (+1.0, +1.0, -1.0),
        (-1.0, +1.0, -1.0),
        (-1.0, -1.0, +1.0),
        (+1.0, -1.0, +1.0),
        (+1.0, +1.0, +1.0),
        (-1.0, +1.0, +1.0),
    ]
    mapped_corners = []
    for sx, sy, sz in signs:
        p = center + sx * half_w * hdir + sy * half_h * vdir + sz * depth * ddir
        mapped_corners.append(p)
    mapped_corners = np.array(mapped_corners, dtype=np.float32)

    points: Dict[int, Tuple[int, int]] = {
        0: (int(round(float(target_center[0]))), int(round(float(target_center[1]))))
    }
    for idx in range(8):
        p = mapped_corners[idx]
        points[idx + 1] = (int(round(float(p[0]))), int(round(float(p[1]))))
    return points


def _draw_box_and_points(img: Image.Image, points: Dict[int, Tuple[int, int]]) -> Image.Image:
    base = img.convert("RGBA")
    draw = ImageDraw.Draw(base)

    edges = [
        (1, 2), (2, 3), (3, 4), (4, 1),
        (5, 6), (6, 7), (7, 8), (8, 5),
        (1, 5), (2, 6), (3, 7), (4, 8),
    ]

    for a, b in edges:
        draw.line([points[a], points[b]], fill=(0, 255, 0, 255), width=3)

    for i in range(9):
        x, y = points[i]
        r = 5 if i == 0 else 4
        color = (255, 64, 64, 255) if i == 0 else (0, 128, 255, 255)
        draw.ellipse((x - r, y - r, x + r, y + r), fill=color)
        draw.text((x + 6, y - 6), str(i), fill=(255, 255, 255, 255))

    return base.convert("RGB")


def infer_bbox_keypoints(img, do_rm_bkg, do_infer_aug):
    origin_img = Image.fromarray(img)

    rm_bkg_img = background_preprocess(origin_img, do_rm_bkg)
    # Always compute a background-removed reference for stable geometry/pose.
    try:
        geometry_img = background_preprocess(origin_img, True)
    except Exception:
        geometry_img = origin_img

    # Pose estimation is more stable when background clutter is high.
    # Even if user keeps background in output, evaluate both paths and keep the
    # higher-confidence pose.
    if do_infer_aug:
        angles_bg_removed = get_3angle_infer_aug(origin_img, geometry_img, dino, val_preprocess, device)
        angles_original = get_3angle_infer_aug(origin_img, origin_img, dino, val_preprocess, device)
    else:
        angles_bg_removed = get_3angle(geometry_img, dino, val_preprocess, device)
        angles_original = get_3angle(origin_img, dino, val_preprocess, device)

    # Prefer bg-removed pose unless it is clearly weak.
    angles = angles_bg_removed if float(angles_bg_removed[3]) >= 0.30 else angles_original

    azimuth = float(angles[0])
    polar = float(angles[1])
    rotation = float(angles[2])
    confidence = float(angles[3])

    if confidence > 0.5:
        target_img = rm_bkg_img if do_rm_bkg else origin_img
        points = _oriented_box_points(target_img, azimuth, polar, rotation, geometry_img=geometry_img)
        res_img = _draw_box_and_points(target_img, points)
    else:
        points = {i: None for i in range(9)}
        res_img = np.array(origin_img)

    point_payload: Dict[str, Optional[List[int]]] = {
        str(k): (list(v) if v is not None else None) for k, v in points.items()
    }

    return [
        res_img,
        point_payload,
        round(azimuth, 2),
        round(polar, 2),
        round(rotation, 2),
        round(confidence, 2),
    ]


server = gr.Interface(
    flagging_mode="never",
    fn=infer_bbox_keypoints,
    api_name=False,
    inputs=[
        gr.Image(height=512, width=512, label="upload your image"),
        gr.Checkbox(label="Remove Background", value=True),
        gr.Checkbox(label="Inference time augmentation", value=False),
    ],
    outputs=[
        gr.Image(height=512, width=512, label="9-keypoint bbox overlay"),
        gr.JSON(label="Keypoints (0=center, 1..8=vertices)"),
        gr.Textbox(lines=1, label="Azimuth(0~360°)"),
        gr.Textbox(lines=1, label="Polar(-90~90°)"),
        gr.Textbox(lines=1, label="Rotation(-90~90°)"),
        gr.Textbox(lines=1, label="Confidence(0~1)"),
    ],
)

try:
    server.launch(show_api=False)
except ValueError as exc:
    if "localhost is not accessible" not in str(exc):
        raise
    server.launch(share=True, show_api=False)
