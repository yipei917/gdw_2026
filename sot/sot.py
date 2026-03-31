#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SOT 双阶段：切割模型检测 pinb / pins / mid，分类模型对 pins 裁切图判 ok/ng。
仅输出每张图的 pins OK/NG 数量及汇总（不做混淆矩阵、不按文件名真值分文件夹）。
"""

import argparse
import json
import os
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO

_SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CUT_MODEL = str(_SCRIPT_DIR / "cut.pt")
DEFAULT_CLASSIFY_MODEL = str(_SCRIPT_DIR / "classify.pt")


def crop_and_rotate_box(
    image: np.ndarray, box: np.ndarray, padding: int = 5
) -> Tuple[Optional[np.ndarray], Tuple[int, int, int, int]]:
    """裁切检测框并按长宽比旋转为竖直方向。"""
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    x1_crop = max(0, int(x1 - padding))
    y1_crop = max(0, int(y1 - padding))
    x2_crop = min(w, int(x2 + padding))
    y2_crop = min(h, int(y2 + padding))
    cropped = image[y1_crop:y2_crop, x1_crop:x2_crop]
    if cropped.size == 0:
        return None, (x1_crop, y1_crop, x2_crop, y2_crop)
    crop_h, crop_w = cropped.shape[:2]
    aspect_ratio = crop_h / crop_w if crop_w > 0 else 1.0
    if aspect_ratio >= 1.0:
        result = cropped
    else:
        result = cv2.rotate(cropped, cv2.ROTATE_90_CLOCKWISE)
    return result, (x1_crop, y1_crop, x2_crop, y2_crop)


def classify_pins_crop(
    classify_model: YOLO,
    cropped_image: np.ndarray,
    conf_threshold: float,
    imgsz: int,
    device: str,
) -> Tuple[bool, List[Dict]]:
    """对裁切 pins 图分类；任一类名非 ok 则该引脚为 NG。"""
    try:
        results = classify_model.predict(
            cropped_image,
            conf=conf_threshold,
            imgsz=imgsz,
            verbose=False,
            device=device,
        )
        if not results or len(results) == 0:
            return True, []
        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return True, []
        boxes = result.boxes.xyxy.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()
        class_ids = result.boxes.cls.cpu().numpy().astype(int)
        class_names = [result.names[class_id] for class_id in class_ids]
        detections = []
        for box, conf, class_name in zip(boxes, confs, class_names):
            detections.append({"box": box, "conf": float(conf), "class": class_name})
        has_non_ok = any(cls != "ok" for cls in class_names)
        is_ok = not has_non_ok
        return is_ok, detections
    except Exception as e:
        print(f"    分类失败: {e}")
        return True, []


def draw_stage1_boxes(image: np.ndarray, result) -> np.ndarray:
    """在图上绘制第一阶段检测框。"""
    vis = image.copy()
    if result.boxes is None or len(result.boxes) == 0:
        return vis
    boxes = result.boxes.xyxy.cpu().numpy()
    class_ids = result.boxes.cls.cpu().numpy().astype(int)
    confs = result.boxes.conf.cpu().numpy()
    for box, cid, conf in zip(boxes, class_ids, confs):
        name = result.names[int(cid)]
        x1, y1, x2, y2 = map(int, box)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"{name} {conf:.2f}"
        cv2.putText(
            vis,
            label,
            (x1, max(0, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
        )
    return vis


def process_one_image(
    image_path: Path,
    cut_model: YOLO,
    classify_model: YOLO,
    conf_cut: float,
    conf_classify: float,
    imgsz: int,
    padding: int,
    device: str,
    save_crops: bool,
    crops_dir: Optional[Path],
) -> Dict:
    """
    与 ultralytics/sot_cut_check.py 阶段逻辑一致，返回 ok_pins / ng_pins。
    含 pinb 且结构满足时：原脚本不跑分类，此处记 pins_ok=3, pins_ng=0，classify_applied=false。
    """
    details = {
        "has_pinb": False,
        "pins_count": 0,
        "mid_count": 0,
        "ok_pins": 0,
        "ng_pins": 0,
        "classify_applied": False,
        "reason": "",
    }

    image = cv2.imread(str(image_path))
    if image is None:
        details["reason"] = "无法读取图片"
        return {
            "original_filename": image_path.name,
            **details,
            "annotated_image": None,
        }

    results = cut_model.predict(
        source=str(image_path),
        conf=conf_cut,
        imgsz=imgsz,
        verbose=False,
        device=device,
    )
    annotated = None
    if not results or len(results) == 0:
        details["reason"] = "检测无结果"
        return {
            "original_filename": image_path.name,
            **details,
            "annotated_image": annotated,
        }

    result = results[0]
    annotated = draw_stage1_boxes(image, result)

    if result.boxes is None or len(result.boxes) == 0:
        details["reason"] = "未检测到框"
        return {
            "original_filename": image_path.name,
            **details,
            "annotated_image": annotated,
        }

    boxes = result.boxes.xyxy.cpu().numpy()
    class_ids = result.boxes.cls.cpu().numpy().astype(int)
    class_names = [result.names[class_id] for class_id in class_ids]
    class_counter = Counter(class_names)

    details["has_pinb"] = "pinb" in class_counter
    details["pins_count"] = class_counter.get("pins", 0)
    details["mid_count"] = class_counter.get("mid", 0)

    required_pins = 3
    required_mid = 1
    has_required = details["pins_count"] == required_pins and details["mid_count"] == required_mid

    if details["has_pinb"]:
        if not has_required:
            details["reason"] = (
                f"含 pinb 但组件不齐 (pins:{details['pins_count']}/3, mid:{details['mid_count']}/1)"
            )
            return {
                "original_filename": image_path.name,
                **details,
                "annotated_image": annotated,
            }
        details["classify_applied"] = False
        details["ok_pins"] = 3
        details["ng_pins"] = 0
        details["reason"] = "含 pinb 且组件齐全，跳过逐 pins 分类（与原版一致）"
        return {
            "original_filename": image_path.name,
            **details,
            "annotated_image": annotated,
        }

    if not has_required:
        details["reason"] = (
            f"组件不齐 (pins:{details['pins_count']}/3, mid:{details['mid_count']}/1)"
        )
        return {
            "original_filename": image_path.name,
            **details,
            "annotated_image": annotated,
        }

    pins_indices = [i for i, name in enumerate(class_names) if name == "pins"]
    if len(pins_indices) != required_pins:
        details["reason"] = f"pins 数量不一致: {len(pins_indices)}"
        return {
            "original_filename": image_path.name,
            **details,
            "annotated_image": annotated,
        }

    details["classify_applied"] = True
    pins_results: List[bool] = []

    for idx, pins_idx in enumerate(pins_indices):
        cropped, _ = crop_and_rotate_box(image, boxes[pins_idx], padding)
        if cropped is None or cropped.size == 0:
            pins_results.append(False)
            continue
        if save_crops and crops_dir is not None:
            crop_name = f"{image_path.stem}_pins{idx:02d}.jpg"
            cv2.imwrite(str(crops_dir / crop_name), cropped)
        is_ok, _ = classify_pins_crop(
            classify_model, cropped, conf_classify, imgsz, device
        )
        pins_results.append(is_ok)

    details["ok_pins"] = sum(pins_results)
    details["ng_pins"] = len(pins_results) - details["ok_pins"]
    details["reason"] = "已对 3 个 pins 做分类"
    return {
        "original_filename": image_path.name,
        **details,
        "annotated_image": annotated,
    }


def collect_images(root: Path, extensions: List[str]) -> List[Path]:
    if root.is_file():
        if root.suffix.lower() in [e.lower() for e in extensions]:
            return [root]
        return []
    files = []
    for ext in extensions:
        files.extend(root.rglob(f"*{ext}"))
        files.extend(root.rglob(f"*{ext.upper()}"))
    return sorted(set(files))


def main():
    parser = argparse.ArgumentParser(description="SOT 切割 + pins 分类（仅统计 OK/NG 引脚数）")
    parser.add_argument(
        "--input",
        required=True,
        help="单张图片路径，或图片目录（递归）",
    )
    parser.add_argument("--ctmd", default=DEFAULT_CUT_MODEL, help="切割/检测模型")
    parser.add_argument("--ckmd", default=DEFAULT_CLASSIFY_MODEL, help="pins 分类模型")
    parser.add_argument("--output", default=None, help="可选：保存标注图与 JSON 的根目录")
    parser.add_argument("--name", default="run", help="输出子目录名（与 --output 联用）")
    parser.add_argument("--conf1", type=float, default=0.7, help="检测置信度（默认 0.7，与原版一致）")
    parser.add_argument("--conf2", type=float, default=0.7, help="分类置信度")
    parser.add_argument("--device", default="0", help="cpu 或 GPU 编号")
    parser.add_argument("--imgsz", type=int, default=640, help="推理边长")
    parser.add_argument("--padding", type=int, default=5, help="裁切边距")
    parser.add_argument(
        "--save-crops",
        action="store_true",
        help="在输出目录下保存裁切的 pins（调试）",
    )
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=[".jpg", ".jpeg", ".png", ".bmp"],
        help="支持的扩展名",
    )
    args = parser.parse_args()

    if not os.path.exists(args.ctmd):
        raise FileNotFoundError(f"切割模型不存在: {args.ctmd}")
    if not os.path.exists(args.ckmd):
        raise FileNotFoundError(f"分类模型不存在: {args.ckmd}")

    inp = Path(args.input)
    if not inp.exists():
        raise FileNotFoundError(f"输入不存在: {args.input}")

    image_paths = collect_images(inp, args.extensions)
    if not image_paths:
        raise ValueError(f"未找到图片: {args.input}")

    out_dir = None
    crops_dir = None
    if args.output:
        out_dir = Path(args.output) / args.name
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.save_crops:
            crops_dir = out_dir / "crops"
            crops_dir.mkdir(parents=True, exist_ok=True)

    print(f"加载切割模型: {args.ctmd}")
    cut_model = YOLO(args.ctmd)
    print(f"加载分类模型: {args.ckmd}")
    classify_model = YOLO(args.ckmd)

    per_image = []
    total_ok = 0
    total_ng = 0

    for img_path in tqdm(image_paths, desc="处理"):
        r = process_one_image(
            img_path,
            cut_model,
            classify_model,
            args.conf1,
            args.conf2,
            args.imgsz,
            args.padding,
            args.device,
            args.save_crops,
            crops_dir,
        )
        per_image.append(
            {
                "original_filename": r["original_filename"],
                "pins_count": r["pins_count"],
                "mid_count": r["mid_count"],
                "has_pinb": r["has_pinb"],
                "ok_pins": r["ok_pins"],
                "ng_pins": r["ng_pins"],
                "classify_applied": r["classify_applied"],
                "reason": r["reason"],
            }
        )
        total_ok += r["ok_pins"]
        total_ng += r["ng_pins"]

        if out_dir and r["annotated_image"] is not None:
            cv2.imwrite(
                str(out_dir / f"annotated_{r['original_filename']}"),
                r["annotated_image"],
            )

    summary = {
        "image_count": len(image_paths),
        "total_ok_pins": total_ok,
        "total_ng_pins": total_ng,
        "per_image": per_image,
    }

    print("\n" + "=" * 60)
    print("汇总")
    print(f"  图片数: {len(image_paths)}")
    print(f"  pins OK 合计: {total_ok}")
    print(f"  pins NG 合计: {total_ng}")

    if out_dir:
        json_path = out_dir / "sot_pin_counts.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"结果已写入: {json_path}")


if __name__ == "__main__":
    main()
