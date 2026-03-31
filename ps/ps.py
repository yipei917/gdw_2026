# -*- coding: utf-8 -*-
"""
PS 双阶段引脚：检测 2 个引脚 + 分类（128×128），输出每张图 OK/NG 引脚数。
由 ps_1023_pin_api_service 推理逻辑迁移，无 HTTP 服务。
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
from ultralytics import YOLO

_SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CUT_MODEL = str(_SCRIPT_DIR / "cut.pt")
DEFAULT_CLASSIFY_MODEL = str(_SCRIPT_DIR / "classify.pt")


def rotate_image_to_vertical(image: Any) -> Tuple[Any, bool]:
    h, w = image.shape[:2]
    if w > h:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE), True
    return image, False


def detect_pins(
    model: YOLO, image: Any, conf_threshold: float, device: str
) -> Tuple[List[Dict], Any]:
    """返回检测列表 + 带框可视化图（在竖直图上绘制）。"""
    results = model.predict(
        image,
        conf=conf_threshold,
        verbose=False,
        device=device,
    )
    detections = []
    vis = image.copy()
    if results[0].boxes is not None:
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            xi1, yi1, xi2, yi2 = int(x1), int(y1), int(x2), int(y2)
            detections.append(
                {
                    "bbox": [xi1, yi1, xi2, yi2],
                    "conf": float(box.conf[0]),
                    "cls": int(box.cls[0]),
                }
            )
            cv2.rectangle(vis, (xi1, yi1), (xi2, yi2), (0, 255, 0), 2)
            cv2.putText(
                vis,
                f"{float(box.conf[0]):.2f}",
                (xi1, max(0, yi1 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1,
            )
    return detections, vis


def cut_pin_from_image(image: Any, bbox: List[int]) -> Any:
    x1, y1, x2, y2 = bbox
    h, w = image.shape[:2]
    pin_crop = image[y1:y2, x1:x2]
    pin_center_y = (y1 + y2) / 2
    if pin_center_y > h / 2:
        pin_crop = cv2.rotate(pin_crop, cv2.ROTATE_180)
    return cv2.resize(pin_crop, (128, 128))


def classify_pin(
    pin_model: YOLO, pin_image: Any, conf_classify: float, device: str
) -> Tuple[str, float]:
    results = pin_model.predict(pin_image, verbose=False, device=device)
    if results[0].boxes is None or len(results[0].boxes) == 0:
        return "ng", 0.0
    best = max(results[0].boxes, key=lambda b: float(b.conf[0]))
    conf = float(best.conf[0])
    cls = int(best.cls[0])
    class_name = results[0].names[cls]
    if conf > conf_classify:
        return class_name, conf
    return "ng", conf


def process_one_image(
    image_path: Path,
    cut_model: YOLO,
    classify_model: YOLO,
    conf_cut: float,
    conf_classify: float,
    device: str,
) -> Dict:
    out = {
        "original_filename": image_path.name,
        "detected_pin_count": 0,
        "ok_pins": 0,
        "ng_pins": 0,
        "was_rotated": False,
        "reason": "",
        "annotated_image": None,
    }
    image = cv2.imread(str(image_path))
    if image is None:
        out["reason"] = "无法读取图片"
        return out

    vertical_image, was_rotated = rotate_image_to_vertical(image)
    out["was_rotated"] = was_rotated

    detections, annotated = detect_pins(cut_model, vertical_image, conf_cut, device)
    out["detected_pin_count"] = len(detections)
    out["annotated_image"] = annotated

    if len(detections) != 2:
        out["ok_pins"] = 0
        out["ng_pins"] = 0
        out["reason"] = f"引脚数不为 2（检测到 {len(detections)} 个）"
        return out

    classes = []
    for i, detection in enumerate(detections):
        pin_img = cut_pin_from_image(vertical_image, detection["bbox"])
        cls_name, _ = classify_pin(classify_model, pin_img, conf_classify, device)
        classes.append(cls_name)

    ok_n = sum(1 for c in classes if c == "ok")
    out["ok_pins"] = ok_n
    out["ng_pins"] = 2 - ok_n
    out["reason"] = "已对 2 个引脚分类"
    return out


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
    parser = argparse.ArgumentParser(description="PS 引脚检测 + 分类（输出 OK/NG 引脚数）")
    parser.add_argument("--input", required=True, help="单张图片或目录（递归）")
    parser.add_argument("--ctmd", default=DEFAULT_CUT_MODEL, help="检测模型")
    parser.add_argument("--ckmd", default=DEFAULT_CLASSIFY_MODEL, help="分类模型")
    parser.add_argument("--output", default=None, help="保存标注图与 JSON 的根目录")
    parser.add_argument("--name", default="run", help="输出子目录名")
    parser.add_argument("--conf1", type=float, default=0.80, help="检测置信度")
    parser.add_argument("--conf2", type=float, default=0.50, help="分类置信度阈值")
    parser.add_argument("--device", default="0", help="cpu 或 GPU 编号")
    parser.add_argument(
        "--extensions",
        nargs="+",
        default=[".jpg", ".jpeg", ".png", ".bmp"],
        help="图片扩展名",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.ctmd):
        raise FileNotFoundError(f"检测模型不存在: {args.ctmd}")
    if not os.path.isfile(args.ckmd):
        raise FileNotFoundError(f"分类模型不存在: {args.ckmd}")
    inp = Path(args.input)
    if not inp.exists():
        raise FileNotFoundError(f"输入不存在: {args.input}")

    paths = collect_images(inp, args.extensions)
    if not paths:
        raise ValueError(f"未找到图片: {args.input}")

    out_dir = None
    if args.output:
        out_dir = Path(args.output) / args.name
        out_dir.mkdir(parents=True, exist_ok=True)

    print(f"加载检测模型: {args.ctmd}")
    cut_model = YOLO(args.ctmd)
    print(f"加载分类模型: {args.ckmd}")
    classify_model = YOLO(args.ckmd)

    per_image = []
    total_ok = 0
    total_ng = 0

    for p in paths:
        print(f"\n{'='*60}\n处理: {p.name}")
        r = process_one_image(
            p, cut_model, classify_model, args.conf1, args.conf2, args.device
        )
        per_image.append(
            {
                "original_filename": r["original_filename"],
                "detected_pin_count": r["detected_pin_count"],
                "ok_pins": r["ok_pins"],
                "ng_pins": r["ng_pins"],
                "was_rotated": r["was_rotated"],
                "reason": r["reason"],
            }
        )
        total_ok += r["ok_pins"]
        total_ng += r["ng_pins"]
        print(f"  检测引脚数: {r['detected_pin_count']}, OK: {r['ok_pins']}, NG: {r['ng_pins']}")
        print(f"  {r['reason']}")

        if out_dir and r["annotated_image"] is not None:
            cv2.imwrite(str(out_dir / f"annotated_{r['original_filename']}"), r["annotated_image"])

    summary = {
        "image_count": len(paths),
        "total_ok_pins": total_ok,
        "total_ng_pins": total_ng,
        "per_image": per_image,
    }
    print(f"\n{'='*60}\n汇总\n  图片数: {len(paths)}\n  OK 引脚合计: {total_ok}\n  NG 引脚合计: {total_ng}")
    if out_dir:
        jp = out_dir / "ps_pin_counts.json"
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"结果已写入: {jp}")


if __name__ == "__main__":
    main()
