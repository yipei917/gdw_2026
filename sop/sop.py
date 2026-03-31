# -*- coding: utf-8 -*-
# 双阶段 YOLO 引脚检测：切割 + 质量分类
# 仅统计每张图的 OK 引脚数、NG 引脚数（不做整图 OK/NG、不做混淆矩阵、不要求 ok/ng 数据集目录）

import argparse
import json
import os
import tempfile
from pathlib import Path

import cv2
import numpy as np
from ultralytics.models import YOLO

# 与本脚本同目录的默认权重（cut.pt、classify.pt）
_SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CUT_MODEL = str(_SCRIPT_DIR / "cut.pt")
DEFAULT_CHECK_MODEL = str(_SCRIPT_DIR / "classify.pt")


def filter_abnormal_boxes(boxes_data, aspect_ratio_threshold=2.0, min_boxes=3):
    """基于长宽比过滤异常检测框。"""
    if len(boxes_data) < min_boxes:
        return boxes_data, {"filtered": False, "reason": "boxes_too_few"}

    aspect_ratios = []
    box_info = []

    for i, (original_idx, x1, y1, x2, y2, conf, class_id) in enumerate(boxes_data):
        width = x2 - x1
        height = y2 - y1
        aspect_ratio = max(width, height) / min(width, height) if min(width, height) > 0 else 1.0
        aspect_ratios.append(aspect_ratio)
        box_info.append(
            {
                "index": i,
                "original_data": boxes_data[i],
                "width": width,
                "height": height,
                "aspect_ratio": aspect_ratio,
                "area": width * height,
            }
        )

    aspect_ratios = np.array(aspect_ratios)
    mean_ratio = np.mean(aspect_ratios)
    std_ratio = np.std(aspect_ratios)
    median_ratio = np.median(aspect_ratios)

    print(f"  长宽比统计: 均值={mean_ratio:.2f}, 中位数={median_ratio:.2f}, 标准差={std_ratio:.2f}")

    filtered_indices = []
    outlier_indices = []
    square_threshold = aspect_ratio_threshold

    for i, box in enumerate(box_info):
        is_outlier = False
        outlier_reasons = []
        if box["aspect_ratio"] < square_threshold:
            if len(aspect_ratios) > 1:
                other_ratios = np.array([r for j, r in enumerate(aspect_ratios) if j != i])
                other_mean = np.mean(other_ratios)
                if box["aspect_ratio"] < other_mean * 0.6:
                    is_outlier = True
                    outlier_reasons.append(
                        f"aspect_ratio_too_small({box['aspect_ratio']:.2f}<{other_mean*0.6:.2f})"
                    )
        if is_outlier:
            outlier_indices.append(i)
            print(
                f"    异常框{i}: 长宽比={box['aspect_ratio']:.2f}, "
                f"尺寸={box['width']:.0f}x{box['height']:.0f}, 原因={','.join(outlier_reasons)}"
            )
        else:
            filtered_indices.append(i)

    filtered_boxes_data = [boxes_data[i] for i in filtered_indices]
    filter_info = {
        "filtered": len(outlier_indices) > 0,
        "original_count": len(boxes_data),
        "filtered_count": len(filtered_boxes_data),
        "removed_count": len(outlier_indices),
        "mean_aspect_ratio": float(mean_ratio),
        "std_aspect_ratio": float(std_ratio),
        "outlier_indices": outlier_indices,
        "filter_reason": "aspect_ratio_filtering",
    }

    if filter_info["filtered"]:
        print(
            f"  形状过滤: 原始{filter_info['original_count']}个 -> "
            f"过滤后{filter_info['filtered_count']}个 (移除{filter_info['removed_count']}个异常框)"
        )

    return filtered_boxes_data, filter_info


def determine_image_layout_type(boxes_data, img_width, img_height):
    if not boxes_data:
        return "unknown", 0.0

    horizontal_pins = 0
    vertical_pins = 0
    pin_info = []

    for _, x1, y1, x2, y2, conf, class_id in boxes_data:
        pin_width = x2 - x1
        pin_height = y2 - y1
        aspect_ratio = pin_width / pin_height if pin_height > 0 else 1
        center_x = (x1 + x2) / 2
        center_y = (y1 + y2) / 2
        pin_info.append(
            {
                "aspect_ratio": aspect_ratio,
                "center_x": center_x,
                "center_y": center_y,
                "width": pin_width,
                "height": pin_height,
            }
        )
        if aspect_ratio > 1.2:
            horizontal_pins += 1
        elif aspect_ratio < 0.8:
            vertical_pins += 1

    total_pins = len(boxes_data)
    horizontal_ratio = horizontal_pins / total_pins
    vertical_ratio = vertical_pins / total_pins

    if horizontal_ratio > 0.6:
        layout_type = "horizontal"
        confidence = horizontal_ratio
    elif vertical_ratio > 0.6:
        layout_type = "vertical"
        confidence = vertical_ratio
    else:
        left_side_pins = sum(1 for pin in pin_info if pin["center_x"] < img_width * 0.3)
        right_side_pins = sum(1 for pin in pin_info if pin["center_x"] > img_width * 0.7)
        top_side_pins = sum(1 for pin in pin_info if pin["center_y"] < img_height * 0.3)
        bottom_side_pins = sum(1 for pin in pin_info if pin["center_y"] > img_height * 0.7)
        horizontal_side_pins = left_side_pins + right_side_pins
        vertical_side_pins = top_side_pins + bottom_side_pins
        if horizontal_side_pins > vertical_side_pins:
            layout_type = "horizontal"
            confidence = horizontal_side_pins / total_pins
        else:
            layout_type = "vertical"
            confidence = vertical_side_pins / total_pins

    print(f"  布局判断: {layout_type} (置信度: {confidence:.2f})")
    print(f"  引脚统计: 横向{horizontal_pins}个, 竖向{vertical_pins}个, 总计{total_pins}个")
    return layout_type, confidence


def determine_pin_rotation(x1, y1, x2, y2, img_width, img_height, layout_type):
    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2
    pin_width = x2 - x1
    pin_height = y2 - y1
    aspect_ratio = pin_width / pin_height if pin_height > 0 else 1

    if layout_type == "horizontal":
        if center_x < img_width / 2:
            return 90, f"left_side(ratio:{aspect_ratio:.2f})"
        return 270, f"right_side(ratio:{aspect_ratio:.2f})"
    if layout_type == "vertical":
        if center_y < img_height / 2:
            return 0, f"top_side(ratio:{aspect_ratio:.2f})"
        return 180, f"bottom_side(ratio:{aspect_ratio:.2f})"
    return 0, f"unknown_layout(ratio:{aspect_ratio:.2f})"


def rotate_image(image, angle):
    if angle == 0:
        return image
    if angle == 90:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if angle == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    return image


def resize_to_640x640(image):
    return cv2.resize(image, (640, 640), interpolation=cv2.INTER_LINEAR)


def stage1_cut_detections(
    image_path,
    cut_model,
    padding=10,
    enable_shape_filter=True,
    aspect_ratio_threshold=2.0,
    device="0",
):
    """第一阶段：检测引脚并裁切，旋转对齐，拉伸 640x640。"""
    image = cv2.imread(str(image_path))
    if image is None:
        print(f"错误: 无法读取图片 {image_path}")
        return [], None, {"detected_count": 0, "filter_info": {}}

    img_height, img_width = image.shape[:2]
    filename = Path(image_path).stem
    original_filename = Path(image_path).name

    print(f"\n=== 第一阶段：切割检测 ===")
    print(f"处理: {original_filename}")
    print(f"图片尺寸: {img_width}x{img_height}")
    print(f"置信度阈值: {cut_model.conf}")
    print(f"形状过滤: {'启用' if enable_shape_filter else '禁用'}")

    annotated_image = image.copy()
    results = cut_model.predict(
        source=str(image_path), conf=cut_model.conf, verbose=False, device=device
    )
    result = results[0]

    pin_images_info = []
    detected_count = 0
    filter_info = {"filtered": False}

    if result.boxes is not None and len(result.boxes) > 0:
        valid_boxes = []
        for i, box in enumerate(result.boxes):
            conf = float(box.conf[0])
            if conf >= cut_model.conf:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                class_id = int(box.cls[0])
                valid_boxes.append((i, x1, y1, x2, y2, conf, class_id))

        original_detected_count = len(valid_boxes)
        print(f"置信度过滤后检测到 {original_detected_count} 个引脚 (阈值: {cut_model.conf})")

        if original_detected_count > 0:
            boxes_data = valid_boxes
            boxes_data.sort(key=lambda x: x[5], reverse=True)
            if enable_shape_filter and len(boxes_data) > 2:
                boxes_data, filter_info = filter_abnormal_boxes(
                    boxes_data, aspect_ratio_threshold=aspect_ratio_threshold
                )

            detected_count = len(boxes_data)
            print(f"最终检测数量: {detected_count} 个引脚")

            if detected_count > 0:
                layout_type, _ = determine_image_layout_type(boxes_data, img_width, img_height)
                for idx, (original_idx, x1, y1, x2, y2, conf, class_id) in enumerate(boxes_data):
                    cv2.rectangle(
                        annotated_image,
                        (int(x1), int(y1)),
                        (int(x2), int(y2)),
                        (0, 255, 0),
                        2,
                    )
                    label = f"Pin{idx+1}: {conf:.3f}"
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0]
                    cv2.rectangle(
                        annotated_image,
                        (int(x1), int(y1) - label_size[1] - 10),
                        (int(x1) + label_size[0], int(y1)),
                        (0, 255, 0),
                        -1,
                    )
                    cv2.putText(
                        annotated_image,
                        label,
                        (int(x1), int(y1) - 5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 0, 0),
                        1,
                    )

                    crop_x1 = max(0, int(x1) - padding)
                    crop_y1 = max(0, int(y1) - padding)
                    crop_x2 = min(img_width, int(x2) + padding)
                    crop_y2 = min(img_height, int(y2) + padding)
                    cropped_image = image[crop_y1:crop_y2, crop_x1:crop_x2]
                    rotation_angle, position_info = determine_pin_rotation(
                        x1, y1, x2, y2, img_width, img_height, layout_type
                    )
                    if rotation_angle != 0:
                        cropped_image = rotate_image(cropped_image, rotation_angle)
                    resized_image = resize_to_640x640(cropped_image)
                    pin_filename = f"{filename}_{idx+1}.jpg"
                    pin_images_info.append(
                        {
                            "image": resized_image,
                            "filename": pin_filename,
                            "original_filename": original_filename,
                            "confidence": conf,
                            "position_info": position_info,
                            "rotation_angle": rotation_angle,
                            "original_size": (int(x2 - x1), int(y2 - y1)),
                        }
                    )
                    print(f"  引脚 {idx+1}: {pin_filename}")
    else:
        print("  未检测到引脚")

    stage1_details = {"detected_count": detected_count, "filter_info": filter_info}
    return pin_images_info, annotated_image, stage1_details


def stage2_check_quality(pin_images_info, check_model, device="0"):
    """第二阶段：对 640x640 引脚图做 OK/NG 分类。"""
    print(f"\n=== 第二阶段：质量检测 ===")
    quality_results = []

    for pin_info in pin_images_info:
        pin_image = pin_info["image"]
        pin_filename = pin_info["filename"]
        original_filename = pin_info["original_filename"]

        fd, temp_path = tempfile.mkstemp(suffix=".jpg", prefix="sop_pin_")
        os.close(fd)
        try:
            cv2.imwrite(temp_path, pin_image)
            results = check_model.predict(
                source=temp_path, conf=check_model.conf, verbose=False, device=device
            )
            result = results[0]
            if result.boxes is not None and len(result.boxes) > 0:
                best_box = max(result.boxes, key=lambda x: float(x.conf[0]))
                class_id = int(best_box.cls[0])
                confidence = float(best_box.conf[0])
                quality_class = "OK" if class_id == 0 else "NG"
            else:
                quality_class = "NG"
                confidence = 0.0

            quality_results.append(
                {
                    "pin_filename": pin_filename,
                    "original_filename": original_filename,
                    "quality_class": quality_class,
                    "confidence": confidence,
                    "pin_image": pin_image,
                }
            )
            print(f"  {pin_filename} -> {quality_class} (置信度: {confidence:.3f})")
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

    return quality_results


def process_single_image(
    image_path,
    cut_model,
    check_model,
    padding,
    enable_shape_filter,
    aspect_ratio_threshold,
    device="0",
):
    """处理单张图，返回 ok_pins / ng_pins 计数。"""
    print(f"\n{'='*60}")
    print(f"处理图片: {Path(image_path).name}")

    pin_images_info, annotated_image, stage1_details = stage1_cut_detections(
        image_path,
        cut_model,
        padding,
        enable_shape_filter,
        aspect_ratio_threshold,
        device=device,
    )
    quality_results = []
    if pin_images_info:
        quality_results = stage2_check_quality(pin_images_info, check_model, device=device)

    ok_pins = sum(1 for qr in quality_results if qr["quality_class"] == "OK")
    ng_pins = sum(1 for qr in quality_results if qr["quality_class"] == "NG")

    print(f"\n=== 引脚统计 ===")
    print(f"检测到的引脚数: {stage1_details['detected_count']}")
    print(f"OK 引脚数: {ok_pins}")
    print(f"NG 引脚数: {ng_pins}")

    return {
        "original_filename": Path(image_path).name,
        "detected_pin_count": stage1_details["detected_count"],
        "ok_pins": ok_pins,
        "ng_pins": ng_pins,
        "stage1_details": stage1_details,
        "quality_results": quality_results,
        "annotated_image": annotated_image,
    }


def collect_image_paths(root: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".JPG", ".JPEG", ".PNG", ".BMP"}
    paths = []
    if root.is_file():
        if root.suffix in exts:
            return [root]
        return []
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix in exts:
            paths.append(p)
    return paths


def main():
    parser = argparse.ArgumentParser(description="SOP 引脚切割 + 质量检测（仅输出 OK/NG 引脚数）")
    parser.add_argument(
        "--input",
        required=True,
        help="单张图片路径，或包含多张图片的目录（递归扫描）",
    )
    parser.add_argument("--ctmd", default=DEFAULT_CUT_MODEL, help=f"切割模型 (默认: {DEFAULT_CUT_MODEL})")
    parser.add_argument("--ckmd", default=DEFAULT_CHECK_MODEL, help=f"判断模型 (默认: {DEFAULT_CHECK_MODEL})")
    parser.add_argument("--output", default=None, help="可选：保存标注原图与结果 JSON 的目录")
    parser.add_argument("--name", default="run", help="输出子目录名（与 --output 一起使用）")
    parser.add_argument("--conf1", type=float, default=0.5, help="第一阶段置信度阈值")
    parser.add_argument("--conf2", type=float, default=0.5, help="第二阶段置信度阈值")
    parser.add_argument("--device", default="0", help="设备: cpu 或 GPU 编号")
    parser.add_argument("--padding", type=int, default=10, help="裁切边距像素")
    parser.add_argument("--iou1", type=float, default=0.45, help="第一阶段 NMS IoU")
    parser.add_argument("--iou2", type=float, default=0.45, help="第二阶段 NMS IoU")
    parser.add_argument("--enable-shape-filter", action="store_true", default=True, help="启用形状过滤（默认开）")
    parser.add_argument("--disable-shape-filter", action="store_true", help="禁用形状过滤")
    parser.add_argument("--aspect-ratio-threshold", type=float, default=2.0, help="形状过滤长宽比阈值")
    args = parser.parse_args()

    enable_shape_filter = args.enable_shape_filter and not args.disable_shape_filter

    if not os.path.exists(args.ctmd):
        raise FileNotFoundError(f"切割模型不存在: {args.ctmd}")
    if not os.path.exists(args.ckmd):
        raise FileNotFoundError(f"判断模型不存在: {args.ckmd}")
    inp = Path(args.input)
    if not inp.exists():
        raise FileNotFoundError(f"输入不存在: {args.input}")

    image_paths = collect_image_paths(inp)
    if not image_paths:
        raise ValueError(f"未找到图片: {args.input}")

    out_dir = None
    if args.output:
        out_dir = os.path.join(args.output, args.name)
        os.makedirs(out_dir, exist_ok=True)

    print(f"加载切割模型: {args.ctmd}")
    cut_model = YOLO(args.ctmd)
    cut_model.conf = args.conf1
    cut_model.iou = args.iou1

    print(f"加载判断模型: {args.ckmd}")
    check_model = YOLO(args.ckmd)
    check_model.conf = args.conf2
    check_model.iou = args.iou2

    dev = args.device

    all_results = []
    total_ok = 0
    total_ng = 0

    for img_path in image_paths:
        r = process_single_image(
            img_path,
            cut_model,
            check_model,
            args.padding,
            enable_shape_filter,
            args.aspect_ratio_threshold,
            device=dev,
        )
        # predict 时传 device
        all_results.append(
            {
                "original_filename": r["original_filename"],
                "detected_pin_count": r["detected_pin_count"],
                "ok_pins": r["ok_pins"],
                "ng_pins": r["ng_pins"],
            }
        )
        total_ok += r["ok_pins"]
        total_ng += r["ng_pins"]

        if out_dir and r["annotated_image"] is not None:
            ann_path = os.path.join(out_dir, f"annotated_{r['original_filename']}")
            cv2.imwrite(ann_path, r["annotated_image"])

    summary = {
        "image_count": len(image_paths),
        "total_ok_pins": total_ok,
        "total_ng_pins": total_ng,
        "per_image": all_results,
    }

    print(f"\n{'='*60}")
    print("汇总")
    print(f"  图片数: {len(image_paths)}")
    print(f"  引脚 OK 合计: {total_ok}")
    print(f"  引脚 NG 合计: {total_ng}")

    if out_dir:
        json_path = os.path.join(out_dir, "sop_pin_counts.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        print(f"结果已写入: {json_path}")


if __name__ == "__main__":
    main()
