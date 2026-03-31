# SOP 引脚切割与质量检测

本目录提供双阶段流程：**切割模型**定位引脚并裁切、对齐为 640×640；**分类模型**对每个引脚判 OK/NG。脚本只统计**引脚级** OK/NG 数量，不做整图混淆矩阵或按文件名校验期望数量。

## 目录说明

| 文件 | 说明 |
|------|------|
| `sop.py` | 主程序 |
| `cut.pt` | 切割（检测）模型，默认与脚本同目录 |
| `classify.pt` | 引脚质量分类模型，默认与脚本同目录 |

## 环境依赖

- Python 3
- 已安装项目中的 **Ultralytics**（`YOLO`）
- `opencv-python`、`numpy`

示例（conda）：

```bash
conda activate gdw
```

## 用法

```bash
# 单张图片（使用默认 cut.pt / classify.pt）
python sop.py --input /path/to/image.jpg

# 目录（递归扫描 jpg/jpeg/png/bmp）
python sop.py --input /path/to/images

# 指定输出目录：生成标注图与 JSON 汇总
python sop.py --input /path/to/images --output /path/to/out --name myrun

# 指定权重与 GPU
python sop.py --input ./img.jpg --ctmd ./cut.pt --ckmd ./classify.pt --device 0

# CPU
python sop.py --input ./img.jpg --device cpu
```

## 主要参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--input` | （必填） | 单张图片路径，或图片目录 |
| `--ctmd` | `<本目录>/cut.pt` | 切割模型 |
| `--ckmd` | `<本目录>/classify.pt` | 分类/判断模型 |
| `--output` | 无 | 若设置则写入该根目录下的子目录 |
| `--name` | `run` | 与 `--output` 组合为 `output/name/` |
| `--conf1` | `0.5` | 第一阶段检测置信度 |
| `--conf2` | `0.5` | 第二阶段分类置信度 |
| `--iou1` / `--iou2` | `0.45` | 两阶段 NMS IoU |
| `--padding` | `10` | 裁切边距（像素） |
| `--device` | `0` | `cpu` 或 GPU 序号 |
| `--disable-shape-filter` | 否 | 关闭基于长宽比的异常框过滤 |
| `--aspect-ratio-threshold` | `2.0` | 形状过滤长宽比阈值 |

## 输出说明

- **控制台**：每张图打印 `检测到的引脚数`、`OK 引脚数`、`NG 引脚数`；最后打印全部图片的 OK/NG 合计。
- **若指定 `--output`**：
  - `annotated_<原文件名>`：带检测框的标注图；
  - `sop_pin_counts.json`：包含 `image_count`、`total_ok_pins`、`total_ng_pins` 及每张图的 `per_image` 条目（`detected_pin_count`、`ok_pins`、`ng_pins`）。

## 分类规则（第二阶段）

与训练标签一致时：检测框 **class_id == 0** 视为 **OK**，否则为 **NG**；若该引脚无有效检测框，记为 **NG**。

## 流程概要

1. **阶段一**：整图检测引脚 → 可选形状过滤 → 判断布局并旋转裁切 → 拉伸为 640×640。
2. **阶段二**：对每个引脚子图运行分类模型，统计 OK/NG 个数。
