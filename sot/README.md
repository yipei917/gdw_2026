# SOT 引脚切割与分类

本目录对应 `ultralytics/sot_cut_check.py` 的精简迁移：**只做检测 + pins 分类与计数**，不生成混淆矩阵、不按文件名真值分 TP/TN/FP/FN 文件夹。

## 目录说明

| 文件 | 说明 |
|------|------|
| `sot.py` | 主程序 |
| `cut.pt` | 第一阶段检测模型（类别含 `pinb`、`pins`、`mid` 等） |
| `classify.pt` | 第二阶段对裁切后的 `pins` 子图做 ok/ng 检测 |

权重由训练产物复制而来（与原版脚本默认路径一致）：

- `1016_sot_cut/.../best.pt` → `cut.pt`
- `1020_sot_rotate/.../best.pt` → `classify.pt`

## 阶段逻辑（与原版一致）

1. **检测模型**：统计 `pins`、`mid`、`pinb` 等；要求 **3 个 `pins` + 1 个 `mid`** 才进入后续。
2. **含 `pinb` 且结构满足**：原版**不对**三个 `pins` 跑分类，整图按规范视为通过；本脚本输出 **`ok_pins=3`、`ng_pins=0`**，且 `classify_applied=false`（见 JSON）。
3. **不含 `pinb` 且结构满足**：对每个 `pins` 框裁切、旋转后跑分类模型；任一类名非 `ok` 则该引脚计为 NG。

## 环境依赖

- Python 3、`ultralytics`、`opencv-python`、`numpy`、`tqdm`

```bash
conda activate gdw
```

## 用法

```bash
# 单图（默认使用本目录 cut.pt / classify.pt）
python sot.py --input /path/to/image.jpg

# 目录（递归）
python sot.py --input /path/to/folder

# 保存标注图与 JSON
python sot.py --input /path/to/folder --output /path/to/out --name myrun

# 指定权重与设备
python sot.py --input ./a.jpg --ctmd ./cut.pt --ckmd ./classify.pt --device 0

# 调试：保存裁切 pins 到 output/name/crops/
python sot.py --input ./imgs --output ./out --name t1 --save-crops
```

## 主要参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `--input` | 必填 | 单文件或目录 |
| `--ctmd` | `<本目录>/cut.pt` | 检测模型 |
| `--ckmd` | `<本目录>/classify.pt` | 分类模型 |
| `--conf1` | `0.7` | 检测置信度（与原版 `sot_cut_check` 一致） |
| `--conf2` | `0.7` | 分类置信度 |
| `--imgsz` | `640` | 推理尺寸 |
| `--padding` | `5` | 裁切边距 |
| `--device` | `0` | `cpu` 或 GPU 序号 |
| `--output` / `--name` | 可选 | 写出 `annotated_*.jpg` 与 `sot_pin_counts.json` |

## 输出

- **控制台**：汇总 `pins OK 合计` / `pins NG 合计`。
- **`--output` 指定时**：`sot_pin_counts.json`，含每张图的 `pins_count`、`mid_count`、`has_pinb`、`ok_pins`、`ng_pins`、`classify_applied`、`reason`。

## 与 `ultralytics/sot_cut_check.py` 的差异

- 已移除：文件名 `_ok/_ng` 真值、混淆矩阵目录、性能指标报告文本。
- 保留：两阶段判定与 `pinb` 短路行为、裁切旋转与分类规则。
