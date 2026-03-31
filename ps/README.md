# PS 引脚检测与分类

由 `ultralytics/ps_1023_pin_api_service.py` 的推理逻辑迁移而来，形式与 `gdw_2026/sop`、`gdw_2026/sot` 一致：**命令行批处理**，无 HTTP 服务。

## 目录

| 文件 | 说明 |
|------|------|
| `ps.py` | 主程序 |
| `cut.pt` | 引脚检测模型 |
| `classify.pt` | 引脚分类模型（对 128×128 子图） |

权重来源：

- `ps_1023_pin_cut/.../best.pt` → `cut.pt`
- `ps_1023_pin_judge_full/.../best.pt` → `classify.pt`

## 流程

1. 读图后若宽大于高，顺时针旋转 90° 为竖直。
2. 检测模型需检出 **恰好 2 个**引脚框；否则 `ok_pins=0`、`ng_pins=0`，`detected_pin_count` 为实际框数。
3. 对每个引脚裁切；若中心在图像下半部分则旋转 180°，再缩放到 **128×128**，用分类模型判 `ok`/`ng`。

## 依赖

`opencv-python`、`ultralytics`

```bash
conda activate gdw
```

## 用法

```bash
python ps.py --input /path/to/image.jpg
python ps.py --input /path/to/dir --output /tmp/out --name run1
python ps.py --input ./a.jpg --ctmd ./cut.pt --ckmd ./classify.pt --device 0
```

## 参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `--input` | 必填 | 单文件或目录（递归） |
| `--ctmd` | `<本目录>/cut.pt` | 检测模型 |
| `--ckmd` | `<本目录>/classify.pt` | 分类模型 |
| `--conf1` | `0.80` | 检测置信度 |
| `--conf2` | `0.50` | 分类置信度阈值（低于则记为 ng） |
| `--device` | `0` | `cpu` 或 GPU 序号 |
| `--output` / `--name` | 可选 | 写出 `annotated_*.jpg` 与 `ps_pin_counts.json` |

## 输出

- 控制台：每张图的检测引脚数、OK/NG 数及说明。
- 指定 `--output` 时：`ps_pin_counts.json`（含 `total_ok_pins`、`total_ng_pins`、`per_image`）。
