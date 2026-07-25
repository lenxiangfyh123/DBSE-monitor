# YOLOv3 单图推理 — Windows 运行指南

> 目标环境与 Drowsiness 共享同一虚拟环境  
> 仅 CPU 推理，不打开摄像头，不连接 MQTT

---

## 资源清单

| # | 文件 | 路径（相对项目根） | 状态 | 用途 |
|---|------|-------------------|------|------|
| 1 | `yolov3.weights` | `YoloV3/weights/yolov3.weights` | ❌ **需手动下载** | YOLOv3 预训练权重（237MB） |
| 2 | `yolov3.cfg` | `YoloV3/config/yolov3.cfg` | ✅ | 模型结构配置 |
| 3 | `coco.names` | `YoloV3/data/coco.names` | ✅ | COCO 80 类别名称 |
| 4 | `models.py` | `YoloV3/models.py` | ✅ | Darknet-53 模型定义 |
| 5 | `utils/utils.py` | `YoloV3/utils/utils.py` | ✅ | NMS、IoU、坐标转换 |
| 6 | `utils/datasets.py` | `YoloV3/utils/datasets.py` | ✅ | 数据加载和预处理 |
| 7 | `utils/parse_config.py` | `YoloV3/utils/parse_config.py` | ✅ | .cfg 文件解析 |
| 8 | 测试图片 | `YoloV3/data/samples/` | ✅ | 9 张测试样本 |
| 9 | `temp-img/` | `YoloV3/temp-img/` | ✅ | 原 notebook.py 摄像头写入目录 |
| 10 | `temp-img-disp/` | `YoloV3/temp-img-disp/` | ✅ | 原 notebook.py 显示输出目录 |
| 11 | `outputs/` | `outputs/` | ⚠️ 自动创建 | 推理结果保存目录（由包装器创建） |

---

## 兼容性判断

当前虚拟环境（Drowsiness 已验证）：

| 包 | 版本 | YOLOv3 兼容性 |
|---|------|-------------|
| torch | 1.13.1 | ✅ 完全兼容 |
| torchvision | 0.14.1 | ✅ 完全兼容 |
| numpy | 1.26.4 | ✅ 完全兼容 |
| opencv-python | 4.9.x | ✅ 完全兼容 |
| Pillow | — | ✅ 任意版本 |
| matplotlib | — | ⚠️ notebook.py 有 import，单图推理不依赖 |
| tqdm | — | ⚠️ 仅 ap_per_class 训练使用，推理不依赖 |

**结论**：当前虚拟环境可以直接使用，不需要创建第二个 venv。

---

## 唯一必须的手动操作

下载 yolov3.weights：

1. 打开浏览器访问：https://pjreddie.com/media/files/yolov3.weights
2. 等待下载完成（约 237MB）
3. 将文件移动到：

```
YoloV3/weights/yolov3.weights
```

---

## 完整操作步骤

```powershell
cd "d:\_718project\DBSE-monitor-master\DBSE-monitor-master"
.\venv\Scripts\Activate.ps1
```

### 步骤 1：环境检查

```powershell
python tools/check_yolov3_environment.py
```

期望所有项 PASS。如果 weights 显示 FAIL，说明还没下载。

### 步骤 2：模型检查

```powershell
python tools/check_yolov3_model.py
```

期望输出：
```
步骤 1：检查权重文件
  [PASS] yolov3.weights: 236.5 MB

步骤 2：导入模型模块
  [PASS] Darknet 导入成功

步骤 3：创建 Darknet 模型（yolov3.cfg）
  [PASS] 模型创建成功，参数量: 61.5M

步骤 4：加载 yolov3.weights
  [PASS] 权重加载成功

步骤 5：CPU 推理测试（虚拟输入）
  输入 shape: (1, 3, 416, 416)
  输出 shape: (1, 10647, 85)
  [PASS] 推理成功
```

### 步骤 3：单图推理

```powershell
python run_yolov3_image.py YoloV3/data/samples/dog.jpg
```

期望输出类似：
```
[输入]  YoloV3/data/samples/dog.jpg
[模型]  加载配置...
[模型]  加载权重...
[模型]  参数量: 61.5M
[类别]  80 个类别
[预处理] 读取图像...
[预处理] 原始尺寸: 768x576
[预处理] 模型输入: 416x416
[预处理] 输入 shape: (1, 3, 416, 416)
[推理]  前向传播...
[结果]  检测到 3 个物体
------------------------------------------------------------
  # 1  dog              conf=0.985  box=( 130, 220, 320, 540)
  # 2  bicycle          conf=0.878  box=( 340,  90, 600, 430)
  # 3  truck            conf=0.806  box=( 580, 120, 760, 310)

[输出]  outputs\yolov3_test.jpg
[完成]
```

结果图片保存在 `outputs/yolov3_test.jpg`。

### 步骤 4：测试其他图片

```powershell
python run_yolov3_image.py YoloV3/data/samples/street.jpg
python run_yolov3_image.py YoloV3/data/samples/person.jpg
```

---

## 成功标准

| 标准 | 判断方式 |
|------|---------|
| 环境检查全部 PASS | 终端输出 `PASS: X  WARN: X  FAIL: 0` |
| 模型检查全部 PASS | 终端输出 `>> 模型准备就绪` |
| 单图推理成功 | 终端输出 `检测到 N 个物体`，列出类别和置信度 |
| 结果图片正确 | 打开 `outputs/yolov3_test.jpg`，图片上有彩色检测框和标签 |

---

## 常见报错

| 报错 | 原因 | 修复 |
|------|------|------|
| `FileNotFoundError: yolov3.weights` | 权重未下载 | 见上方"唯一必须的手动操作" |
| `KeyError: 'module_list'` 或加载权重报错 | .cfg 文件与 .weights 不匹配 | 确认使用项目自带的 yolov3.cfg，非其他地方下载的 |
| `RuntimeError: shape mismatch` | 权重版本不匹配 | 确认是从 pjreddie.com 下载的官方 yolov3.weights |
| 检测到 0 个物体 | 图片中无匹配类别 | 换一张有人/车/动物的图片 |
| CPU 推理很慢（>10 秒） | 正常，61.5M 参数模型 | 需要 GPU 才能实时 |
| 中文乱码或路径错误 | 图片路径含中文或空格 | 使用全英文路径，或将图片放到 YoloV3/data/samples/ |

---

## 与 Drowsiness 环境的关系

- 使用**完全相同的** `venv` 目录
- 共享 torch / opencv / Pillow / numpy 版本
- 不需要额外安装任何包
- 不需要创建 `.venv-yolov3`
