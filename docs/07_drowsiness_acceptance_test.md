# Drowsiness 疲劳检测 — 验收测试文档

> 测试日期：2026-07-26（待人工填写实际结果）  
> 测试平台：Windows + VSCode + CPU  
> 测试入口：`run_drowsiness.py`（带 DEBUG 模式）

---

## 当前启动命令

```powershell
cd "d:\_718project\DBSE-monitor-master\DBSE-monitor-master"
.\venv\Scripts\Activate.ps1
python run_drowsiness.py
```

> 按 **q** 键安全退出。

### 关闭 DEBUG 模式

编辑 `run_drowsiness.py`，将第 28 行 `DEBUG = True` 改为 `DEBUG = False`。

---

## 环境信息（待填写）

| 项目 | 版本 | 来源命令 |
|------|------|---------|
| Python | `____` | `python --version` |
| OpenCV | `____` | `python -c "import cv2; print(cv2.__version__)"` |
| PyTorch | `____` | `python -c "import torch; print(torch.__version__)"` |
| TorchVision | `____` | `python -c "import torchvision; print(torchvision.__version__)"` |
| NumPy | `____` | `python -c "import numpy; print(numpy.__version__)"` |
| VLC | `____` | `python -c "import vlc; print(vlc.libvlc_get_version().decode())"` |
| 运算设备 | `____` (CPU/CUDA) | 终端启动日志显示 |

---

## 真实运行链路

以下链路基于 `run_drowsiness.py` 实际代码执行路径：

| 步骤 | 对应文件 | 对应函数/行号 | 输入 | 输出 | 运行中是否执行 | 验证方式 |
|------|---------|-------------|------|------|-------------|---------|
| 1. 摄像头采集 | `run_drowsiness.py` | `main()` L157, L208 | 摄像头传感器 | BGR 帧 (h,w,3) | ✅ 是 | 画面有图像 |
| 2. 人脸检测 | `run_drowsiness.py` | `detect_eyes()` L89 | BGR 帧 | faces 列表 | ✅ 是 | 画面有黄色框 |
| 3. 眼睛检测 | `run_drowsiness.py` | `detect_eyes()` L103 | 人脸 ROI | eyes 列表 | ✅ 是 | 画面有绿色框 |
| 4. 眼睛裁剪 | `run_drowsiness.py` | `detect_eyes()` L113 | 眼睛 ROI (BGR) | 裁剪后的 numpy array | ✅ 是 | 终端日志 Eyes>0 |
| 5. resize+灰度+Tensor | `run_drowsiness.py` | `detect_eyes()` L114-116 | BGR eye ROI | Tensor (1,1,24,24) | ✅ 是 | 终端日志显示 Status |
| 6. 模型加载 | `run_drowsiness.py` | `load_resources()` L71-74 | `BlinkModel.t7` | `net.eval()` | ✅ 是（仅一次） | 启动日志 "模型加载成功" |
| 7. 模型推理 | `run_drowsiness.py` | `predict_eye_status()` L124-126 | Tensor (1,1,24,24) | ("Close"/"Open", probs) | ✅ 是 | 终端日志 Status=Close/Open |
| 8. 睁眼/闭眼分类 | `run_drowsiness.py` | `main()` L261 | 所有眼睛推理结果 | any_close = bool | ✅ 是 | 画面显示 Open/Close |
| 9. 连续状态累计 | `run_drowsiness.py` | `main()` L264-272 | 闭眼标志 + 时间戳 | close_elapsed (秒) | ✅ 是 | HUD 显示 Close: X.Xs |
| 10. 报警触发 | `run_drowsiness.py` | `main()` L270-271 | close_elapsed > 1.5 | player.play() | ✅ 是 | 听到 alarm.mp3 |

---

## 功能验收表

| # | 功能项 | 状态 | 备注 |
|---|--------|------|------|
| 1 | 摄像头打开 | ___待人工测试___ | 应看到 `[摄像头] 就绪: WxH` |
| 2 | 人脸检测 | ___待人工测试___ | 正对摄像头时画黄色方框 |
| 3 | 左眼检测 | ___待人工测试___ | 终端 `Eyes=2`，两只眼均有绿框 |
| 4 | 右眼检测 | ___待人工测试___ | 同上 |
| 5 | 模型文件加载 | ___待人工测试___ | 启动日志 `[模型] 加载成功` |
| 6 | 模型推理 | ___待人工测试___ | 终端日志 `Status=Open` 或 `Close` |
| 7 | 睁眼判断 | ___待人工测试___ | 正常睁眼时画面显示 Open（绿色） |
| 8 | 闭眼判断 | ___待人工测试___ | 闭眼时画面显示 Close（橙色） |
| 9 | 连续闭眼累计 | ___待人工测试___ | HUD 显示 `Close: X.Xs`，数字递增 |
| 10 | 声音报警 | ___待人工测试___ | 闭眼 > 1.5s 后听到 alarm.mp3 |
| 11 | 睁眼后恢复 | ___待人工测试___ | 重新睁眼后报警停止、画面恢复 Open |
| 12 | 按 q 退出 | ___待人工测试___ | 窗口关闭、终端打印 `[退出]` 日志 |
| 13 | 摄像头释放 | ___待人工测试___ | 退出后摄像头指示灯熄灭 |

---

## 人工测试方案

### 测试 1：正常睁眼 30 秒

| 项目 | 内容 |
|------|------|
| **操作** | 正对摄像头，保持睁眼 30 秒，不闭眼 |
| **预期结果** | 画面始终显示 Open（绿色），无报警音 |
| **实际结果** | __________________ |

### 测试 2：连续闭眼直到报警

| 项目 | 内容 |
|------|------|
| **操作** | 正对摄像头，持续闭眼 |
| **预期结果** | 1.5s 内 Close → 1.5s 后 DISTRACTED! 红色警告 + 报警音响起 |
| **实际结果** | __________________ |

### 测试 3：报警后睁眼

| 项目 | 内容 |
|------|------|
| **操作** | 闭眼触发报警后，立即睁眼 |
| **预期结果** | 报警音停止，画面恢复 Open |
| **实际结果** | __________________ |

### 测试 4：转头离开画面

| 项目 | 内容 |
|------|------|
| **操作** | 端坐 → 将头转出摄像头视野 |
| **预期结果** | 3s 后显示 DROWSY! (Eye Lost) 红色警告 + 报警音 |
| **实际结果** | __________________ |

### 测试 5：画面中无人

| 项目 | 内容 |
|------|------|
| **操作** | 离开摄像头，画面完全无人 |
| **预期结果** | 显示 NO FACE，所有计时器重置 |
| **实际结果** | __________________ |

### 测试 6：戴眼镜

| 项目 | 内容 |
|------|------|
| **操作** | 戴上眼镜（如有），正常睁眼 30 秒 |
| **预期结果** | 眼镜可能导致 Haar 眼睛检测不稳定，偶尔漏检 |
| **实际结果** | __________________ |

### 测试 7：弱光环境

| 项目 | 内容 |
|------|------|
| **操作** | 关闭室内灯光，仅保留屏幕光线 |
| **预期结果** | Haar Cascade 在弱光下精度下降，人脸检测可能失败 |
| **实际结果** | __________________ |

### 测试 8：快速眨眼

| 项目 | 内容 |
|------|------|
| **操作** | 正常快速眨眼（< 0.5s 每次） |
| **预期结果** | 不触发报警（因为 1.5s 阈值未达到） |
| **实际结果** | __________________ |

### 测试 9：按 q 退出

| 项目 | 内容 |
|------|------|
| **操作** | 在 OpenCV 窗口上按 q 键 |
| **预期结果** | 终端打印 `[退出] 正在释放资源...`，窗口关闭 |
| **实际结果** | __________________ |

---

## 报警链路检查

| 检查项 | 状态 | 说明 |
|--------|------|------|
| alarm.mp3 路径正确 | ✅ | `Drowsiness/alarm.mp3`，代码使用 `ALARM_PATH` 常量 |
| VLC 动态库可加载 | ___待人工测试___ | 启动日志中 `[VLC] 就绪` 或 `[VLC] 不可用` |
| 报警时不重复创建播放器 | ✅ | `player = _vlc.MediaPlayer(ALARM_PATH)` 仅在启动时创建一次 |
| 重新睁眼后报警能停止 | ✅ | `player.stop()` 在检测到 Open 时调用 |
| 退出时播放器释放 | ✅ | `player.stop()` + `player.release()` 在 finally 中调用 |
| 缺少 VLC 时不会崩溃 | ✅ | `try/except` 包裹，`has_vlc=False` 静默跳过 |

---

## 当前局限

1. **Haar Cascade 人脸检测**：对角度、光照、遮挡敏感，精度远不如 MTCNN 或 MediaPipe
2. **眼睛检测敏感度**：`sensi=20` 硬编码，不同摄像头需要手动调整
3. **单张脸**：仅处理 `faces[0]`，多人在画面中会被忽略
4. **光照依赖**：弱光下 Haar 检测几乎失效，无红外适配
5. **眼镜**：镜框反射可能导致眼睛漏检
6. **头部姿态**：侧脸或抬头低头时眼睛检测成功率下降
7. **摄像头位置**：高度依赖正对驾驶员面部的视角
8. **无 PERCLOS**：仅使用连续闭眼时间，未计算闭眼比例（更科学的疲劳指标）
9. **无数据记录**：无日志、无屏幕录像、无统计数据

---

## 后续迁移 Jetson 注意事项（仅记录）

1. torch CPU → Jetson GPU：`map_location=torch.device("cpu")` 需改为 `cuda`
2. 摄像头索引可能需要调整（Jetson CSI 摄像头通常为 `"nvarguscamerasrc"` pipeline）
3. VLC 在 Jetson 上需 `sudo apt install vlc`
4. `opencv-python` 在 ARM64 上可能需要从源码编译或使用 `opencv-python-headless`
5. `torch` 需要 Jetson 专用 wheel（NVIDIA 官方提供）
6. I2C 相关代码在 Jetson 版 notebook.py 中已有（加速度计），但未在本轮测试
