# ============================================================
# run_drowsiness.py — Drowsiness 疲劳检测安全运行入口（带调试模式）
#
# 与原始 notebook.py 的区别：
#   - 模型仅加载一次（不在每帧重复加载）
#   - 支持按 q 或 ESC 安全退出
#   - 摄像头读取失败时安全重试
#   - 退出时释放摄像头 + 停止 VLC + 销毁窗口
#   - DEBUG 模式：终端日志 + 画面 HUD 叠加
#
# 运行方式：python run_drowsiness.py（在项目根目录执行）
# 未修改原始 Drowsiness/notebook.py
# ============================================================

import os
import sys
import time
import cv2
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from os.path import dirname, join, abspath

# ============================================================
# 【调试开关】改为 False 关闭所有调试输出和画面叠加
# ============================================================
DEBUG = True

# 将 Drowsiness 目录加入 sys.path
CURRENT_DIR = dirname(abspath(__file__))
sys.path.insert(0, join(CURRENT_DIR, "Drowsiness"))

import model as drowsiness_model
from grad_cam import BackPropagation

# ------------------------------------------------------------
# 路径常量
# ------------------------------------------------------------
MODEL_DIR = join(CURRENT_DIR, "Drowsiness", "Model")
HAAR_DIR = join(CURRENT_DIR, "Drowsiness", "haar_models")
TEMP_DIR = join(CURRENT_DIR, "Drowsiness", "temp-images")
ALARM_PATH = join(CURRENT_DIR, "Drowsiness", "alarm.mp3")

MODEL_NAME = "BlinkModel.t7"
INPUT_SHAPE = (24, 24)
CLASSES = ["Close", "Open"]

# ------------------------------------------------------------
# 全局控制
# ------------------------------------------------------------
running = True


def load_resources():
    """一次性加载模型、Haar Cascade"""
    face_path = join(HAAR_DIR, "haarcascade_frontalface_default.xml")
    eye_path = join(HAAR_DIR, "haarcascade_eye.xml")
    if not os.path.isfile(face_path):
        raise FileNotFoundError(f"缺少人脸检测模型: {face_path}")
    if not os.path.isfile(eye_path):
        raise FileNotFoundError(f"缺少眼睛检测模型: {eye_path}")

    face_cascade = cv2.CascadeClassifier(face_path)
    eye_cascade = cv2.CascadeClassifier(eye_path)

    model_path = join(MODEL_DIR, MODEL_NAME)
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"缺少模型文件: {model_path}")

    net = drowsiness_model.Model(num_classes=2)
    checkpoint = torch.load(model_path, map_location=torch.device("cpu"))
    net.load_state_dict(checkpoint["net"])
    net.eval()
    print(f"[模型] 加载成功: {MODEL_NAME}  ({sum(p.numel())/1000:.1f}K 参数)")
    return net, face_cascade, eye_cascade


def detect_eyes(frame, face_cascade, eye_cascade):
    """
    检测人脸和眼睛。
    返回: (eyes_tensors, display_frame, has_face, has_eyes, info)
      info = dict: {num_faces, num_eyes, face_box}
    """
    transform_fn = transforms.Compose([transforms.ToTensor()])
    display = frame.copy()
    info = {"num_faces": 0, "num_eyes": 0, "face_box": None}

    faces = face_cascade.detectMultiScale(
        frame, scaleFactor=1.1, minNeighbors=5,
        minSize=(1, 1), flags=cv2.CASCADE_SCALE_IMAGE
    )

    info["num_faces"] = len(faces)
    if len(faces) == 0:
        return [], display, False, False, info

    (x, y, w, h) = faces[0]
    info["face_box"] = (x, y, w, h)
    cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 255), 2)
    face_roi = frame[y:y + h, x:x + w]

    eyes = eye_cascade.detectMultiScale(face_roi, 1.3, 20)
    info["num_eyes"] = len(eyes)

    if len(eyes) == 0:
        return [], display, True, False, info

    eyes_tensors = []
    for (ex, ey, ew, eh) in eyes:
        cv2.rectangle(display, (x + ex, y + ey),
                      (x + ex + ew, y + ey + eh), (0, 255, 0), 2)
        eye_roi = face_roi[ey:ey + eh, ex:ex + ew]
        eye_roi = cv2.resize(eye_roi, INPUT_SHAPE)
        eye_tensor = transform_fn(Image.fromarray(eye_roi).convert("L"))
        eyes_tensors.append(eye_tensor)

    return eyes_tensors, display, True, True, info


def predict_eye_status(eye_tensor, net):
    """对单只眼睛推理，返回 ("Close"/"Open", raw_output_tensor)"""
    img = torch.stack([eye_tensor])
    bp = BackPropagation(model=net)
    probs, ids = bp.forward(img)
    label = CLASSES[ids[0, 0].item()]
    return label, probs


def draw_hud(display, info, fps, alarm_on, close_elapsed=None, lost_elapsed=None):
    """在画面上叠加调试信息（仅当 DEBUG=True 时调用）"""
    H, W = display.shape[:2]
    y0 = 30

    # 左侧状态列
    items = [
        f"FPS: {fps:.1f}",
        f"Face: {'FOUND' if info.get('num_faces', 0) > 0 else 'NONE'} ({info.get('num_faces', 0)})",
        f"Eyes: {info.get('num_eyes', 0)}",
        f"Alarm: {'ON' if alarm_on else 'OFF'}",
    ]
    if close_elapsed is not None and close_elapsed > 0:
        items.append(f"Close: {close_elapsed:.1f}s")
    if lost_elapsed is not None and lost_elapsed > 0:
        items.append(f"Lost: {lost_elapsed:.1f}s")

    for item in items:
        cv2.putText(display, item, (10, y0),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        y0 += 20


def main():
    global running

    # --- 摄像头 ---
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[FAIL] 无法打开摄像头 0")
        sys.exit(1)
    ret, test_frame = cap.read()
    if not ret or test_frame is None:
        print("[FAIL] 摄像头打开但无法读取帧")
        cap.release()
        sys.exit(1)
    h, w = test_frame.shape[:2]
    print(f"[摄像头] 就绪: {w}x{h}")

    # --- 模型 ---
    net, face_cascade, eye_cascade = load_resources()

    # --- 时间状态 ---
    time_based_row = time.time()   # 上次检测到眼睛的时刻
    time_based_dis = time.time()   # 上次睁眼的时刻（闭眼累计算法基准）
    timer_run_drow = time.time()   # 未检测到眼睛的累计起点
    timer_run_dis = time.time()    # 闭眼累计起点

    # --- VLC 报警 ---
    alarm_on = False
    try:
        import vlc as _vlc
        player = _vlc.MediaPlayer(ALARM_PATH)
        has_vlc = True
        print(f"[VLC]   就绪: alarm.mp3")
    except Exception as e:
        print(f"[VLC]   不可用: {e}")
        has_vlc = False
        player = None

    # --- 帧率统计 ---
    fps = 0.0
    frame_count = 0
    fps_timer = time.time()
    last_debug_print = time.time()

    # --- 当前状态（用于调试打印） ---
    current_eye_status = "N/A"
    current_face_count = 0
    current_eye_count = 0

    print("[运行]  开始检测。按 q 退出。")
    print("-" * 50)

    while running:
        loop_start = time.time()

        # ---- 读取帧 ----
        ret, frame = cap.read()
        if not ret or frame is None:
            print("[WARN] 读取帧失败，等待...")
            time.sleep(0.1)
            continue

        # ---- 检测 ----
        eyes_tensors, display_frame, has_face, has_eyes, info = detect_eyes(
            frame, face_cascade, eye_cascade
        )
        current_face_count = info["num_faces"]
        current_eye_count = info["num_eyes"]

        now = time.time()
        close_elapsed = 0.0
        lost_elapsed = 0.0

        # 情况 1：没有人脸
        if not has_face:
            cv2.putText(display_frame, "NO FACE", (30, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            time_based_row = now
            time_based_dis = now
            timer_run_drow = now
            timer_run_dis = now
            current_eye_status = "N/A"

        # 情况 2：有人脸但没有眼睛
        elif not has_eyes:
            timer_run_drow = now
            lost_elapsed = timer_run_drow - time_based_row
            if lost_elapsed > 3:
                cv2.putText(display_frame, "DROWSY! (Eye Lost)", (30, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                if has_vlc and not player.is_playing():
                    player.play()
                    alarm_on = True
                current_eye_status = "LOST"
            else:
                cv2.putText(display_frame, "Eye Lost", (30, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)

        # 情况 3：有人脸也有眼睛
        else:
            time_based_row = now
            timer_run_drow = now

            # 每只眼睛推理
            predictions = []
            for eye_tensor in eyes_tensors:
                status, probs = predict_eye_status(eye_tensor, net)
                predictions.append(status)

            any_close = "Close" in predictions
            current_eye_status = predictions[0] if predictions else "N/A"

            if any_close:
                timer_run_dis = now
                close_elapsed = timer_run_dis - time_based_dis
                if close_elapsed > 1.5:
                    cv2.putText(display_frame, "DISTRACTED! (Eyes Closed)", (30, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                    if has_vlc and not player.is_playing():
                        player.play()
                        alarm_on = True
                else:
                    cv2.putText(display_frame, "Close", (30, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
            else:
                cv2.putText(display_frame, "Open", (30, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                if has_vlc and player.is_playing():
                    player.stop()
                    alarm_on = False

        # ---- 调试 HUD 叠加 ----
        if DEBUG:
            draw_hud(display_frame, info, fps, alarm_on,
                     close_elapsed if close_elapsed > 0 else None,
                     lost_elapsed if lost_elapsed > 0 else None)

        # ---- 显示 ----
        cv2.imshow("Drowsiness Monitor", display_frame)

        # ---- 帧率统计 ----
        frame_count += 1
        elapsed = now - fps_timer
        if elapsed >= 1.0:
            fps = frame_count / elapsed
            frame_count = 0
            fps_timer = now

        # ---- 终端调试输出（限频每秒一次） ----
        if DEBUG and now - last_debug_print >= 1.0:
            last_debug_print = now
            print(f"[{now:.0f}] FPS={fps:.1f} | "
                  f"Face={'Y' if has_face else 'N'}({current_face_count}) "
                  f"Eyes={current_eye_count} | "
                  f"Status={current_eye_status} | "
                  f"Close={close_elapsed:.1f}s Lost={lost_elapsed:.1f}s | "
                  f"Alarm={'ON' if alarm_on else 'OFF'}")

        # ---- 退出检查 ----
        key = cv2.waitKey(30) & 0xFF
        if key == ord("q") or key == 27:
            running = False

    # ============================================================
    # 安全退出
    # ============================================================
    print("\n[退出] 正在释放资源...")
    cap.release()
    cv2.destroyAllWindows()
    if has_vlc and player is not None:
        player.stop()
        player.release()
        print("[退出] VLC 播放器已释放")
    print("[退出] 摄像头 + 窗口已释放")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n[退出] 用户中断。")
    except Exception as e:
        print(f"\n[异常] {e}")
        import traceback
        traceback.print_exc()
    finally:
        running = False
        cv2.destroyAllWindows()
