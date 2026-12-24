"""Extract three scale-normalized motion signals from a local video.

Decode in presentation order and process each selected video frame separately.
No audio, images, facial coordinates or input paths are exported.
"""

import argparse
import csv
import math
from collections import Counter
from fractions import Fraction
from pathlib import Path

import av
import mediapipe as mp
import numpy as np


def geometry(face, width, height):
    """Measure in image pixels before normalizing the outer eye distance to 100."""
    def point(index):
        p = face.landmark[index]
        return np.array((p.x * width, p.y * height), dtype=float)

    eye = point(263) - point(33)
    scale = np.linalg.norm(eye)
    if not math.isfinite(scale) or scale < 1:
        return None
    down = np.array((-eye[1], eye[0])) / scale
    gap = np.linalg.norm(point(14) - point(13))
    width_lips = np.linalg.norm(point(291) - point(61))
    chin = np.dot(point(152) - point(2), down)
    signals = np.array((gap, width_lips, chin)) * (100 / scale)
    return signals if np.isfinite(signals).all() else None


def measure(frame, mesh, roi):
    image = frame.to_ndarray(format="rgb24")
    height, width = image.shape[:2]
    if roi is not None:
        x, y, w, h = roi
        if x + w > width or y + h > height:
            raise ValueError(f"ROI 超出解码画面范围 {width} × {height}")
        image = np.ascontiguousarray(image[y:y+h, x:x+w])
        width, height = w, h

    faces = mesh.process(image).multi_face_landmarks
    if not faces:
        return "no_face", None
    if len(faces) > 1:
        return "multiple_faces", None
    values = geometry(faces[0], width, height)
    return ("ok", values) if values is not None else ("invalid", None)


def extract(args):
    counts = Counter()
    start = Fraction(str(args.start))
    end = Fraction(str(args.end)) if args.end is not None else None
    with av.open(str(args.video)) as container:
        if not container.streams.video:
            raise ValueError("文件没有视频流")
        stream = container.streams.video[0]
        origin = None
        with mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=2,
            refine_landmarks=False,
            min_detection_confidence=0.45,
        ) as mesh, args.output.open("x", encoding="utf-8", newline="") as outfile:
            writer = csv.writer(outfile)
            writer.writerow(("frame", "time_s", "status", "gap", "width", "chin"))
            for index, frame in enumerate(container.decode(stream)):
                if frame.pts is None:
                    raise ValueError(f"第 {index} 帧缺少展示时间戳，无法可靠对齐")
                pts = frame.pts * frame.time_base
                if origin is None:
                    origin = pts
                t = pts - origin
                if t < start:
                    continue
                if end is not None and t >= end:
                    break
                status, values = measure(frame, mesh, args.roi)
                counts[status] += 1
                cells = ("", "", "") if values is None else [f"{v:.6f}" for v in values]
                writer.writerow([index, f"{float(t):.6f}", status, *cells])
    return counts


def main():
    parser = argparse.ArgumentParser(description="从本地视频逐帧提取归一化嘴部运动")
    parser.add_argument("video", type=Path, help="本地输入文件")
    parser.add_argument("-o", "--output", type=Path, required=True, help="新建 CSV 文件")
    parser.add_argument("--start", type=float, default=0, help="起点秒数，含")
    parser.add_argument("--end", type=float, help="终点秒数，不含")
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                        help="可选的固定裁剪框，单位为像素")
    args = parser.parse_args()
    if not args.video.is_file():
        parser.error("输入应为本地视频文件")
    if not math.isfinite(args.start) or args.start < 0:
        parser.error("起点必须为非负有限数")
    if args.end is not None and (not math.isfinite(args.end) or args.end <= args.start):
        parser.error("终点必须为大于起点的有限数")
    if args.roi and (min(args.roi[:2]) < 0 or min(args.roi[2:]) < 1):
        parser.error("裁剪框坐标应非负，宽和高应为正数")
    try:
        counts = extract(args)
    except FileExistsError:
        parser.error("输出文件已存在，另选一个新文件名")
    except (ValueError, OSError, av.error.FFmpegError) as exc:
        parser.error(str(exc))
    if not counts:
        parser.error("所选区间没有视频帧")
    print(f"处理 {sum(counts.values())} 帧，单人有效帧 {counts['ok']} 帧")
    if not counts["ok"]:
        parser.error("没有有效测量，已保留逐帧状态，请检查裁剪框和画面朝向")


if __name__ == "__main__":
    main()
