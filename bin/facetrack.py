#!/usr/bin/env python3
"""Face positions over time with OpenCV YuNet.
usage: facetrack.py VIDEO START END STEP YUNET_ONNX
prints: t cx cy w score   (source pixel coords; 'None' when no face)"""
import cv2, sys
if len(sys.argv) < 6:
    print("usage: facetrack.py VIDEO START END STEP YUNET_ONNX", file=sys.stderr)
    sys.exit(2)
src, s, e = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
step = float(sys.argv[4])
model = sys.argv[5]
cap = cv2.VideoCapture(src)
if not cap.isOpened():
    print(f"error: could not open video {src}", file=sys.stderr)
    sys.exit(1)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1920
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 1080
sw, sh = 960, int(round(960 * H / W))
k = W / sw
det = cv2.FaceDetectorYN.create(model, "", (sw, sh), 0.6)
i = 0; nxt = s
while True:
    ok, fr = cap.read()
    if not ok: break
    t = i / fps; i += 1
    if t < nxt - 1e-6: continue
    if t > e: break
    nxt += step
    sm = cv2.resize(fr, (sw, sh))
    _, faces = det.detect(sm)
    if faces is not None and len(faces):
        f = max(faces, key=lambda f: f[2] * f[3])
        print(round(t, 2), int((f[0] + f[2] / 2) * k), int((f[1] + f[3] / 2) * k), int(f[2] * k), round(float(f[-1]), 2))
    else:
        print(round(t, 2), None, None, None, 0)
cap.release()
