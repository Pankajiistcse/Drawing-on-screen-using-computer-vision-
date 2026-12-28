import cv2
import numpy as np
import mediapipe as mp
import math
import random
import time

CHARGE_TIME = 1.2
DRAIN_TIME = 0.4
BEAM_WIDTH = 35
ORB_MAX_R = 55
FADE_SPEED = 0.2
CAM_W, CAM_H = 640, 480

BLUE = (255, 60, 0)
CYAN = (255, 130, 40)
WHITE = (220, 220, 255)

FINGERS = [(8, 6), (12, 10), (16, 14), (20, 18)]

mp_hands = mp.solutions.hands


def count_extended(lm, w, h):
    wx, wy = lm[0].x * w, lm[0].y * h

    def dist(i):
        return math.hypot(lm[i].x * w - wx, lm[i].y * h - wy)

    return sum(dist(tip) > dist(pip) for tip, pip in FINGERS)


def draw_energy_ball(layer, cx, cy, r, t, charge):
    steps = 10
    for i in range(steps):
        f = i / steps
        ring_r = max(1, int(r * (1 - 0.9 * f)))
        color = tuple(int(b + (wh - b) * f) for b, wh in zip(BLUE, WHITE))
        cv2.circle(layer, (cx, cy), ring_r, color, -1, cv2.LINE_AA)

    for k in range(3):
        a0 = int(t * 300 + k * 120) % 360
        cv2.ellipse(layer, (cx, cy), (int(r * 1.2), int(r * 1.2)),
                    0, a0, a0 + 90, CYAN, 2, cv2.LINE_AA)

    for _ in range(int(8 + 20 * charge)):
        a = random.uniform(0, 2 * math.pi)
        far = r * random.uniform(1.6, 2.8)
        p1 = (int(cx + far * math.cos(a)), int(cy + far * math.sin(a)))
        p2 = (int(cx + r * math.cos(a)), int(cy + r * math.sin(a)))
        cv2.line(layer, p1, p2, CYAN, 1, cv2.LINE_AA)


def draw_beam(layer, ox, oy, dx, dy, width, t):
    h, w = layer.shape[:2]
    length = max(w, h) * 1.5
    px, py = -dy, dx
    steps = 50
    pts = []
    for s in range(steps + 1):
        d = length * s / steps
        wave = math.sin(t * 25 + s * 0.5) * width * 0.2
        pts.append((int(ox + dx * d + px * wave), int(oy + dy * d + py * wave)))
    pts = np.array(pts, np.int32).reshape((-1, 1, 2))

    cv2.polylines(layer, [pts], False, BLUE, max(1, int(width * 2)), cv2.LINE_AA)
    cv2.polylines(layer, [pts], False, CYAN, max(1, int(width)), cv2.LINE_AA)
    cv2.polylines(layer, [pts], False, WHITE, max(1, int(width * 0.4)), cv2.LINE_AA)


cam = cv2.VideoCapture(0)
cam.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_W)
cam.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

charge = 0.0
beam_on = 0.0
orb_pos = (CAM_W // 2, CAM_H // 2)
aim = (0.0, -1.0)
t = 0.0
last_time = time.perf_counter()

with mp_hands.Hands(max_num_hands=2,
                    model_complexity=0,
                    min_detection_confidence=0.6,
                    min_tracking_confidence=0.5) as hands:
    while cam.isOpened():
        ok, frame = cam.read()
        if not ok:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        now = time.perf_counter()
        dt = now - last_time
        last_time = now

        results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

        open_palms = []
        if results.multi_hand_landmarks:
            for hand_lm in results.multi_hand_landmarks:
                lm = hand_lm.landmark
                if count_extended(lm, w, h) >= 3:
                    open_palms.append((
                        lm[9].x * w, lm[9].y * h,
                        lm[9].x - lm[0].x, lm[9].y - lm[0].y
                    ))

        both_open = len(open_palms) == 2
        if both_open:
            (x1, y1, ax1, ay1), (x2, y2, ax2, ay2) = open_palms
            orb_pos = ((x1 + x2) / 2, (y1 + y2) / 2)
            ax, ay = ax1 + ax2, ay1 + ay2
            n = math.hypot(ax, ay)
            if n > 1e-6:
                aim = (ax / n, ay / n)
            charge = min(1.0, charge + dt / CHARGE_TIME)
        else:
            charge = max(0.0, charge - dt / DRAIN_TIME)

        firing = both_open and charge >= 1.0
        beam_on += ((1.0 if firing else 0.0) - beam_on) * FADE_SPEED

        if charge > 0.02 or beam_on > 0.02:
            layer = np.zeros((h, w, 3), np.uint8)
            ox, oy = int(orb_pos[0]), int(orb_pos[1])

            if beam_on > 0.02:
                draw_beam(layer, ox, oy, aim[0], aim[1], BEAM_WIDTH * beam_on, t)
            if charge > 0.02:
                r = ORB_MAX_R * (0.25 + 0.75 * charge)
                draw_energy_ball(layer, ox, oy, r, t, charge)

            glow = cv2.add(layer, cv2.GaussianBlur(layer, (0, 0), 6))
            frame = cv2.add(frame, glow)

        t += 0.05
        cv2.imshow("Kamehameha", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cam.release()
cv2.destroyAllWindows()