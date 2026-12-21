import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.6,
)

cap = cv2.VideoCapture(0)
canvas = None
drawing_mode = False   
prev_point = None

COLOR = (0, 0, 255)    #bgr format i have messed it up enough times
THICKNESS = 5


def finger_states(lm):
    wrist = lm[0]
    states = []
    for tip_id, pip_id in [(8, 6), (12, 10), (16, 14), (20, 18)]:
        tip_dist = np.hypot(lm[tip_id].x - wrist.x, lm[tip_id].y - wrist.y)
        pip_dist = np.hypot(lm[pip_id].x - wrist.x, lm[pip_id].y - wrist.y)
        states.append(tip_dist > pip_dist)
    return states


while True:
    ok, frame = cap.read()
    if not ok:
        break

    frame = cv2.flip(frame, 1)  
    h, w, _ = frame.shape

    if canvas is None:
        canvas = np.zeros_like(frame)

    results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if results.multi_hand_landmarks:
        hand = results.multi_hand_landmarks[0]
        lm = hand.landmark
        mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

        ext = finger_states(lm)
        index_up = ext[0]

        if not any(ext):          
            drawing_mode = True
            prev_point = None
        elif all(ext):            
            drawing_mode = False
            prev_point = None

        if drawing_mode and index_up:
            x, y = int(lm[8].x * w), int(lm[8].y * h)
            if prev_point is not None:
                cv2.line(canvas, prev_point, (x, y), COLOR, THICKNESS)
            prev_point = (x, y)
            cv2.circle(frame, (x, y), 8, COLOR, cv2.FILLED)
        else:
            prev_point = None
    else:
        prev_point = None

    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    frame[mask > 0] = canvas[mask > 0]


    cv2.imshow("Air Drawing", frame)

    key = cv2.waitKey(1) 
    if key == ord('q'):
        break
    elif key == ord('c'):
        canvas = np.zeros_like(frame)

cap.release()
cv2.destroyAllWindows()