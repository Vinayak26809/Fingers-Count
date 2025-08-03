import cv2
import mediapipe as mp
import numpy as np
import math
from ctypes import cast, POINTER
from comtypes import CLSCTX_ALL
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

# MediaPipe hands
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.7)
mp_draw = mp.solutions.drawing_utils

# Finger tip landmark indices
finger_tips = [4, 8, 12, 16, 20]

# Pycaw setup for Windows volume control
devices = AudioUtilities.GetSpeakers()
interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
volume = cast(interface, POINTER(IAudioEndpointVolume))
vol_range = volume.GetVolumeRange()
min_vol, max_vol = vol_range[0], vol_range[1]

# Webcam start
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    finger_count = 0

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            lm_list = []
            for id, lm in enumerate(hand_landmarks.landmark):
                cx, cy = int(lm.x * w), int(lm.y * h)
                lm_list.append((cx, cy))

            # Count fingers
            if lm_list:
                # Thumb
                if lm_list[4][0] > lm_list[3][0]:
                    finger_count += 1
                # Other fingers
                for tip in [8, 12, 16, 20]:
                    if lm_list[tip][1] < lm_list[tip - 2][1]:
                        finger_count += 1

            # Volume control when 2 fingers (index and middle) are up
            if finger_count == 2:
                x1, y1 = lm_list[8]  # Index tip
                x2, y2 = lm_list[12] # Middle tip

                # Draw circle and line
                cv2.circle(frame, (x1, y1), 10, (0, 255, 0), -1)
                cv2.circle(frame, (x2, y2), 10, (0, 255, 0), -1)
                cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

                # Compute distance
                length = math.hypot(x2 - x1, y2 - y1)
                vol = np.interp(length, [30, 150], [min_vol, max_vol])
                volume.SetMasterVolumeLevel(vol, None)

                cv2.putText(frame, 'Volume Adjusting...', (10, 100),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)

            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

    # Show finger count
    cv2.putText(frame, f'Fingers: {finger_count}', (10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 0), 3)

    cv2.imshow("2-Finger Volume Control", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
