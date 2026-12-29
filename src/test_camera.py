import time
import cv2
from .landmarks import LandmarkExtractor

ex = LandmarkExtractor()
cap = cv2.VideoCapture(0)
t0, last = time.time(), -1
while True:
    ok, frame = cap.read()
    if not ok:
        print("Caméra inaccessible")
        break
    last = max(int((time.time() - t0) * 1000), last + 1)
    hands, _ = ex(frame, last)
    h, w = frame.shape[:2]
    for hand in hands.hand_landmarks:
        for p in hand:
            cv2.circle(frame, (int(p.x * w), int(p.y * h)), 3, (0, 255, 0), -1)
    cv2.imshow("test (q pour quitter)", cv2.flip(frame, 1))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
ex.close()