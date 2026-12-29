import sys, time
from pathlib import Path
import cv2

sign, signer, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
out = Path("data/raw") / sign
out.mkdir(parents=True, exist_ok=True)
cap = cv2.VideoCapture(0)
fps = cap.get(cv2.CAP_PROP_FPS) or 30
size = (int(cap.get(3)), int(cap.get(4)))
writer, start = None, 0.0
take = len(list(out.glob(f"{signer}_*.mp4")))

while take < n:
    ok, frame = cap.read()
    if not ok:
        break
    if writer:
        writer.write(frame)                      # image non retournée
        if time.time() - start > 3.0:
            writer.release()
            writer, take = None, take + 1
    view = cv2.flip(frame, 1)
    cv2.putText(view, f"{sign} {take}/{n} {'REC' if writer else 'espace'}",
                (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    cv2.imshow("collecte", view)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    if key == ord(" ") and not writer:
        path = out / f"{signer}_{take + 1:02d}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
        start = time.time()
cap.release()
cv2.destroyAllWindows()