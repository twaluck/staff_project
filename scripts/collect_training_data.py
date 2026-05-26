"""Record frames from the head camera with timestamps for later YOLO labeling."""
import cv2, time, os
OUT = "data/customer_detection/images/train"
os.makedirs(OUT, exist_ok=True)
cap = cv2.VideoCapture(0)
i = 0
try:
    while True:
        ok, frame = cap.read()
        if not ok: break
        cv2.imshow("collect", frame)
        if cv2.waitKey(1) & 0xFF == ord("s"):
            cv2.imwrite(f"{OUT}/frame_{int(time.time())}_{i:05d}.jpg", frame)
            i += 1
        elif cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    cap.release(); cv2.destroyAllWindows()
