import cv2
import os
import time

def scan_iris(save_path="static/uploads/iris/"):
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Cannot access webcam")
        return None

    # Create folder if not exists
    os.makedirs(save_path, exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        # Flip for natural view
        frame = cv2.flip(frame, 1)

        h, w, _ = frame.shape
        # Crop center region (eye region assumption)
        x1, y1 = w//3, h//3
        x2, y2 = 2*w//3, 2*h//3
        iris_region = frame[y1:y2, x1:x2]

        # Zoom into iris
        zoomed = cv2.resize(iris_region, (400, 400))

        cv2.imshow("Iris Scanner - Press S to Save", zoomed)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):  # save on 's'
            filename = f"iris_{int(time.time())}.png"
            filepath = os.path.join(save_path, filename)
            cv2.imwrite(filepath, zoomed)
            cap.release()
            cv2.destroyAllWindows()
            return filename
        elif key == ord('q'):  # quit without saving
            break

    cap.release()
    cv2.destroyAllWindows()
    return None
