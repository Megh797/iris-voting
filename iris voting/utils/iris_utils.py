import cv2
import numpy as np

# ---------- Capture iris image ----------
def capture_iris(save_path="static/uploads/iris.jpg"):
    cap = cv2.VideoCapture(0)
    ret, frame = cap.read()
    cap.release()

    if not ret:
        raise Exception("Failed to capture image from webcam.")

    # --- Zoom into eye/iris region ---
    h, w, _ = frame.shape
    cx, cy = w // 2, h // 2   # center of frame
    size = min(h, w) // 4     # crop size (adjust for zoom level)

    # Crop region around the center (approx iris area)
    x1, y1 = max(cx - size, 0), max(cy - size, 0)
    x2, y2 = min(cx + size, w), min(cy + size, h)
    iris_crop = frame[y1:y2, x1:x2]

    # If crop fails, use full frame
    if iris_crop.size == 0:
        iris_crop = frame

    # Resize cropped iris for consistency
    iris_crop = cv2.resize(iris_crop, (400, 400))

    cv2.imwrite(save_path, iris_crop)
    return save_path


# ---------- Preprocess iris image ----------
def preprocess_iris(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise Exception(f"Could not read image: {image_path}")

    img = cv2.resize(img, (200, 200))  # normalize size
    img = cv2.GaussianBlur(img, (5, 5), 0)
    return img


# ---------- Compare two iris images ----------
def compare_iris(img1_path, img2_path, threshold=25):
    img1 = preprocess_iris(img1_path)
    img2 = preprocess_iris(img2_path)

    diff = np.mean(cv2.absdiff(img1, img2))
    return diff < threshold  # returns True if same person
