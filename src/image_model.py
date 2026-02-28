# src/image_model.py
import os
import random
from glob import glob
import cv2
import numpy as np
import matplotlib.pyplot as plt
from ultralytics import YOLO # type: ignore

# CONFIG
IMAGE_SIZE = 224
OUTPUT_DIR = "data/images/papi_dataset"
NUM_IMAGES_PER_CLASS = 500
CALIBRATION_ANGLES = [2.50, 2.83, 3.17, 3.50]
LIGHT_SPACING = 50
LIGHT_RADIUS = 20


def ensure_dirs():
    os.makedirs(os.path.join(OUTPUT_DIR, "HOLD"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "CALIBRATE"), exist_ok=True)


def apply_noise(image):
    row, col, ch = image.shape
    gauss = np.random.normal(0, 5, (row, col, ch))
    noisy_img = image + gauss
    return np.clip(noisy_img, 0, 255).astype(np.uint8)


def create_background(size):
    bg = np.zeros((size, size, 3), dtype=np.uint8)
    noise_layer = np.random.randint(0, 5, (size, size), dtype=np.uint8)
    bg[:, :, 1] += noise_layer
    return np.clip(bg, 0, 10).astype(np.uint8)


def draw_papi_unit(img, center, calibrated_angle, view_angle, smear_factor=0, misalignment_y=0):
    x, y_base = center
    y = y_base + misalignment_y
    R = LIGHT_RADIUS
    is_white = view_angle > calibrated_angle
    color_bgr = (255, 255, 255) if is_white else (0, 0, 255)
    cv2.circle(img, (x, y), R, color_bgr, -1)
    if smear_factor > 0 and abs(view_angle - calibrated_angle) < 0.2:
        smear_color = (255, 100, 255)
        cv2.circle(img, (x, y), R, smear_color, -1)
        img[y - R:y + R, x - R:x + R] = cv2.GaussianBlur(
            img[y - R:y + R, x - R:x + R],
            (2 * smear_factor + 1, 2 * smear_factor + 1),
            0
        )
    cv2.circle(img, (x, y), int(R * 0.4), (255, 255, 255), -1)
    return 1 if is_white else 0


def generate_papi_image(view_angle, misalignment_unit=None, misalignment_y=0, smear_factor=0):
    img = create_background(IMAGE_SIZE)
    center_y = IMAGE_SIZE // 2
    total_width = 3 * LIGHT_SPACING
    start_x = (IMAGE_SIZE - total_width) // 2
    for i in range(4):
        x = start_x + i * LIGHT_SPACING
        calibrated_angle = CALIBRATION_ANGLES[i]
        current_misalignment = misalignment_y if misalignment_unit == i else 0
        draw_papi_unit(img, (x, center_y), calibrated_angle, view_angle, smear_factor, current_misalignment)
    return apply_noise(img)


def generate_dataset(num_per_class=NUM_IMAGES_PER_CLASS):
    ensure_dirs()
    print(f"[image_model] Generating {num_per_class} images per class to {OUTPUT_DIR} ...")
    for i in range(num_per_class):
        view_angle = random.uniform(2.0, 4.0)
        img = generate_papi_image(view_angle)
        cv2.imwrite(os.path.join(OUTPUT_DIR, "HOLD", f"hold_{i:04d}_{view_angle:.2f}.png"), img)
    for i in range(num_per_class):
        fault_type = random.choice([0, 1])
        view_angle = random.uniform(2.0, 4.0)
        if fault_type == 0:
            misalign_unit = random.randint(0,3)
            misalign_y = random.randint(10, 30)
            img = generate_papi_image(view_angle, misalignment_unit=misalign_unit, misalignment_y=misalign_y)
            desc = f"misalign_u{misalign_unit}_y{misalign_y}"
        else:
            calib = random.choice(CALIBRATION_ANGLES)
            view_angle = random.uniform(calib - 0.1, calib + 0.1)
            smear = random.randint(2, 6)
            img = generate_papi_image(view_angle, smear_factor=smear)
            desc = f"smear_f{smear}_a{view_angle:.2f}"
        cv2.imwrite(os.path.join(OUTPUT_DIR, "CALIBRATE", f"calibrate_{i:04d}_{desc}.png"), img)
    print("[image_model] Dataset generation complete.")


def train_yolo_classification(data_path=OUTPUT_DIR, epochs=20, img_size=224, batch=32, lr0=0.001):
    """
    Train a YOLOv8 classification model on the generated dataset.
    Returns (model, results).
    """
    print("[image_model] Starting YOLOv8 classification training (may download weights)...")
    model = YOLO("yolov8n-cls.pt")
    results = model.train(
        data=data_path,
        epochs=epochs,
        imgsz=img_size,
        batch=batch,
        lr0=lr0,
        name="papi_yolo_cls",
        project="papi_yolo_project",
        workers=2,
        val=True,
        verbose=True
    )
    print("[image_model] Training complete.")
    return model, results


def run_sample_inference(model, data_path=OUTPUT_DIR):
    """
    Quick helper to run inference on the first HOLD image found (for sanity checks).
    """
    hold_images = glob(os.path.join(data_path, "HOLD", "*.png"))
    if not hold_images:
        print("[image_model] No images found for inference.")
        return
    img_path = hold_images[0]
    res = model(img_path)[0]
    # handle classification result: res.probs is a torch-like array of probabilities
    if hasattr(res, "probs") and res.probs is not None:
        idx = int(res.probs.top1)
        name = res.names[idx]
    else:
        # fall back to top class detection if probs missing
        name = str(res.names[0]) if hasattr(res, "names") else "UNKNOWN"
    print(f"[image_model] Sample inference -> {img_path} -> {name}")
    # display (optional)
    img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
    plt.imshow(img); plt.title(name); plt.axis("off"); plt.show()


# -----------------------------
# New: inference wrapper helpers
# -----------------------------

def load_yolo_model(weights_path=None):
    """
    Load and return a YOLO classification model.
    If weights_path is provided and exists it will be used; otherwise the pretrained yolov8n-cls.pt is used.
    """
    if weights_path and os.path.exists(weights_path):
        return YOLO(weights_path)
    # fallback to pretrained classification weights (downloads once)
    return YOLO("yolov8n-cls.pt")


def image_predict_classprob(model_path, image_path, target_class_name="CALIBRATE"):
    if not os.path.isfile(image_path):
        raise FileNotFoundError(image_path)

    model = YOLO(model_path)
    res = model(image_path)[0]

    probs = res.probs.data.cpu().numpy()
    names = res.names

    target_idx = None
    for idx, name in names.items():
        if name.upper() == target_class_name.upper():
            target_idx = idx
            break

    if target_idx is None:
        raise ValueError(f"Class '{target_class_name}' not found in model classes")

    calibrate_prob = float(probs[target_idx])

    # ------------------------------
    # Extract angle from filename
    # ------------------------------
    filename = os.path.basename(image_path)

    # try extracting last float from filename
    import re
    angle_matches = re.findall(r"[-+]?\d*\.\d+|\d+", filename)

    view_angle = None
    if angle_matches:
        try:
            view_angle = float(angle_matches[-1])
        except:
            view_angle = None

    return calibrate_prob, view_angle


# Allow running the script directly for dataset generation + quick training/inference
if __name__  == "__main__":
    generate_dataset()
    model, _ = train_yolo_classification(epochs=10, batch=16)
    run_sample_inference(model)
    try:
        model.export(format="tflite")
    except Exception as e:
        print("[image_model] Export to TFLite failed:", e)