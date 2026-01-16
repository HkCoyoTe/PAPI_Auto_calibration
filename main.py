# main.py
import argparse
import os
import csv
from datetime import datetime
from glob import glob

from src.sensor_model import (
    prepare_last_sequence,
    load_sensor_model,
    predict_sensor_prob,
)

from src.image_model import image_predict_classprob
from src.fusion_model import weighted_fusion, decide_label


# ==========================================================
# LOGGING
# ==========================================================
def log_fusion_result(
    sensor_prob,
    image_prob,
    fused_cal,
    fused_hold,
    decision,
    image_path,
    sensor_csv,
    log_file="fusion_log.csv",
):
    file_exists = os.path.isfile(log_file)

    with open(log_file, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)

        if not file_exists:
            writer.writerow([
                "timestamp",
                "image_path",
                "sensor_csv",
                "sensor_cal_prob",
                "image_cal_prob",
                "fused_cal_prob",
                "fused_hold_prob",
                "decision",
            ])

        writer.writerow([
            datetime.now().isoformat(),
            image_path,
            sensor_csv,
            round(sensor_prob, 4),
            round(image_prob, 4),
            round(fused_cal, 4),
            round(fused_hold, 4),
            decision,
        ])


# ==========================================================
# ARGPARSE
# ==========================================================
def parse_args():
    parser = argparse.ArgumentParser(
        description="PAPI Sensor + Image Fusion (Single or Batch Mode)"
    )

    parser.add_argument(
    "--force_sensor_prob",
    type=float,
    help="Override sensor probability for stress testing (0–1)"
    )


    parser.add_argument(
        "--sensor_csv",
        type=str,
        required=True,
        help="Path to IMU CSV file",
    )

    # Single image
    parser.add_argument(
        "--image",
        type=str,
        help="Path to a single PAPI image",
    )

    # Batch directory
    parser.add_argument(
        "--image_dir",
        type=str,
        help="Directory containing multiple PAPI images",
    )

    parser.add_argument(
        "--sensor_model",
        type=str,
        default="models/imu_sequential_lstm.keras",
    )

    parser.add_argument(
        "--image_model",
        type=str,
        default="papi_yolo_project/papi_yolo_cls/weights/best.pt",
    )

    parser.add_argument("--w_sensor", type=float, default=0.5)
    parser.add_argument("--w_image", type=float, default=0.5)
    parser.add_argument("--threshold", type=float, default=0.5)

    args = parser.parse_args()

    # Safety checks
    if args.image is None and args.image_dir is None:
        parser.error("Either --image or --image_dir must be provided")

    if args.image is not None and args.image_dir is not None:
        parser.error("Provide only one of --image or --image_dir")

    return args


# ==========================================================
# MAIN PIPELINE
# ==========================================================
def main(args):
    print("\n========== PAPI FUSION PIPELINE ==========")

    # ---------------- SENSOR (run once) ----------------
    print("[main] Loading sensor CSV:", args.sensor_csv)
    seq = prepare_last_sequence(args.sensor_csv)
    
    print("[main] Loading sensor model:", args.sensor_model)
    sensor_model = load_sensor_model(args.sensor_model)
    
    sensor_prob = predict_sensor_prob(sensor_model, seq)
    
    if args.force_sensor_prob is not None:
        print(f"[main] Overriding sensor prob → {args.force_sensor_prob}")
        sensor_prob = args.force_sensor_prob
    print(f"[main] Sensor CALIBRATE probability: {sensor_prob:.4f}")

    # ---------------- IMAGE PATHS ----------------
    if args.image_dir:
        image_paths = sorted(glob(os.path.join(args.image_dir, "*.png")))
    else:
        image_paths = [args.image]


    if not image_paths:
            raise ValueError(f"No images found in {args.image_dir}")

    print(f"[main] Total images to process: {len(image_paths)}")

    # ---------------- IMAGE MODEL ----------------
    print("[main] Loading image model:", args.image_model)

    # ---------------- FUSION LOOP ----------------
    for image_path in image_paths:
        print(f"\n[main] Processing image: {image_path}")

        image_prob = image_predict_classprob(
            model_path=args.image_model,
            image_path=image_path,
            target_class_name="CALIBRATE",
        )

        fused_cal, fused_hold = weighted_fusion(
            sensor_prob,
            image_prob,
            w_sensor=args.w_sensor,
            w_image=args.w_image,
        )

        decision = decide_label(fused_cal, fused_hold)
        
        print("\n========== FINAL DECISION ==========")
        print(f"Sensor CAL prob : {sensor_prob:.4f}")
        print(f"Image  CAL prob : {image_prob:.4f}")
        print(f"Fused  CAL prob : {fused_cal:.4f}")
        print(f"Fused HOLD prob: {fused_hold:.4f}")
        print(f"Decision       : {decision}")
        print("====================================\n")
        
        log_fusion_result(
            sensor_prob=sensor_prob,
            image_prob=image_prob,
            fused_cal=fused_cal,
            fused_hold=fused_hold,
            decision=decision,
            image_path=image_path,
            sensor_csv=args.sensor_csv
    )


# ==========================================================
if __name__ == "__main__":
    args = parse_args()
    main(args)
