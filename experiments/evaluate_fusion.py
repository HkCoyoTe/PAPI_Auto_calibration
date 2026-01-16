import pandas as pd
from sklearn.metrics import confusion_matrix, accuracy_score

LOG_FILE = "fusion_log.csv"

def infer_gt(image_path):
    image_path = image_path.upper()
    if "CALIBRATE" in image_path:
        return "CALIBRATE"
    elif "HOLD" in image_path:
        return "HOLD"
    else:
        return "UNKNOWN"

def main():
    df = pd.read_csv(LOG_FILE)

    df["ground_truth"] = df["image_path"].apply(infer_gt)
    df = df[df["ground_truth"] != "UNKNOWN"]

    y_true = df["ground_truth"]
    y_pred = df["decision"]

    acc = accuracy_score(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred, labels=["CALIBRATE", "HOLD"])

    print("\n====== FUSION EVALUATION ======")
    print(f"Total samples : {len(df)}")
    print(f"Accuracy      : {acc:.4f}\n")

    print("Confusion Matrix (GT rows × Pred cols)")
    print("             CALIBRATE   HOLD")
    print(f"CALIBRATE     {cm[0][0]:10d} {cm[0][1]:6d}")
    print(f"HOLD          {cm[1][0]:10d} {cm[1][1]:6d}")

    print("\nCritical Errors")
    print(f"False CALIBRATE (HOLD → CALIBRATE): {cm[1][0]}")
    print(f"False HOLD (CALIBRATE → HOLD)     : {cm[0][1]}")
    print("===============================")

if __name__ == "__main__":
    main()