# src/sensor_model.py
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras import layers, models
from tensorflow.keras.losses import BinaryCrossentropy


# CONFIG
NUM_SAMPLES = 5000
SEQUENCE_LENGTH = 30
EPOCHS = 30
BATCH_SIZE = 32
CSV_PATH = "data/sensor/imu_synthetic_data_enhanced.csv"
SAVED_MODEL_PATH = "models/imu_sequential_lstm.keras"
TRAIN_SPLIT = 0.8

# ---------- sensor probability override ----------
def override_sensor_prob(value=None, default_prob=None):
    if value is not None:
        return float(value)
    return default_prob

# ---------- utility ----------
def create_sequences(features, labels, seq_length=SEQUENCE_LENGTH):
    X_seq, Y_seq = [], []
    for i in range(seq_length - 1, len(features)):
        X_seq.append(features[i - seq_length + 1:i + 1])
        Y_seq.append(labels[i])
    return np.array(X_seq), np.array(Y_seq)

# ---------- dataset generation (ported from your Colab) ----------
def generate_imu_csv(csv_path=CSV_PATH, num_samples=NUM_SAMPLES):
    np.random.seed(42)
    regime = np.zeros(num_samples, dtype=int)
    block_size = 1000
    regime = np.random.choice([0, 1], size=num_samples, p=[0.5, 0.5])

    pitch_rw_sigma = np.where(regime == 0, 0.02, 0.08)
    roll_rw_sigma  = np.where(regime == 0, 0.02, 0.08)
    tilt_rw_sigma  = np.where(regime == 0, 0.01, 0.04)

    pitch_true = np.zeros(num_samples)
    roll_true  = np.zeros(num_samples)
    tilt_true  = np.zeros(num_samples)
    pitch_true[0] = np.random.uniform(-5, 5)
    roll_true[0]  = np.random.uniform(-5, 5)
    tilt_true[0]  = np.random.uniform(0, 10)

    for t in range(1, num_samples):
        d_pitch = np.random.normal(0, pitch_rw_sigma[t]) + 0.05 * (roll_true[t - 1] / 20.0)
        d_roll  = np.random.normal(0, roll_rw_sigma[t])  + 0.05 * (pitch_true[t - 1] / 20.0)
        d_tilt  = np.random.normal(0, tilt_rw_sigma[t])
        pitch_true[t] = np.clip(pitch_true[t - 1] + d_pitch, -20, 20)
        roll_true[t]  = np.clip(roll_true[t - 1] + d_roll,  -20, 20)
        tilt_true[t]  = np.clip(tilt_true[t - 1] + d_tilt,   0, 30)

    pitch_bias = np.random.uniform(-0.5, 0.5)
    roll_bias  = np.random.uniform(-0.5, 0.5)
    tilt_bias  = np.random.uniform(-0.3, 0.3)
    pitch_scale = np.random.uniform(0.98, 1.02)
    roll_scale  = np.random.uniform(0.98, 1.02)
    tilt_scale  = np.random.uniform(0.99, 1.01)

    pitch = pitch_true * pitch_scale + pitch_bias + np.random.normal(0, 0.1, num_samples)
    roll = roll_true * roll_scale + roll_bias + np.random.normal(0, 0.1, num_samples)
    tilt = tilt_true * tilt_scale + tilt_bias + np.random.normal(0, 0.05, num_samples)

    pitch_rate = np.diff(pitch, prepend=pitch[0])
    roll_rate = np.diff(roll, prepend=roll[0])
    max_motion_rate = np.max(np.abs(pitch_rate) + np.abs(roll_rate))

    adaptive_threshold = (
        15 + 0.1 * pitch + 0.15 * roll - 0.08 * tilt
        + 2 * np.sin(pitch * np.pi / 180)
        - 3 * (np.abs(pitch_rate) + np.abs(roll_rate)) / (max_motion_rate + 1e-6)
    )

    feature_combination = tilt * 1.5 + 0.3 * pitch + 0.4 * roll
    decision = (feature_combination > adaptive_threshold).astype(int)

    # Inject label noise
    noise_mask = np.random.rand(num_samples) < 0.05
    decision[noise_mask] = 1 - decision[noise_mask]

    df = pd.DataFrame({
        "pitch": pitch,
        "roll": roll,
        "tilt": tilt,
        "adaptive_threshold": adaptive_threshold,
        "feature_combination": feature_combination,
        "ground_truth_decision": decision
    })

    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"[sensor_model] Saved synthetic IMU CSV -> {csv_path}")
    return csv_path

# ---------- model build / train / save ----------
def build_lstm(seq_length=SEQUENCE_LENGTH):
    model = models.Sequential([
        layers.LSTM(64, return_sequences=True, input_shape=(seq_length, 3)),
        layers.Dropout(0.2),
        layers.LSTM(32),
        layers.Dropout(0.2),
        layers.Dense(64, activation="relu"),
        layers.Dense(1, activation="sigmoid")
    ], name="imu_sequential_lstm")
    model.compile(optimizer="adam",  loss=BinaryCrossentropy(label_smoothing=0.1), metrics=["accuracy"])
    return model

def train_from_csv(csv_path=CSV_PATH, save_path=SAVED_MODEL_PATH, epochs=EPOCHS, batch_size=BATCH_SIZE):
    df = pd.read_csv(csv_path)
    X = df[["pitch","roll","tilt"]].values.astype(float)
    y = df["ground_truth_decision"].values.astype(int)
    scaler = StandardScaler()
    X_norm = scaler.fit_transform(X)
    joblib.dump(scaler, "models/imu_scaler.save")
    X_seq, y_seq = create_sequences(X_norm, y, SEQUENCE_LENGTH)

    X_train, X_test, y_train, y_test = train_test_split(X_seq, y_seq, test_size=(1-TRAIN_SPLIT), shuffle=True)
    model = build_lstm()
    print("[sensor_model] Training LSTM...")
    model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, validation_data=(X_test, y_test), verbose=1)
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"[sensor_model] Eval -> loss: {loss:.4f}, acc: {acc*100:.2f}%")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    model.save(save_path)
    print(f"[sensor_model] Saved LSTM model -> {save_path}")
    return save_path, scaler

# ---------- inference helpers ----------
def prepare_last_sequence(csv_path):
    df = pd.read_csv(csv_path)
    X = df[['pitch', 'roll', 'tilt']].values
    scaler = joblib.load("models/imu_scaler.save")
    X_norm = scaler.transform(X)
    seq = X_norm[-SEQUENCE_LENGTH:]          # (10, 3)
    seq = np.expand_dims(seq, axis=0)        # (1, 10, 3)
    latest_tilt=float(df["tilt"].iloc[-1])
    return seq, latest_tilt
    
# ---------- NEW: numerical calibration computation ----------
def compute_calibration_from_sensor(csv_path, ideal_angle=3.0):
    """
    Reads the latest tilt value and computes:
        delta_angle = ideal_angle - current_tilt
    Returns (current_tilt, delta_angle)
    """

    df = pd.read_csv(csv_path)

    if "tilt" not in df.columns:
        raise ValueError("Column 'tilt' not found in sensor CSV")

    current_tilt = float(df["tilt"].iloc[-1])

    delta_angle = ideal_angle - current_tilt

    return current_tilt, delta_angle


def load_sensor_model(path=SAVED_MODEL_PATH):
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return models.load_model(path)

def predict_sensor_prob(model, sequence):
    p = model.predict(sequence, verbose=0)[0][0]
    p = max(0.05, min(p, 0.9))
    return float(p)

# ---------- NEW: numerical calibration computation ----------
def compute_calibration_from_sensor(csv_path, ideal_angle=3.0):
    """
    Reads the latest tilt value and computes:
        delta_angle = ideal_angle - current_tilt
    Returns (current_tilt, delta_angle)
    """

    df = pd.read_csv(csv_path)

    if "tilt" not in df.columns:
        raise ValueError("Column 'tilt' not found in sensor CSV")

    current_tilt = float(df["tilt"].iloc[-1])

    delta_angle = np.clip(ideal_angle - current_tilt,-2.0,2.0)

    return current_tilt, delta_angle

# ---------- quick CLI ----------
if __name__ == "__main__":
    csv = generate_imu_csv()
    train_from_csv(csv)
