import pandas as pd
import matplotlib.pyplot as plt

# Load fusion log
df = pd.read_csv("fusion_log.csv")

plt.figure(figsize=(8,5))

plt.hist(df["sensor_cal_prob"], bins=30, alpha=0.5, label="Sensor Model")
plt.hist(df["image_cal_prob"], bins=30, alpha=0.5, label="Image Model")
plt.hist(df["fused_cal_prob"], bins=30, alpha=0.7, label="Fusion Model")

plt.xlabel("CALIBRATE Probability")
plt.ylabel("Frequency")
plt.title("Probability Distribution Comparison")
plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()
plt.show()
