import matplotlib.pyplot as plt

models = ["Sensor", "Image", "Fusion"]
false_calibrate = [6, 2, 0]
false_hold = [3, 5, 0]

plt.figure(figsize=(6,4))
plt.bar(models, false_calibrate, label="False CALIBRATE")
plt.bar(models, false_hold, bottom=false_calibrate, label="False HOLD")

plt.ylabel("Error Count")
plt.title("Error Comparison Across Models")
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.show()