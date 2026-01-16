import matplotlib.pyplot as plt

models = ["Sensor Model", "Image Model", "Fusion Model"]
accuracy = [93, 95, 100]  # replace with exact values if you compute

plt.figure(figsize=(6,4))
plt.bar(models, accuracy)
plt.ylabel("Accuracy (%)")
plt.title("Accuracy Comparison of PAPI Decision Models")
plt.ylim(0, 100)
plt.grid(axis="y", alpha=0.3)
plt.show()