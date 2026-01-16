import sys
import os
import numpy as np

# Add project root to path
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(PROJECT_ROOT)

from src.fusion_model import decide_label

fused_probs = np.linspace(0.0, 1.0, 21)
thresholds = [0.3, 0.5, 0.7]

print("\n==== THRESHOLD SWEEP ====\n")
for t in thresholds:
    print(f"Threshold = {t}")
    for p in fused_probs:
        decision = decide_label(p,t)
        print(f"  fused_prob={p:.2f} → {decision}")
    print("-" * 30)
