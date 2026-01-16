# src/fusion_model.py
def weighted_fusion(sensor_prob, image_prob, w_sensor=0.5, w_image=0.5):
    sensor_cal = sensor_prob
    sensor_hold = 1 - sensor_prob

    image_cal = image_prob
    image_hold = 1 - image_prob

    fused_cal = w_sensor * sensor_cal + w_image * image_cal
    fused_hold = w_sensor * sensor_hold + w_image * image_hold

    total = fused_cal + fused_hold
    fused_cal /= total
    fused_hold /= total

    return fused_cal, fused_hold

def decide_label(fused_cal, fused_hold):
    return "CALIBRATE" if fused_cal > fused_hold else "HOLD"

