# src/fusion_model.py
def weighted_fusion(sensor_prob, image_prob, w_sensor=0.6, w_image=0.4):
    # Confidence-based adaptive fusion (better for MPU9250 noise)

    sensor_conf = abs(sensor_prob - 0.5) * 2
    image_conf = abs(image_prob - 0.5) * 2

    total_conf = sensor_conf + image_conf

    if total_conf == 0:
        w_sensor = 0.5
        w_image = 0.5
    else:
        w_sensor = sensor_conf / total_conf
        w_image = image_conf / total_conf

    fused_cal = w_sensor * sensor_prob + w_image * image_prob
    fused_hold = 1 - fused_cal

    return fused_cal, fused_hold

def decide_label(
    fused_cal,
    fused_hold,
    latest_tilt=None,
    ideal_angle=3.0,
    stability_margin=0.05,
):
    """
    Returns structured decision including calibration magnitude.
    stability_margin prevents oscillation near equal probabilities.
    """

    if abs(fused_cal - fused_hold) < stability_margin:
        return {
            "decision": "UNSTABLE",
            "target_angle": None,
            "delta_angle": 0.0,
        }

    if fused_cal > fused_hold:
        delta = ideal_angle - latest_tilt if latest_tilt is not None else 0.0
        return {
            "decision": "CALIBRATE",
            "target_angle": ideal_angle,
            "delta_angle": delta,
        }

    else:
        return {
            "decision": "HOLD",
            "target_angle": latest_tilt,
            "delta_angle": 0.0,
        }

