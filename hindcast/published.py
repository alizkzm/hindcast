"""Published ground truth of Benchmark A: TimeTic (Yao et al., 2025, arXiv:2509.23695), Appendix B, Table C.

Test MASE after fine-tuning all parameters for one epoch with AdamW, learning rate 1e-5, batch size 32 (TimeTic's protocol), for
10 models x 10 GIFT-Eval datasets x 3 horizons. Transcribed from page 18 of the arXiv PDF and checked value by value against the
PDF's text layer.

Column names in the paper -> our model names. Two headers of Table C differ from the model list in TimeTic's text, which names
Chronos-tiny/mini and Moirai-small/base: we read "Chronos-base" as chronos-t5-mini and "Moirai-large" as moirai-base.
TimeTic does not give the Moirai version; we use 1.1-R.
"""
COLUMNS = ["chronos-t5-tiny", "chronos-t5-mini", "chronos-bolt-base", "chronos-bolt-small", "moirai-base", "moirai-small",
           "timemoe-50m", "timemoe-200m", "timesfm-1.0-200m", "timesfm-2.0-500m"]
PAPER_HEADERS = ["Chronos-tiny", "Chronos-base", "Chronos-bolt-base", "Chronos-bolt-small", "Moirai-large", "Moirai-small",
                 "Time-MoE-50M", "Time-MoE-200M", "TimesFM-200M", "TimesFM-500M"]

TABLE_C = {
    "short": {
        "kdd_cup":       [1.085, 0.997, 0.763, 0.850, 1.025, 1.004, 0.916, 0.993, 1.092, 0.972],
        "jena_weather":  [2.314, 1.752, 1.557, 1.515, 1.905, 1.523, 1.422, 1.285, 1.229, 1.158],
        "ett2":          [1.161, 1.194, 1.036, 1.007, 1.064, 1.090, 1.085, 1.093, 1.134, 1.084],
        "electricity":   [1.135, 0.945, 0.941, 0.872, 1.062, 1.203, 0.938, 0.947, 1.355, 1.206],
        "solar":         [1.412, 1.322, 1.367, 1.456, 1.447, 1.493, 1.332, 1.419, 2.359, 90.266],
        "bizitobs_l2c":  [22.862, 24.728, 26.104, 23.926, 23.906, 22.882, 26.300, 26.651, 28.019, 23.775],
        "bitbrains_rnd": [2.276, 2.155, 2.053, 2.163, 2.392, 2.884, 2.059, 2.008, 2.635, 14.073],
        "bizitobs_app":  [27.718, 32.653, 28.002, 27.819, 22.586, 36.356, 22.889, 21.443, 28.340, 28.237],
        "sz_taxi":       [0.884, 0.877, 0.828, 0.819, 0.808, 0.843, 0.807, 0.813, 0.812, 0.818],
        "loop_seattle":  [1.999, 1.862, 1.798, 1.650, 1.662, 1.669, 1.568, 1.552, 17.183, 36.487],
    },
    "medium": {
        "kdd_cup":       [1.483, 1.240, 0.706, 0.812, 1.158, 1.103, 1.164, 1.145, 1.099, 1.034],
        "jena_weather":  [1.610, 1.258, 0.977, 0.944, 1.208, 0.998, 1.180, 1.123, 1.123, 0.831],
        "ett2":          [1.474, 1.219, 1.021, 1.046, 1.043, 1.059, 1.186, 1.096, 1.169, 1.164],
        "electricity":   [1.303, 1.130, 1.040, 1.020, 1.096, 1.222, 1.297, 1.262, 1.364, 1.285],
        "solar":         [1.270, 0.968, 1.153, 1.262, 1.169, 1.118, 0.767, 0.871, 1.694, 243.011],
        "bizitobs_l2c":  [1.147, 1.125, 1.222, 1.128, 0.991, 1.003, 1.688, 1.661, 1.331, 1.184],
        "bitbrains_rnd": [1.895, 1.742, 1.419, 1.702, 2.076, 2.818, 3.501, 2.743, 2.306, 19.307],
        "bizitobs_app":  [12.494, 9.412, 1.765, 1.867, 2.314, 8.932, 2.750, 2.046, 6.429, 7.151],
        "sz_taxi":       [0.901, 0.914, 0.816, 0.804, 0.797, 0.817, 0.827, 0.821, 0.843, 0.815],
        "loop_seattle":  [1.152, 0.857, 0.890, 0.850, 0.798, 0.753, 1.175, 0.970, 8.250, 49.073],
    },
    "long": {
        "kdd_cup":       [1.778, 1.291, 0.850, 0.942, 1.193, 1.137, 1.395, 1.249, 1.229, 1.134],
        "jena_weather":  [2.172, 1.387, 1.202, 1.152, 1.451, 1.163, 1.749, 1.710, 1.271, 1.080],
        "ett2":          [2.145, 2.043, 1.010, 1.181, 1.112, 1.171, 2.436, 2.062, 1.179, 1.171],
        "electricity":   [1.552, 1.314, 1.132, 1.132, 1.272, 1.347, 3.696, 3.162, 1.683, 1.540],
        "solar":         [1.355, 0.916, 1.031, 1.161, 1.015, 1.109, 0.843, 0.946, 1.848, 645.042],
        "bizitobs_l2c":  [1.140, 1.127, 0.783, 0.804, 0.562, 0.966, 0.992, 0.982, 1.246, 1.138],
        "bitbrains_rnd": [1.861, 1.545, 1.161, 1.181, 1.740, 2.181, 1.590, 1.742, 2.104, 22.836],
        "bizitobs_app":  [59.969, 10.745, 2.274, 2.712, 3.680, 9.136, 5.120, 3.313, 8.389, 9.672],
        "sz_taxi":       [0.874, 0.932, 0.810, 0.816, 0.776, 0.787, 0.817, 0.809, 0.834, 0.792],
        "loop_seattle":  [1.251, 0.919, 0.864, 0.851, 0.977, 0.785, 1.065, 1.012, 10.794, 158.589],
    },
}


def ground_truth(recipe="base"):
    """{(model, dataset, horizon, recipe): fine-tuned test MASE}, in the format of analyse_a.ground_truth."""
    return {(m, ds, hz, recipe): v for hz, rows in TABLE_C.items() for ds, vals in rows.items() for m, v in zip(COLUMNS, vals)}


def models():
    return list(COLUMNS)
