import numpy as np
import joblib
import os
from utils import compress_to_uint8, decompress_from_uint8


def quantize_main():
    """Entry for quantization logic."""
    print("[QZ] Loading model artifact...")
    mdl = joblib.load("model.joblib")

    # Extract params
    weights = mdl.coef_
    offset = mdl.intercept_

    print(f"[QZ] Coefficient shape: {weights.shape}")
    print(f"[QZ] Intercept: {offset}")
    print(f"[QZ] Coefficients: {weights}")

    # Save uncompressed params
    initial_params = {
        'coef': weights,
        'intercept': offset
    }
    os.makedirs("models", exist_ok=True)
    joblib.dump(initial_params, "models/unquant_params.joblib")

    # Quantize
    q_coef, min_c, max_c = compress_to_uint8(weights)
    q_offset, min_b, max_b = compress_to_uint8(np.array([offset]))
    print(f"\n[QZ] Quantizing offset (8-bit, per-coefficient)...")
    print(f"[QZ] offset value: {offset:.8f}")
    quantized_params = {
        'quant_coef8': q_coef,
        'coef8_min': min_c,
        'coef8_max': max_c,
        'quant_intercept8': q_offset[0],
        'int8_min': min_b[0],
        'int8_max': max_b[0]
    }
    joblib.dump(quantized_params, "models/quant_params.joblib", compress=3)
    print("[QZ] Quantized params saved to models/quant_params.joblib")

    sz_quant = os.path.getsize("models/quant_params.joblib")
    sz_orig = os.path.getsize("model.joblib")
    print(f"[QZ] Model size (orig): {sz_orig/1024:.2f} KB")
    print(f"[QZ] Model size (quant): {sz_quant/1024:.2f} KB")
    print(f"[QZ] Size delta: {(sz_orig-sz_quant)/1024:.2f} KB")

    # Dequantize for test
    d_coef = decompress_from_uint8(q_coef, min_c, max_c)
    d_offset = decompress_from_uint8(np.array([quantized_params['quant_intercept8']]), np.array([quantized_params['int8_min']]), np.array([quantized_params['int8_max']]))[0]

    # Error checks
    err_coef = np.abs(weights - d_coef).max()
    err_offset = np.abs(offset - d_offset)
    print(f"[QZ] Max coef error: {err_coef:.8f}")
    print(f"[QZ] offset error: {err_offset:.8f}")

    # Inference test
    from utils import fetch_data_split
    X_tr, X_te, y_tr, y_te = fetch_data_split()
    pred_manual = X_te[:5] @ d_coef + d_offset

    print("\n[QZ] Inference check (first 5):")
    print(f"[QZ] Manual dequant forecast: {pred_manual}")

    diff = np.abs(mdl.predict(X_te[:5]) - pred_manual)
    print(f"[QZ] Abs diff: {diff}")
    print(f"[QZ] Max diff: {diff.max()}")
    print(f"[QZ] Mean diff: {diff.mean()}")
    if diff.max() < 0.1:
        print(f"[QZ] Quantization quality: good (max diff: {diff.max():.6f})")
    elif diff.max() < 1.0:
        print(f"[QZ] Quantization quality: ok (max diff: {diff.max():.6f})")
    else:
        print(f"[QZ] Quantization quality: poor (max diff: {diff.max():.6f})")

    # Prediction errors for quantized
    max_pred_err = np.max(np.abs(y_te - (X_te @ d_coef + d_offset)))
    mean_pred_err = np.mean(np.abs(y_te - (X_te @ d_coef + d_offset)))
    print(f"[QZ] Max Prediction Error (quant): {max_pred_err:.4f}")
    print(f"[QZ] Mean Prediction Error (quant): {mean_pred_err:.4f}")
    print("\n[QZ] Quantization done!\n")

    # R2/MSE for quantized
    y_pred_quant = X_te @ d_coef + d_offset
    from utils import compute_scores
    r2_quant, mse_quant = compute_scores(y_te, y_pred_quant)
    print(f"[QZ] R2 (quant): {r2_quant:.4f}")
    print(f"[QZ] MSE (quant): {mse_quant:.4f}")


if __name__ == "__main__":
    quantize_main()
