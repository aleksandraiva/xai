# src/integrated_gradients.py
import numpy as np

# Optional imports for framework support
try:
    import tensorflow as tf
    HAS_TF = True
except ImportError:
    HAS_TF = False

try:
    import torch
    from captum.attr import IntegratedGradients
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

def compute_ig_importance_local(model, X_sample, feature_cols, target=0, steps=50):
    """
    Computes Integrated Gradients (IG) for Time Series models (PyTorch or TensorFlow).
    
    Args:
        model: The model object.
        X_sample: Single input sample (Time, Features).
        feature_cols: List of feature names.
        target: Output index to explain.
        steps: Number of interpolation steps.
        
    Returns:
        attr: Raw attribution matrix (Time, Features).
        feat_imp: Global feature importance scores (Features,).
        fig: None (Visualization disabled for agent speed).
    """
    
    # 1. TENSORFLOW / KERAS
    if HAS_TF and isinstance(model, (tf.keras.Model, tf.Module)):
        # Add batch dim: (1, T, F)
        if X_sample.ndim == 2:
            input_tensor = tf.convert_to_tensor(X_sample[np.newaxis, ...], dtype=tf.float32)
        else:
            input_tensor = tf.convert_to_tensor(X_sample, dtype=tf.float32)

        baseline = tf.zeros_like(input_tensor)
        alphas = tf.linspace(start=0.0, stop=1.0, num=steps+1)
        
        # Interpolation: (steps+1, 1, T, F)
        alphas_reshaped = tf.cast(alphas, tf.float32)[:, tf.newaxis, tf.newaxis, tf.newaxis]
        interpolated = baseline + alphas_reshaped * (input_tensor - baseline)
        
        # Reshape for batch prediction: ((steps+1), T, F)
        interpolated_flat = tf.reshape(interpolated, (-1, X_sample.shape[0], X_sample.shape[1]))

        with tf.GradientTape() as tape:
            tape.watch(interpolated_flat)
            preds = model(interpolated_flat)
            score = preds[:, target] if preds.shape[-1] > 1 else preds
            
        grads = tape.gradient(score, interpolated_flat)
        avg_grads = tf.reduce_mean(grads, axis=0)
        
        diff = input_tensor[0] - baseline[0]
        attr = (diff * avg_grads).numpy()

    # 2. PYTORCH
    elif HAS_TORCH and isinstance(model, torch.nn.Module):
        model.eval()
        input_tensor = torch.tensor(X_sample).unsqueeze(0).float()
        
        # Auto-detect device
        try:
            device = next(model.parameters()).device
            input_tensor = input_tensor.to(device)
        except: pass
            
        ig = IntegratedGradients(model)
        attr_tensor = ig.attribute(input_tensor, target=target, n_steps=steps)
        attr = attr_tensor.squeeze(0).cpu().detach().numpy()

    else:
        raise ValueError("Model not recognized. Must be Keras/TensorFlow or PyTorch.")

    # 3. AGGREGATION
    feat_imp = np.sum(attr, axis=0)
    
    return attr, feat_imp, None