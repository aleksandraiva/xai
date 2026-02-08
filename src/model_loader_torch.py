import numpy as np
import torch
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from darts.models import NBEATSModel
import pickle

def get_device():
    """Pick best available device (MPS on your M5, else CUDA, else CPU)."""
    if torch.backends.mps.is_available():
        dev = torch.device("mps")
    elif torch.cuda.is_available():
        dev = torch.device("cuda")
    else:
        dev = torch.device("cpu")
    print(f"Using device: {dev}")
    return dev


def load_torch_model(model_path, device=None):
    """
    Load TorchScript model saved via torch.jit.save / scripted_model.save.
    """
    if device is None:
        device = get_device()
    model = torch.jit.load(model_path, map_location=device)
    model.eval()
    print(f"Loaded TorchScript model from {model_path}")
    return model

def load_nbeats_model(model_path, device):
    """Load a saved Darts N-BEATS model"""
    try:
        model = NBEATSModel.load(model_path)
        
        # Set fitted flag for single-series trained models
        model._fit_called = True
        
        # Check if internal model exists
        if model.model is None:
            raise ValueError(
                "Internal PyTorch Lightning model is None after loading. "
                "The model file may be corrupted or saved incorrectly. "
                "Please re-save the model using model.save('path/to/model.pkl')"
            )
        
        # Verify the model is usable
        print(f"Loaded N-BEATS model: {type(model).__name__}")
        print(f"Internal model type: {type(model.model).__name__}")
        print(f"Model is on device: {next(model.model.parameters()).device if hasattr(model.model, 'parameters') else 'unknown'}")
        if model == None:
            raise ValueError("Loaded model is None.")
        return model
        
    except Exception as e:
        raise ValueError(
            f"Failed to load Darts N-BEATS model from {model_path}. "
            f"Error: {str(e)}. "
            f"Ensure the model was saved correctly with model.save('path.pkl')"
        )

def _forward_logits(model, xb):
    """
    Forward pass that always returns logits.
    Your model returns (logits, (h,c)), but other models may return just logits.
    """
    out = model(xb)
    if isinstance(out, (tuple, list)):
        return out[0]
    return out


def predict_last_timestep_torch(model, X_padded, device=None, batch_size=64):
    """
    Mirror of TF predict_last_timestep, but for torch models.

    Works for logits of shape:
      - (N, 1) or (N,)      -> sequence classifier
      - (N, T, 1) or (N, T) -> per-timestep classifier

    Returns
    -------
    y_pred_proba : np.ndarray
      If per-timestep model: (N, T, 1)
      Else: (N, 1)
    y_pred_last : np.ndarray
      (N,)
    y_pred_binary : np.ndarray
      (N,)
    """
    if device is None:
        device = get_device()

    X_padded = np.asarray(X_padded, dtype=np.float32)
    N = X_padded.shape[0]
    probs_list = []

    model.eval()
    with torch.no_grad():
        for i in range(0, N, batch_size):
            chunk = X_padded[i:i + batch_size]
            xb = torch.from_numpy(chunk).to(device).float()

            logits = _forward_logits(model, xb)
            probs = torch.sigmoid(logits)

            probs_list.append(probs.detach().cpu().numpy())

    y_pred_proba = np.concatenate(probs_list, axis=0)
    print("Raw prediction shape:", y_pred_proba.shape)

    # last timestep probability
    if y_pred_proba.ndim == 3:          # (N,T,1)
        y_pred_last = y_pred_proba[:, -1, 0]
    elif y_pred_proba.ndim == 2:        # (N,1) or (N,T)
        if y_pred_proba.shape[1] == 1:
            y_pred_last = y_pred_proba[:, 0]
        else:
            y_pred_last = y_pred_proba[:, -1]
    else:                               # (N,)
        y_pred_last = y_pred_proba

    y_pred_binary = (y_pred_last >= 0.5).astype(int)
    print("y_pred_last shape:", y_pred_last.shape)
    print("Unique predicted classes:", np.unique(y_pred_binary))

    return y_pred_proba, y_pred_last, y_pred_binary


def wrap_torch_model(model, device):

    def wrapper(x_np):
        """
        TimeSHAP wrapper for PyTorch
        """

        x_np = np.asarray(x_np, dtype=np.float32)

        # Expected full shape: (batch, T, F) = (N, 13, 33)
        F = model.lstm.input_size  
        
        # Case A: empty → return zeros
        if x_np.size == 0:
            return np.zeros((1, 1), dtype=np.float32)

        # Case B: (T, F) → add batch dimension
        if x_np.ndim == 2:
            x_np = x_np[None, :, :]  # → (1, T, F)

        # Case C: (F,) → one timestep, one sample
        if x_np.ndim == 1:
            x_np = x_np.reshape(1, 1, -1)  # → (1, 1, F)

        # Case D: ensure last dimension is features
        if x_np.ndim == 3 and x_np.shape[-1] != F:
            raise ValueError(
                f"Feature mismatch: model expects {F}, "
                f"but wrapper received {x_np.shape[-1]}"
            )

        # Case E: ensure seq_len ≥ 1
        if x_np.shape[1] == 0:
            x_np = x_np.reshape(x_np.shape[0], 1, F)

        xb = torch.from_numpy(x_np).to(device)

        with torch.no_grad():
            output = model(xb)      # model returns (logits, (h,c))
            logits = output[0] if isinstance(output, (tuple, list)) else output
            probs = torch.sigmoid(logits)

        probs_np = probs.cpu().numpy()
        
        if probs_np.ndim == 1:
            # (N,) 
            out = probs_np.reshape(-1, 1)

        elif probs_np.ndim == 2:
            # (N, T) or (N, 1)
            out = probs_np[:, -1].reshape(-1, 1)

        else:
            raise ValueError(f"Unexpected model output shape: {probs_np.shape}")

        return out.astype(np.float32)

    return wrapper