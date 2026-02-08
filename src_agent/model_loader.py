# model_loader.py
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.metrics import Metric
from sklearn.metrics import f1_score, classification_report, confusion_matrix

class MacroF1(Metric):
    """
    Placeholder for custom Macro F1 metric.
    """
    def __init__(self, name="macro_f1", masked_class=None, **kwargs):
        super(MacroF1, self).__init__(name=name, **kwargs)
        self.masked_class = masked_class

    def update_state(self, y_true, y_pred, sample_weight=None):
        # Placeholder: implement if needed
        pass

    def result(self):
        return 0.0

    def reset_state(self):
        pass


def load_model(model_path):
    """
    Load a Keras model with the MacroF1 custom metric.
    """
    model = keras.models.load_model(
        model_path,
        custom_objects={"MacroF1": MacroF1},
        compile=False
    )
    print(f"Loaded model from {model_path}")
    model.summary()
    return model


def predict_last_timestep(model, X_padded):
    """
    Predict raw outputs and return last timestep probabilities.
    
    Args:
        model: keras.Model
        X_padded: np.array, input sequences
    
    Returns:
        y_pred_proba: np.array, raw predictions
        y_pred_last: np.array, last timestep probabilities
        y_pred_binary: np.array, thresholded binary predictions
    """
    y_pred_proba = model.predict(X_padded, batch_size = 64)
    print("Raw prediction shape:", y_pred_proba.shape)

    # Take last timestep probability for each sequence
    y_pred_last = y_pred_proba[:, -1, 0]
    print("y_pred_last shape:", y_pred_last.shape)

    # Convert to binary
    y_pred_binary = (y_pred_last >= 0.5).astype(int)
    print("Unique predicted classes:", np.unique(y_pred_binary))

    return y_pred_proba, y_pred_last, y_pred_binary


def evaluate_predictions(y_true, y_pred_binary, padding_value=-100.0):
    """
    Evaluate predictions using macro F1, classification report, and confusion matrix.
    
    Args:
        y_true: np.array, shape (n_samples, sequence_length, 1) or (n_samples,)
        y_pred_binary: np.array, shape (n_samples,)
        padding_value: float, value used for padding (default: -100.0)
    
    Returns:
        macro_f1: float
    """
    # Extract last timestep if y_true is a sequence
    if len(y_true.shape) == 3:
        y_true_last = y_true[:, -1, 0]
    elif len(y_true.shape) == 2:
        y_true_last = y_true[:, -1]
    else:
        y_true_last = y_true
    
    # Filter out padding values if needed
    mask = y_true_last != padding_value
    y_true_filtered = y_true_last[mask]
    y_pred_filtered = y_pred_binary[mask]
    
    print(f"Filtered {np.sum(~mask)} padded samples, evaluating on {len(y_true_filtered)} samples")
    
    macro_f1 = f1_score(y_true_filtered, y_pred_filtered, average='macro')
    print("Macro F1 Score:", round(macro_f1, 4))

    print("\nClassification Report:")
    print(classification_report(y_true_filtered, y_pred_filtered))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_true_filtered, y_pred_filtered))

    return macro_f1

