
import torch
import numpy as np
import pandas as pd
from captum.attr import IntegratedGradients

class IntegratedGradientsExplainer:
    def __init__(self, model):
        """
        Wrapper for Captum's Integrated Gradients.
        
        Args:
            model: PyTorch model to explain.
        """
        self.model = model
        self.ig = IntegratedGradients(model)

    def get_local_report(self, input_tensor: torch.Tensor, target: int = 0, baseline: torch.Tensor = None, n_steps: int = 50):
        """
        Compute Integrated Gradients attributions.

        Args:
            input_tensor: Input tensor of shape (batch_size, seq_len, n_features).
            target: Target class index / output index to explain.
            baseline: Baseline tensor (reference). Defaults to zeros.
            n_steps: Number of steps for approximation.

        Returns:
            attributions: Numpy array of attributions (batch_size, seq_len, n_features).
            delta: Convergence delta.
        """
        if baseline is None:
            baseline = torch.zeros_like(input_tensor)
        
        if input_tensor.device != next(self.model.parameters()).device:
             input_tensor = input_tensor.to(next(self.model.parameters()).device)
             baseline = baseline.to(next(self.model.parameters()).device)

        attributions, delta = self.ig.attribute(
            input_tensor, 
            baseline, 
            target=target, 
            n_steps=n_steps, 
            return_convergence_delta=True
        )
        
        return attributions.detach().cpu().numpy(), delta.detach().cpu().numpy()
