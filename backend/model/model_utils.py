"""
MediVision AI - Model Utilities
Helper functions for model operations, data analysis, and visualization.
"""

import os
import torch
import numpy as np
from PIL import Image
import json


def get_device():
    """Get the best available device (CUDA > CPU)."""
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')


def count_parameters(model):
    """Count total and trainable parameters."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def load_training_metrics(metrics_path=None):
    """Load training metrics from JSON file."""
    if metrics_path is None:
        metrics_path = os.path.join(os.path.dirname(__file__), 'training_metrics.json')
    
    if os.path.exists(metrics_path):
        with open(metrics_path, 'r') as f:
            return json.load(f)
    return None


def validate_image(image_path):
    """Validate that a file is a valid image."""
    try:
        img = Image.open(image_path)
        img.verify()
        return True
    except Exception:
        return False


def get_image_info(image_path):
    """Get basic image information."""
    try:
        img = Image.open(image_path)
        return {
            'width': img.width,
            'height': img.height,
            'mode': img.mode,
            'format': img.format,
            'size_kb': round(os.path.getsize(image_path) / 1024, 2)
        }
    except Exception as e:
        return {'error': str(e)}


def generate_gradcam(model, input_tensor, target_layer, class_idx=None):
    """
    Generate Grad-CAM heatmap for model interpretability.
    (Simplified version - can be extended with full Grad-CAM implementation)
    """
    model.eval()
    gradients = []
    activations = []
    
    def forward_hook(module, input, output):
        activations.append(output.detach())
    
    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0].detach())
    
    forward_handle = target_layer.register_forward_hook(forward_hook)
    backward_handle = target_layer.register_full_backward_hook(backward_hook)
    
    output = model(input_tensor)
    
    if class_idx is None:
        class_idx = output.argmax(dim=1).item()
    
    model.zero_grad()
    output[0, class_idx].backward()
    
    forward_handle.remove()
    backward_handle.remove()
    
    # Compute Grad-CAM
    grad = gradients[0]
    act = activations[0]
    weights = torch.mean(grad, dim=[2, 3], keepdim=True)
    cam = torch.sum(weights * act, dim=1, keepdim=True)
    cam = torch.relu(cam)
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    
    return cam.squeeze().cpu().numpy()
