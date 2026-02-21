"""
MediVision AI - Prediction Module
==================================

Handles loading MediVisionNet (EfficientNet-B0 + SE + CBAM) and
making predictions on chest X-ray images.

The model architecture MUST match what was used during training
(defined in backend/model/architecture.py).
"""

import os
import torch
from torchvision import transforms
from PIL import Image
import numpy as np

# Import the exact same architecture used for training
from backend.model.architecture import MediVisionNet


class PneumoniaClassifier:
    """
    Classifier for chest X-ray pneumonia detection.

    Architecture: MediVisionNet
      • EfficientNet-B0 backbone (ImageNet pre-trained)
      • Squeeze-and-Excitation (SE) channel attention
      • CBAM dual attention (channel + spatial)
      • Dense classifier with BN + dropout
    """

    CLASS_NAMES = ['NORMAL', 'PNEUMONIA']
    INPUT_SIZE = 224

    def __init__(self, model_path=None):
        """Initialize the classifier."""
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.model_trained = False
        self.transform = self._get_transforms()

        if model_path is None:
            model_path = os.path.join(os.path.dirname(__file__), 'medivision_model.pth')

        if os.path.exists(model_path):
            self._load_model(model_path)
            print(f"[MediVision AI] Trained model loaded from {model_path}")
        else:
            print(f"[MediVision AI] No trained model at {model_path}")
            print("[MediVision AI] Using MediVisionNet with untrained classifier.")
            print("[MediVision AI] Run 'python -m backend.model.train' to train first.")
            self._create_model()

    def _get_transforms(self):
        """Image preprocessing (matches training val/test transforms)."""
        return transforms.Compose([
            transforms.Resize((self.INPUT_SIZE, self.INPUT_SIZE)),
            transforms.Grayscale(num_output_channels=3),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def _create_model(self):
        """Create MediVisionNet (same architecture as training)."""
        self.model = MediVisionNet(num_classes=2, pretrained=True)
        self.model = self.model.to(self.device)
        self.model.eval()

    def _load_model(self, model_path):
        """Load trained weights into MediVisionNet."""
        self._create_model()
        try:
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            self.model.eval()
            self.model_trained = True
            print("[MediVision AI] Trained weights loaded successfully.")
        except Exception as e:
            print(f"[MediVision AI] Warning: Could not load weights: {e}")
            print("[MediVision AI] Using backbone with untrained classifier.")

    def predict(self, image_path):
        """
        Predict whether a chest X-ray shows pneumonia or is normal.

        Args:
            image_path: Path to the X-ray image file.

        Returns:
            Dictionary with prediction, confidence, and probability details.
        """
        if self.model is None:
            raise RuntimeError("Model is not loaded. Train the model first.")

        # Load and preprocess the image
        image = Image.open(image_path).convert('RGB')
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)

        # Run inference
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1).cpu().numpy()[0]

        # Get prediction
        predicted_class = int(np.argmax(probabilities))
        confidence = float(probabilities[predicted_class]) * 100

        # Prepare detailed results
        result = {
            'prediction': self.CLASS_NAMES[predicted_class],
            'confidence': round(confidence, 2),
            'probabilities': {
                'NORMAL': round(float(probabilities[0]) * 100, 2),
                'PNEUMONIA': round(float(probabilities[1]) * 100, 2)
            },
            'details': self._get_diagnosis_details(predicted_class, confidence)
        }

        return result

    def _get_diagnosis_details(self, predicted_class, confidence):
        """Generate human-readable diagnosis details."""
        if predicted_class == 0:  # NORMAL
            if confidence > 90:
                severity = "High confidence"
                recommendation = "No signs of pneumonia detected. Regular follow-up recommended."
            elif confidence > 70:
                severity = "Moderate confidence"
                recommendation = "Likely normal. Consider clinical correlation if symptoms persist."
            else:
                severity = "Low confidence"
                recommendation = "Inconclusive. Further imaging or clinical evaluation recommended."
        else:  # PNEUMONIA
            if confidence > 90:
                severity = "High confidence"
                recommendation = "Strong indicators of pneumonia detected. Immediate medical attention recommended."
            elif confidence > 70:
                severity = "Moderate confidence"
                recommendation = "Signs consistent with pneumonia. Clinical correlation and possible treatment initiation advised."
            else:
                severity = "Low confidence"
                recommendation = "Possible pneumonia indicators. Additional imaging and clinical evaluation recommended."

        return {
            'severity': severity,
            'recommendation': recommendation,
            'disclaimer': 'This AI prediction is for clinical decision support only. '
                         'Final diagnosis should always be made by a qualified healthcare professional.'
        }
