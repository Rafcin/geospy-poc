import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel
from PIL import Image
import numpy as np
from typing import List, Union
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DINOv2FeatureExtractor:
    def __init__(self, model_name: str = "facebook/dinov2-base", device: str = None):
        """
        Initialize DINOv2 feature extractor.
        
        Args:
            model_name: Hugging Face model name
            device: Device to use ('cuda' or 'cpu'). Auto-detects if None.
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_name = model_name
        
        logger.info(f"Loading DINOv2 model: {model_name} on {self.device}")
        
        # Load processor and model
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)
        self.model.eval()
        
        # Feature dimension (768 for base, 1024 for large)
        self.feature_dim = self.model.config.hidden_size
        
        logger.info(f"Model loaded. Feature dimension: {self.feature_dim}")
    
    def preprocess_image(self, image: Union[Image.Image, str]) -> torch.Tensor:
        """
        Preprocess image for DINOv2.
        
        Args:
            image: PIL Image or path to image
            
        Returns:
            Preprocessed image tensor
        """
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')
        elif not isinstance(image, Image.Image):
            raise ValueError("Image must be PIL Image or path string")
        
        # Process image using the official processor
        inputs = self.processor(images=image, return_tensors="pt")
        return inputs['pixel_values'].to(self.device)
    
    def extract_features(self, image: Union[Image.Image, str], aggregation: str = 'gem') -> np.ndarray:
        """
        Extract features from image using DINOv2.
        
        Args:
            image: PIL Image or path to image
            aggregation: Feature aggregation method ('gem', 'mean', 'cls')
            
        Returns:
            Feature vector as numpy array
        """
        with torch.no_grad():
            # Preprocess image
            pixel_values = self.preprocess_image(image)
            
            # Extract features
            outputs = self.model(pixel_values)
            
            if aggregation == 'cls':
                # Use CLS token
                features = outputs.last_hidden_state[:, 0, :]  # [1, feature_dim]
            elif aggregation == 'mean':
                # Average pool all patch tokens (excluding CLS)
                features = outputs.last_hidden_state[:, 1:, :].mean(dim=1)  # [1, feature_dim]
            elif aggregation == 'gem':
                # Generalized Mean Pooling (GeM) - proven effective for VPR
                patch_features = outputs.last_hidden_state[:, 1:, :]  # [1, num_patches, feature_dim]
                features = self.gem_pooling(patch_features, p=3.0)
            else:
                raise ValueError(f"Unknown aggregation method: {aggregation}")
            
            # L2 normalize features
            features = F.normalize(features, p=2, dim=1)
            
            return features.cpu().numpy().squeeze()  # [feature_dim]
    
    def gem_pooling(self, x: torch.Tensor, p: float = 3.0, eps: float = 1e-6) -> torch.Tensor:
        """
        Generalized Mean Pooling.
        
        Args:
            x: Input tensor [batch_size, num_patches, feature_dim]
            p: Power parameter for GeM
            eps: Small epsilon to avoid numerical issues
            
        Returns:
            Pooled features [batch_size, feature_dim]
        """
        # Clamp to avoid numerical issues with small values
        x = torch.clamp(x, min=eps)
        # Compute GeM
        return torch.pow(torch.pow(x, p).mean(dim=1), 1.0 / p)
    
    def extract_batch_features(self, images: List[Union[Image.Image, str]], 
                             aggregation: str = 'gem', batch_size: int = 8) -> np.ndarray:
        """
        Extract features from a batch of images.
        
        Args:
            images: List of PIL Images or paths
            aggregation: Feature aggregation method
            batch_size: Batch size for processing
            
        Returns:
            Features array [num_images, feature_dim]
        """
        all_features = []
        
        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            batch_features = []
            
            for image in batch:
                features = self.extract_features(image, aggregation)
                batch_features.append(features)
            
            all_features.extend(batch_features)
            
            if (i // batch_size + 1) % 10 == 0:
                logger.info(f"Processed {i + len(batch)}/{len(images)} images")
        
        return np.array(all_features)