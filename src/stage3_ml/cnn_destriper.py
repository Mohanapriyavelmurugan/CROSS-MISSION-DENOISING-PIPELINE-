import os
import numpy as np
import torch
import torch.nn as nn
from src.core.cube import HyperCube

class DnCNN(nn.Module):
    """
    DnCNN (Denoising Convolutional Neural Network) Architecture.
    Predicts the residual noise (stripes/artifacts) from the input image.
    Outputs clean image = Input - Residual.
    """
    def __init__(self, depth=17, n_channels=64, image_channels=1):
        super(DnCNN, self).__init__()
        layers = []
        
        # First Layer: Conv + ReLU
        layers.append(nn.Conv2d(in_channels=image_channels, out_channels=n_channels, kernel_size=3, padding=1, bias=True))
        layers.append(nn.ReLU(inplace=True))
        
        # Middle Layers: Conv + BatchNorm + ReLU
        for _ in range(depth - 2):
            layers.append(nn.Conv2d(in_channels=n_channels, out_channels=n_channels, kernel_size=3, padding=1, bias=False))
            layers.append(nn.BatchNorm2d(n_channels))
            layers.append(nn.ReLU(inplace=True))
            
        # Last Layer: Conv
        layers.append(nn.Conv2d(in_channels=n_channels, out_channels=image_channels, kernel_size=3, padding=1, bias=False))
        self.dncnn = nn.Sequential(*layers)
        
    def forward(self, x):
        residual = self.dncnn(x)
        return x - residual  # Subtraction of the predicted stripes
        

def remove_stripes_dncnn(cube: HyperCube, weights_path: str = None) -> HyperCube:
    """
    Stage 3a: CNN Destriper
    Processes the hyperspectral cube band by band as 2D spatial images
    using the PyTorch DnCNN.
    """
    print(f"[Stage 3a] Executing CNN Destriper (DnCNN) on {cube.sensor} data...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"           Using hardware: {device}")
    
    # Initialize Architecture
    model = DnCNN(depth=17, n_channels=64).to(device)
    
    # Load weights if available, otherwise notify about dry-run
    if weights_path and os.path.exists(weights_path):
        model.load_state_dict(torch.load(weights_path, map_location=device))
        print("           Loaded pre-trained DnCNN weights!")
    else:
        print("           [Warning] No pre-trained weights found. Running dry-run forward pass to avoid corrupting data.")
        
    model.eval()
    
    data = np.copy(cube.data)
    lines, samples, bands = data.shape
    
    # Process band by band natively as 2D images
    with torch.no_grad():
        for b in range(bands):
            band_image = data[:, :, b]
            
            # Fix normalizaton warning for edge bands that are completely NaN
            if np.all(np.isnan(band_image)):
                continue
                
            # Normalize image to 0-1 range for the CNN
            b_min, b_max = np.nanmin(band_image), np.nanmax(band_image)
            if b_max > b_min:
                norm_img = (band_image - b_min) / (b_max - b_min)
            else:
                norm_img = band_image
                
            # Convert to PyTorch Tensor: shape [Batch=1, Channels=1, Height, Width]
            tensor_img = torch.tensor(norm_img, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(device)
            
            # Predict residual and remove stripes
            clean_tensor = model(tensor_img)
            
            # Convert back to NumPy and denormalize
            clean_norm_img = clean_tensor.squeeze().cpu().numpy()
            
            # If we don't have weights, we don't overwrite the original data because random weights will output static.
            if weights_path and os.path.exists(weights_path):
                clean_img = clean_norm_img * (b_max - b_min) + b_min
                data[:, :, b] = clean_img
                
    if weights_path and os.path.exists(weights_path):
        cube.data = data
        cube.metadata['stage3a_destriped'] = True
    else:
        print("           Dry-run complete. CNN spatial band extraction and forward pass validated.")
        
    return cube
