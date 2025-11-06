import torch
import torch.nn as nn
from torchvision import transforms
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import os
from pathlib import Path

class EfficientNetCBAMGradCAM:
    def __init__(self, model, target_layer_name="cbam"):
        """
        Grad-CAM for EfficientNet + CBAM model
        
        Args:
            model: Your trained EfficientNet_CBAM model
            target_layer_name: Layer to visualize ("cbam" or "efficientnet_features")
        """
        self.model = model
        self.model.eval()
        self.target_layer_name = target_layer_name
        
        # Store gradients and activations
        self.gradients = None
        self.activations = None
        
        # Register hooks
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward and backward hooks based on target layer"""
        
        def forward_hook(module, input, output):
            self.activations = output
            # print(f"Forward hook - Activations shape: {output.shape}")
            
        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0]
            # print(f"Backward hook - Gradients shape: {grad_output[0].shape}")
        
        # Register hooks based on target layer
        if self.target_layer_name == "cbam":
            # Hook into the CBAM layer
            target_layer = self.model.cbam
            target_layer.register_forward_hook(forward_hook)
            target_layer.register_backward_hook(backward_hook)
            print("✅ Registered hooks for CBAM layer")
            
        elif self.target_layer_name == "efficientnet_features":
            # Hook into the last layer of EfficientNet features
            if hasattr(self.model.efficientnet, 'features'):
                target_layer = self.model.efficientnet.features[-1]
                target_layer.register_forward_hook(forward_hook)
                target_layer.register_backward_hook(backward_hook)
                print("✅ Registered hooks for EfficientNet features layer")
            else:
                raise ValueError("EfficientNet features not found in model structure")
        else:
            raise ValueError("target_layer_name must be 'cbam' or 'efficientnet_features'")
    
    def generate_cam(self, input_tensor, target_class=None, device="cuda"):
        """
        Generate Grad-CAM heatmap
        
        Args:
            input_tensor: Preprocessed input image tensor
            target_class: Target class index (if None, uses predicted class)
            device: Device to run computation on
            
        Returns:
            cam: Grad-CAM heatmap
            predicted_class: Predicted class index
            confidence: Prediction confidence
        """
        self.model.to(device)
        input_tensor = input_tensor.to(device)
        
        # Forward pass
        output = self.model(input_tensor)
        probabilities = torch.softmax(output, dim=1)
        confidence, predicted_class = torch.max(probabilities, 1)
        
        if target_class is None:
            target_class = predicted_class.item()
        
        # Zero gradients
        self.model.zero_grad()
        
        # Backward pass for target class
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot)
        
        # Check if gradients and activations are captured
        if self.gradients is None or self.activations is None:
            raise RuntimeError("Gradients or activations not captured. Check hook registration.")
        
        # Move to CPU for numpy operations
        gradients = self.gradients.detach().cpu().numpy()[0]
        activations = self.activations.detach().cpu().numpy()[0]
        
        # Global average pooling of gradients
        weights = np.mean(gradients, axis=(1, 2))
        
        # Weighted combination of activation maps
        cam = np.zeros(activations.shape[1:], dtype=np.float32)
        for i, w in enumerate(weights):
            cam += w * activations[i]
        
        # Apply ReLU and normalize
        cam = np.maximum(cam, 0)
        cam = cv2.resize(cam, input_tensor.shape[2:][::-1])  # Resize to input size
        
        # Normalize
        if np.max(cam) > 0:
            cam = cam - np.min(cam)
            cam = cam / np.max(cam)
        else:
            cam = np.zeros_like(cam)
        
        return cam, predicted_class.item(), confidence.item()

def apply_colormap_on_image(original_image, cam, alpha=0.5, colormap=cv2.COLORMAP_JET):
    """
    Apply heatmap colormap to original image
    
    Args:
        original_image: PIL Image
        cam: Grad-CAM heatmap
        alpha: Transparency of heatmap
        colormap: OpenCV colormap
    
    Returns:
        superimposed_img: PIL Image with heatmap
    """
    # Convert PIL image to numpy
    original_image = original_image.convert('RGB')
    img_array = np.array(original_image)
    
    # Resize CAM to match original image size
    cam_resized = cv2.resize(cam, (img_array.shape[1], img_array.shape[0]))
    
    # Convert CAM to heatmap
    heatmap = cv2.applyColorMap(np.uint8(255 * cam_resized), colormap)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    
    # Blend images
    superimposed_img = heatmap * alpha + img_array * (1 - alpha)
    superimposed_img = np.clip(superimposed_img, 0, 255).astype(np.uint8)
    
    return Image.fromarray(superimposed_img)

def create_gradcam_visualization(model, image_path, class_names, output_dir="gradcam_results", 
                               target_class=None, device="cuda", layer_name="cbam"):
    """
    Complete Grad-CAM visualization pipeline
    
    Args:
        model: Trained EfficientNet_CBAM model
        image_path: Path to input image
        class_names: List of class names
        output_dir: Directory to save results
        target_class: Specific class to visualize (None for predicted class)
        device: Computation device
        layer_name: Layer to visualize ("cbam" or "efficientnet_features")
    
    Returns:
        result_dict: Dictionary containing visualization results
    """
    
    # Create output directory
    Path(output_dir).mkdir(exist_ok=True)
    
    # Initialize Grad-CAM
    gradcam = EfficientNetCBAMGradCAM(model, target_layer_name=layer_name)
    
    # Load and preprocess image
    original_image = Image.open(image_path).convert('RGB')
    
    # Preprocessing (same as training)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    input_tensor = transform(original_image).unsqueeze(0)
    
    # Generate CAM
    cam, predicted_class, confidence = gradcam.generate_cam(
        input_tensor, target_class=target_class, device=device
    )
    
    # Create visualizations
    heatmap_image = apply_colormap_on_image(original_image, cam, alpha=0.5)
    
    # Save results
    image_name = Path(image_path).stem
    output_path = os.path.join(output_dir, f"{image_name}_gradcam_{layer_name}.png")
    heatmap_image.save(output_path)
    
    # Create comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Original image
    axes[0].imshow(original_image)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Heatmap
    axes[1].imshow(cam, cmap='jet')
    axes[1].set_title('Grad-CAM Heatmap')
    axes[1].axis('off')
    
    # Overlay
    axes[2].imshow(heatmap_image)
    axes[2].set_title(f'Overlay\nPredicted: {class_names[predicted_class]}\nConfidence: {confidence:.2f}')
    axes[2].axis('off')
    
    plt.tight_layout()
    comparison_path = os.path.join(output_dir, f"{image_name}_comparison_{layer_name}.png")
    plt.savefig(comparison_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    # Return results
    result_dict = {
        'original_image': original_image,
        'heatmap': cam,
        'overlay_image': heatmap_image,
        'predicted_class': predicted_class,
        'predicted_class_name': class_names[predicted_class],
        'confidence': confidence,
        'output_path': output_path,
        'comparison_path': comparison_path,
        'layer_used': layer_name
    }
    
    return result_dict

def batch_gradcam_analysis(model, image_dir, class_names, output_dir="gradcam_batch_results", 
                          device="cuda", max_images=10):
    """
    Run Grad-CAM on multiple images
    
    Args:
        model: Trained model
        image_dir: Directory containing images
        class_names: List of class names
        output_dir: Output directory
        device: Computation device
        max_images: Maximum number of images to process
    
    Returns:
        results: List of result dictionaries
    """
    image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
    image_paths = []
    
    for ext in image_extensions:
        image_paths.extend(Path(image_dir).glob(f"*{ext}"))
        image_paths.extend(Path(image_dir).glob(f"*{ext.upper()}"))
    
    image_paths = image_paths[:max_images]
    results = []
    
    print(f"🔍 Running Grad-CAM on {len(image_paths)} images...")
    
    for i, image_path in enumerate(image_paths):
        try:
            print(f"Processing {i+1}/{len(image_paths)}: {image_path.name}")
            
            # Try CBAM layer first
            result_cbam = create_gradcam_visualization(
                model, str(image_path), class_names, 
                output_dir=os.path.join(output_dir, "cbam"),
                device=device, layer_name="cbam"
            )
            
            # Try EfficientNet features layer
            result_features = create_gradcam_visualization(
                model, str(image_path), class_names,
                output_dir=os.path.join(output_dir, "efficientnet_features"),
                device=device, layer_name="efficientnet_features"
            )
            
            results.append({
                'image_path': str(image_path),
                'cbam_results': result_cbam,
                'features_results': result_features
            })
            
        except Exception as e:
            print(f"❌ Error processing {image_path.name}: {str(e)}")
            continue
    
    print(f"✅ Completed Grad-CAM analysis on {len(results)} images")
    return results

def create_gradcam_report(results, output_dir="gradcam_batch_results"):
    """
    Create a comprehensive Grad-CAM report
    
    Args:
        results: List of results from batch_gradcam_analysis
        output_dir: Output directory for report
    """
    report_lines = []
    report_lines.append("Grad-CAM Analysis Report")
    report_lines.append("=" * 50)
    report_lines.append(f"Total images analyzed: {len(results)}")
    report_lines.append("")
    
    for i, result in enumerate(results):
        report_lines.append(f"Image {i+1}: {Path(result['image_path']).name}")
        report_lines.append(f"  Predicted class: {result['cbam_results']['predicted_class_name']}")
        report_lines.append(f"  Confidence: {result['cbam_results']['confidence']:.3f}")
        report_lines.append(f"  CBAM layer output: {result['cbam_results']['output_path']}")
        report_lines.append(f"  Features layer output: {result['features_results']['output_path']}")
        report_lines.append("")
    
    report_text = "\n".join(report_lines)
    
    # Save report
    report_path = os.path.join(output_dir, "gradcam_report.txt")
    with open(report_path, 'w') as f:
        f.write(report_text)
    
    print(f"📊 Grad-CAM report saved to: {report_path}")
    return report_path

# Example usage function
def demonstrate_gradcam(model, class_names, device="cuda"):
    """
    Demonstrate Grad-CAM on a sample image (if available)
    """
    sample_images = [
        "test_image.jpg",
        "sample.jpg",
        "example.jpg"
    ]
    
    for sample_image in sample_images:
        if os.path.exists(sample_image):
            print(f"🎯 Demonstrating Grad-CAM on {sample_image}")
            
            try:
                result = create_gradcam_visualization(
                    model, sample_image, class_names, 
                    output_dir="gradcam_demo",
                    device=device,
                    layer_name="cbam"
                )
                
                print(f"✅ Prediction: {result['predicted_class_name']} (Confidence: {result['confidence']:.3f})")
                print(f"✅ Visualization saved to: {result['output_path']}")
                print(f"✅ Comparison saved to: {result['comparison_path']}")
                
                return result
                
            except Exception as e:
                print(f"❌ Error in demonstration: {str(e)}")
                continue
    
    return None