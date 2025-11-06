import sys
import os
sys.path.append(r'c:\Crop_disease')

from efficientnet_cbam_model import EfficientNet_CBAM
from plant_disease_validator import SimplePlantValidator
import torch

# Collect class names from PlantVillage directory (folders only)
pv_dir = os.path.join(os.path.dirname(__file__), 'PlantVillage')
class_names = [d for d in sorted(os.listdir(pv_dir)) if os.path.isdir(os.path.join(pv_dir, d))]
print('Classes found:', len(class_names))

# Build model
model = EfficientNet_CBAM(num_classes=len(class_names))

# Find a weights file
candidates = [
    os.path.join(os.path.dirname(__file__), 'best_efficientnet_cbam_model.pth'),
    os.path.join(os.path.dirname(__file__), 'efficientnet_cbam_model.pth'),
    os.path.join(os.path.dirname(__file__), 'checkpoints', 'best_checkpoint.pth')
]
weights_path = None
for c in candidates:
    if os.path.exists(c):
        weights_path = c
        break

print('Using weights:', weights_path)

if weights_path is not None:
    sd = torch.load(weights_path, map_location='cpu')
    # If sd is a checkpoint with model_state_dict
    if isinstance(sd, dict) and 'model_state_dict' in sd:
        model.load_state_dict(sd['model_state_dict'])
    else:
        try:
            model.load_state_dict(sd)
        except Exception as e:
            print('Failed to load state_dict directly:', e)
            # Attempt to extract nested dict keys
            if isinstance(sd, dict) and 'state_dict' in sd:
                try:
                    model.load_state_dict(sd['state_dict'])
                except Exception as e2:
                    print('Also failed with sd["state_dict"]:', e2)

# Put model in eval mode
model.eval()

# Instantiate validator
validator = SimplePlantValidator(model=model, class_names=class_names)

# Image path provided by user
img_path = r"C:\Users\ASUS\Downloads\pepper bell bacterial spot.jpeg"
print('Image exists:', os.path.exists(img_path))

result = validator.validate_image(img_path)
print('\nResult dict:')
print(result)
