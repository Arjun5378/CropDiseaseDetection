import sys
import os
sys.path.append(r'c:\Crop_disease')

import random
import torch
from torchvision import transforms, datasets
from torch.utils.data import DataLoader, Subset

from efficientnet_cbam_model import EfficientNet_CBAM, Trainer, TrainingConfig

# Configuration for smoke run
SMALL_PER_CLASS = 2  # number images per class to use
BATCH_SIZE = 8
NUM_WORKERS = 0

# Paths
PV_DIR = os.path.join(os.path.dirname(__file__), 'PlantVillage')

# Collect class folders
class_names = [d for d in sorted(os.listdir(PV_DIR)) if os.path.isdir(os.path.join(PV_DIR, d))]
print('Classes:', len(class_names))

# Build dataset using ImageFolder
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

dataset = datasets.ImageFolder(PV_DIR, transform=transform)
print('Total images in PlantVillage (ImageFolder):', len(dataset))

# Build a small subset picking up to SMALL_PER_CLASS images per class
indices_per_class = {i: [] for i in range(len(class_names))}
for idx, (path, label) in enumerate(dataset.samples):
    if len(indices_per_class[label]) < SMALL_PER_CLASS:
        indices_per_class[label].append(idx)

selected_indices = []
for label, inds in indices_per_class.items():
    if len(inds) == 0:
        print(f"Warning: no images found for class {label}")
    selected_indices.extend(inds)

if not selected_indices:
    raise RuntimeError('No images found to run smoke test')

random.shuffle(selected_indices)

# Split small subset into train/val 80/20
split = int(0.8 * len(selected_indices))
train_idx = selected_indices[:split] or selected_indices[:1]
val_idx = selected_indices[split:] or selected_indices[1:2]

train_subset = Subset(dataset, train_idx)
val_subset = Subset(dataset, val_idx)

train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

# Build model and trainer
device = torch.device('cpu')
model = EfficientNet_CBAM(num_classes=len(class_names))

config = TrainingConfig()
config.epochs = 1
config.batch_size = BATCH_SIZE
config.checkpoint_dir = 'checkpoints'
config.results_dir = 'results'

trainer = Trainer(model=model, config=config, device=device, class_names=class_names)

# Run training (one epoch)
try:
    trainer.train(train_loader, val_loader, resume_checkpoint=None)
    print('Smoke training run completed')
except Exception as e:
    print('Smoke training run failed with exception:')
    import traceback
    traceback.print_exc()
    raise
