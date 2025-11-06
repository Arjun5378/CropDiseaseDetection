import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms, datasets, models
from torch.utils.data import DataLoader
from nirmal_optimizer import NirmalOptimizerV2 as NirmalOptimizer
from PIL import Image
from plant_disease_validator import SimplePlantValidator
import time
from datetime import datetime
import logging
from pathlib import Path
import numpy as np
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm

# Additional imports for evaluation metrics
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, precision_recall_fscore_support
import pandas as pd

# Configuration
class TrainingConfig:
    def __init__(self):
        self.train_dir = "train_data"
        self.test_dir = "test_data"
        self.batch_size = 32
        self.epochs = 50
        self.learning_rate = 0.001
        self.patience = 7
        self.checkpoint_dir = "checkpoints"
        self.log_dir = "logs"
        self.model_save_path = "efficientnet_cbam_model.pth"
        self.best_model_save_path = "best_efficientnet_cbam_model.pth"
        self.results_dir = "results"

# CBAM and EfficientNet classes remain the same
class CBAMBlock(nn.Module):
    def __init__(self, channels, reduction=16, kernel_size=7):
        super(CBAMBlock, self).__init__()
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
            nn.Sigmoid()
        )
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        avg_pool = nn.AdaptiveAvgPool2d(1)(x)
        channel_attention = self.channel_attention(avg_pool)
        x_channel = x * channel_attention
        
        avg_pool_spatial = torch.mean(x_channel, dim=1, keepdim=True)
        max_pool_spatial, _ = torch.max(x_channel, dim=1, keepdim=True)
        spatial_input = torch.cat([avg_pool_spatial, max_pool_spatial], dim=1)
        spatial_attention = self.spatial_attention(spatial_input)
        x_spatial = x_channel * spatial_attention
        
        return x_spatial

class EfficientNet_CBAM(nn.Module):
    def __init__(self, num_classes, model_name='efficientnet_b0'):
        super(EfficientNet_CBAM, self).__init__()
        self.num_classes = num_classes
        
        if model_name == 'efficientnet_b0':
            self.efficientnet = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
            feature_channels = 1280
        elif model_name == 'efficientnet_b1':
            self.efficientnet = models.efficientnet_b1(weights=models.EfficientNet_B1_Weights.DEFAULT)
            feature_channels = 1280
        else:
            raise ValueError(f"Unsupported EfficientNet model: {model_name}")
        
        for param in self.efficientnet.parameters():
            param.requires_grad = False
        
        self.cbam = CBAMBlock(channels=feature_channels)
        
        in_features = self.efficientnet.classifier[1].in_features
        self.efficientnet.classifier = nn.Sequential(
            nn.Dropout(p=0.3, inplace=True),
            nn.Linear(in_features, num_classes)
        )
        
        if hasattr(self.efficientnet, 'features'):
            for param in self.efficientnet.features[5:].parameters():
                param.requires_grad = True
        
        for param in self.efficientnet.classifier.parameters():
            param.requires_grad = True

    def forward(self, x):
        if hasattr(self.efficientnet, 'features'):
            x = self.efficientnet.features(x)
        else:
            x = self.efficientnet.conv_stem(x)
            x = self.efficientnet.bn_stem(x)
            x = self.efficientnet.act1(x)
            for block in self.efficientnet.blocks:
                x = block(x)
        
        x = self.cbam(x)
        x = self.efficientnet.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.efficientnet.classifier(x)
        
        return x

# Fixed Trainer with training curves
class Trainer:
    def __init__(self, model: nn.Module, config: TrainingConfig, device: torch.device, class_names: List[str]):
        self.model = model
        self.config = config
        self.device = device
        self.class_names = class_names
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = NirmalOptimizer(model.parameters(), lr=config.learning_rate)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=3, factor=0.5, verbose=True
        )
        
        # Training state - EXTENDED for curves
        self.current_epoch = 0
        self.best_accuracy = 0.0
        self.train_losses: List[float] = []
        self.val_losses: List[float] = []  # NEW: Store validation losses
        self.train_accuracies: List[float] = []  # NEW: Store training accuracies
        self.val_accuracies: List[float] = []
        self.learning_rates: List[float] = []  # NEW: Store learning rates
        
        # Setup logging and directories
        self._setup_directories()
        self._setup_logging()
    
    def _setup_directories(self):
        """Create necessary directories for checkpoints and logs"""
        Path(self.config.checkpoint_dir).mkdir(exist_ok=True)
        Path(self.config.log_dir).mkdir(exist_ok=True)
        Path(self.config.results_dir).mkdir(exist_ok=True)
    
    def _setup_logging(self):
        """Setup logging configuration"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(f"{self.config.log_dir}/training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
                logging.StreamHandler()
            ]
        )
        self.logger = logging.getLogger(__name__)
    
    def save_checkpoint(self, epoch: int, is_best: bool = False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_accuracy': self.best_accuracy,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,  # NEW
            'train_accuracies': self.train_accuracies,  # NEW
            'val_accuracies': self.val_accuracies,
            'learning_rates': self.learning_rates  # NEW
        }
        
        torch.save(checkpoint, f"{self.config.checkpoint_dir}/checkpoint_epoch_{epoch}.pth")
        
        if is_best:
            torch.save(self.model.state_dict(), self.config.best_model_save_path)
            torch.save(checkpoint, f"{self.config.checkpoint_dir}/best_checkpoint.pth")
    
    def load_checkpoint(self, checkpoint_path: str) -> int:
        """Load model checkpoint"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.best_accuracy = checkpoint['best_accuracy']
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint.get('val_losses', [])  # NEW
        self.train_accuracies = checkpoint.get('train_accuracies', [])  # NEW
        self.val_accuracies = checkpoint['val_accuracies']
        self.learning_rates = checkpoint.get('learning_rates', [])  # NEW
        return checkpoint['epoch']
    
    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """Train for one epoch with progress bar - MODIFIED to return accuracy"""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        num_batches = len(train_loader)
        
        pbar = tqdm(train_loader, desc=f'Epoch {self.current_epoch+1}/{self.config.epochs} [Train]')
        
        for batch_idx, (images, labels) in enumerate(pbar, 1):
            images, labels = images.to(self.device), labels.to(self.device)
            
            self.optimizer.zero_grad()
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            
            running_loss += loss.item()
            
            # Calculate training accuracy
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            current_lr = self.optimizer.param_groups[0]['lr']
            avg_loss_so_far = running_loss / batch_idx
            current_accuracy = 100.0 * correct / total
            
            pbar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Avg Loss': f'{avg_loss_so_far:.4f}',
                'Acc': f'{current_accuracy:.2f}%',
                'LR': f'{current_lr:.6f}'
            })
        
        epoch_loss = running_loss / num_batches
        epoch_accuracy = 100.0 * correct / total
        return epoch_loss, epoch_accuracy
    
    def validate(self, val_loader: DataLoader) -> Tuple[float, float]:
        """Validate model performance with progress bar"""
        self.model.eval()
        correct = 0
        total = 0
        val_loss = 0.0
        
        pbar = tqdm(val_loader, desc=f'Epoch {self.current_epoch+1}/{self.config.epochs} [Val]')
        
        with torch.no_grad():
            for images, labels in pbar:
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                loss = self.criterion(outputs, labels)
                val_loss += loss.item()
                
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
                
                current_accuracy = 100.0 * correct / total
                pbar.set_postfix({
                    'Accuracy': f'{current_accuracy:.2f}%',
                    'Loss': f'{loss.item():.4f}'
                })
        
        accuracy = 100.0 * correct / total
        avg_loss = val_loss / len(val_loader)
        return accuracy, avg_loss

    def plot_training_curves(self, save_path: str = None):
        """Plot training and validation curves (Accuracy and Loss)"""
        epochs_range = range(1, len(self.train_losses) + 1)
        
        # Create subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Plot 1: Accuracy vs Epochs
        ax1.plot(epochs_range, self.train_accuracies, 'b-', label='Training Accuracy', linewidth=2)
        ax1.plot(epochs_range, self.val_accuracies, 'r-', label='Validation Accuracy', linewidth=2)
        ax1.set_title('Model Accuracy vs Epochs', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Epochs', fontsize=12)
        ax1.set_ylabel('Accuracy (%)', fontsize=12)
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_ylim([0, 100])
        
        # Mark the best validation accuracy
        best_epoch = np.argmax(self.val_accuracies) + 1
        best_acc = max(self.val_accuracies)
        ax1.axvline(x=best_epoch, color='red', linestyle='--', alpha=0.7)
        ax1.text(best_epoch, best_acc, f'Best: {best_acc:.2f}%', 
                fontsize=10, ha='center', va='bottom', color='red')
        
        # Plot 2: Loss vs Epochs
        ax2.plot(epochs_range, self.train_losses, 'b-', label='Training Loss', linewidth=2)
        ax2.plot(epochs_range, self.val_losses, 'r-', label='Validation Loss', linewidth=2)
        ax2.set_title('Model Loss vs Epochs', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Epochs', fontsize=12)
        ax2.set_ylabel('Loss', fontsize=12)
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # Mark the minimum validation loss
        best_loss_epoch = np.argmin(self.val_losses) + 1
        best_loss = min(self.val_losses)
        ax2.axvline(x=best_loss_epoch, color='red', linestyle='--', alpha=0.7)
        ax2.text(best_loss_epoch, best_loss, f'Min: {best_loss:.4f}', 
                fontsize=10, ha='center', va='bottom', color='red')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Training curves saved to: {save_path}")
        
        plt.show()
        
        return fig

    def plot_learning_rate_schedule(self, save_path: str = None):
        """Plot learning rate schedule over epochs"""
        if not self.learning_rates:
            self.logger.warning("No learning rate data available")
            return None
            
        epochs_range = range(1, len(self.learning_rates) + 1)
        
        plt.figure(figsize=(10, 5))
        plt.plot(epochs_range, self.learning_rates, 'g-', linewidth=2, marker='o', markersize=4)
        plt.title('Learning Rate Schedule vs Epochs', fontsize=14, fontweight='bold')
        plt.xlabel('Epochs', fontsize=12)
        plt.ylabel('Learning Rate', fontsize=12)
        plt.yscale('log')  # Use log scale for better visualization
        plt.grid(True, alpha=0.3)
        
        # Mark significant LR drops
        lr_changes = []
        for i in range(1, len(self.learning_rates)):
            if self.learning_rates[i] != self.learning_rates[i-1]:
                lr_changes.append(i+1)
        
        for change_epoch in lr_changes:
            plt.axvline(x=change_epoch, color='red', linestyle='--', alpha=0.7)
            plt.text(change_epoch, self.learning_rates[change_epoch-1], 
                    f'LR Drop\n{self.learning_rates[change_epoch-1]:.2e}', 
                    fontsize=8, ha='center', va='bottom', color='red')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Learning rate schedule saved to: {save_path}")
        
        plt.show()
        
        return plt.gcf()

    def generate_comprehensive_report(self, test_loader: DataLoader):
        """Generate comprehensive training report with all visualizations"""
        print("\n📊 GENERATING COMPREHENSIVE TRAINING REPORT")
        
        # 1. Plot training curves
        curves_path = f"{self.config.results_dir}/training_curves.png"
        self.plot_training_curves(curves_path)
        
        # 2. Plot learning rate schedule
        lr_path = f"{self.config.results_dir}/learning_rate_schedule.png"
        self.plot_learning_rate_schedule(lr_path)
        
        # 3. Generate confusion matrix
        cm_path = f"{self.config.results_dir}/confusion_matrix.png"
        cm, predictions, targets = self.generate_confusion_matrix(test_loader, cm_path)
        
        # 4. Generate classification report
        report_path = f"{self.config.results_dir}/classification_report.png"
        self.generate_classification_report(predictions, targets, report_path)
        
        # 5. Generate performance table
        performance_path = f"{self.config.results_dir}/performance_table.png"
        self.generate_performance_table(predictions, targets, performance_path)
        
        # 6. Create summary statistics
        self._create_training_summary()
        
        print("✅ Comprehensive report generated successfully!")
        return {
            'curves_path': curves_path,
            'lr_path': lr_path,
            'cm_path': cm_path,
            'report_path': report_path,
            'performance_path': performance_path
        }

    def _create_training_summary(self):
        """Create training summary statistics"""
        # Guard: ensure we have recorded metrics
        if not self.train_accuracies or not self.val_accuracies:
            self.logger.warning("Insufficient training history to create summary")
            return None

        # Convert numpy types to native Python types for JSON serialization
        summary = {
            'final_train_accuracy': float(self.train_accuracies[-1]),
            'final_val_accuracy': float(self.val_accuracies[-1]),
            'best_val_accuracy': float(max(self.val_accuracies)),
            'best_epoch': int(np.argmax(self.val_accuracies) + 1),
            'final_train_loss': float(self.train_losses[-1]) if self.train_losses else None,
            'final_val_loss': float(self.val_losses[-1]) if self.val_losses else None,
            'min_val_loss': float(min(self.val_losses)) if self.val_losses else None,
            'min_loss_epoch': int(np.argmin(self.val_losses) + 1) if self.val_losses else None,
            'total_epochs_trained': int(len(self.train_losses))
        }

        # Save summary to JSON
        try:
            summary_path = f"{self.config.results_dir}/training_summary.json"
            with open(summary_path, 'w', encoding='utf-8') as f:
                json.dump(summary, f, indent=4)
            self.logger.info(f"Training summary saved to: {summary_path}")
        except Exception as e:
            self.logger.warning(f"Failed to save training summary: {e}")

        # Print summary
        print("\n" + "="*60)
        print("📈 TRAINING SUMMARY")
        print("="*60)
        if summary['best_val_accuracy'] is not None:
            print(f"🏆 Best Validation Accuracy: {summary['best_val_accuracy']:.2f}% (Epoch {summary['best_epoch']})")
        if summary['min_val_loss'] is not None:
            print(f"📉 Minimum Validation Loss: {summary['min_val_loss']:.4f} (Epoch {summary['min_loss_epoch']})")
        if summary['final_train_accuracy'] is not None:
            print(f"🔚 Final Training Accuracy: {summary['final_train_accuracy']:.2f}%")
        if summary['final_val_accuracy'] is not None:
            print(f"🔚 Final Validation Accuracy: {summary['final_val_accuracy']:.2f}%")
        print(f"📊 Total Epochs Trained: {summary['total_epochs_trained']}")
        print("="*60)

        return summary

    # Keep the existing methods (generate_confusion_matrix, generate_classification_report, etc.)
    def generate_confusion_matrix(self, data_loader: DataLoader, save_path: str = None):
        """Generate and save confusion matrix"""
        self.model.eval()
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for images, labels in tqdm(data_loader, desc="Generating Confusion Matrix"):
                images, labels = images.to(self.device), labels.to(self.device)
                outputs = self.model(images)
                _, predicted = torch.max(outputs, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_targets.extend(labels.cpu().numpy())
        
        # Generate confusion matrix
        cm = confusion_matrix(all_targets, all_predictions)
        
        # Create beautiful confusion matrix plot
        plt.figure(figsize=(12, 10))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=self.class_names, 
                    yticklabels=self.class_names,
                    cbar_kws={'label': 'Number of Images'})
        
        plt.title('Confusion Matrix - Plant Disease Classification\n(EfficientNet + CBAM)', fontsize=16, fontweight='bold', pad=20)
        plt.xlabel('Predicted Labels', fontsize=12, fontweight='bold')
        plt.ylabel('True Labels', fontsize=12, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        # Adjust layout to prevent label cutoff
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Confusion matrix saved to: {save_path}")
        
        plt.show()
        return cm, all_predictions, all_targets

    def generate_classification_report(self, predictions: List, targets: List, save_path: str = None):
        """Generate detailed classification report with FIXED table indexing"""
        # Generate comprehensive classification report
        report = classification_report(targets, predictions, 
                                     target_names=self.class_names, 
                                     output_dict=True)
        
        # Convert to DataFrame for better visualization
        report_df = pd.DataFrame(report).transpose()
        
        # Create a styled table for better visualization
        fig, ax = plt.subplots(figsize=(14, 8))
        ax.axis('off')
        ax.set_title('Classification Report - Plant Disease Classification\n(EfficientNet + CBAM)', 
                    fontsize=16, fontweight='bold', pad=20)
        
        # Create table with proper indexing
        table = ax.table(cellText=report_df.round(4).values,
                        rowLabels=report_df.index,
                        colLabels=report_df.columns,
                        cellLoc='center',
                        loc='center',
                        bbox=[0, 0, 1, 1])
        
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.8)
        
        # Style the table with safe indexing
        num_rows = len(report_df)
        num_cols = len(report_df.columns)
        
        for i in range(num_rows + 1):  # +1 for header row
            for j in range(num_cols + 1):  # +1 for index column
                # Only style if cell exists
                if (i, j) in table._cells:
                    if i == 0 or j == 0:  # Header row and index column
                        table._cells[(i, j)].set_facecolor('#4B0082')
                        table._cells[(i, j)].set_text_props(color='white', weight='bold')
                    else:
                        # For data cells, get the actual value
                        value = report_df.iloc[i-1, j-1]
                        # Color code based on performance (only for numeric columns)
                        if j >= 1 and j <= 3:  # precision, recall, f1-score columns
                            try:
                                value_float = float(value)
                                if value_float >= 0.9:
                                    table._cells[(i, j)].set_facecolor('#90EE90')  # Light green
                                elif value_float >= 0.8:
                                    table._cells[(i, j)].set_facecolor('#FFB6C1')  # Light pink
                                elif value_float >= 0.7:
                                    table._cells[(i, j)].set_facecolor('#FFD700')  # Gold
                                else:
                                    table._cells[(i, j)].set_facecolor('#FFA07A')  # Light salmon
                            except (ValueError, TypeError):
                                pass
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Classification report saved to: {save_path}")
        
        plt.show()
        
        # Also save as CSV for detailed analysis
        if save_path:
            csv_path = save_path.replace('.png', '.csv').replace('.jpg', '.csv')
            report_df.to_csv(csv_path)
            self.logger.info(f"Detailed metrics saved to: {csv_path}")
        
        return report_df

    def generate_performance_table(self, predictions: List, targets: List, save_path: str = None):
        """Generate performance table similar to research paper with FIXED indexing"""
        precision, recall, f1, support = precision_recall_fscore_support(
            targets, predictions, average=None, zero_division=0
        )
        
        # Create performance table
        performance_data = []
        for i, class_name in enumerate(self.class_names):
            performance_data.append({
                'Class': class_name,
                'Precision': f"{precision[i]:.4f}",
                'Recall': f"{recall[i]:.4f}",
                'F1-Score': f"{f1[i]:.4f}",
                'Support': int(support[i])
            })
        
        performance_df = pd.DataFrame(performance_data)
        
        # Create styled table
        fig, ax = plt.subplots(figsize=(12, len(self.class_names) * 0.6 + 2))
        ax.axis('off')
        ax.set_title('Performance Metrics by Class\n(Similar to Research Paper Format)', 
                    fontsize=14, fontweight='bold', pad=20)
        
        table = ax.table(cellText=performance_df.values,
                        rowLabels=performance_df.index,
                        colLabels=performance_df.columns,
                        cellLoc='center',
                        loc='center',
                        bbox=[0, 0, 1, 1])
        
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 1.5)
        
        # Color coding based on values with safe indexing
        num_rows = len(performance_df)
        num_cols = len(performance_df.columns)
        
        for i in range(num_rows + 1):
            for j in range(num_cols + 1):
                if (i, j) in table._cells:
                    if i == 0 or j == 0:  # Header
                        table._cells[(i, j)].set_facecolor('#4B0082')
                        table._cells[(i, j)].set_text_props(color='white', weight='bold')
                    elif j in [1, 2, 3]:  # Precision, Recall, F1 columns
                        try:
                            value = float(performance_df.iloc[i-1, j-1])
                            if value >= 0.9:
                                table._cells[(i, j)].set_facecolor('#FF6B6B')  # Red for high
                            elif value >= 0.8:
                                table._cells[(i, j)].set_facecolor('#FFD166')  # Yellow for medium
                            else:
                                table._cells[(i, j)].set_facecolor('#06D6A0')  # Green for low
                        except (ValueError, TypeError):
                            pass
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            self.logger.info(f"Performance table saved to: {save_path}")
        
        plt.show()
        
        return performance_df

    def train(self, train_loader: DataLoader, val_loader: DataLoader, 
              resume_checkpoint: Optional[str] = None):
        """Main training loop - MODIFIED to track additional metrics"""
        start_epoch = 0
        
        if resume_checkpoint and os.path.exists(resume_checkpoint):
            start_epoch = self.load_checkpoint(resume_checkpoint)
            self.logger.info(f"Resumed training from epoch {start_epoch}")
        
        best_epoch = 0
        epochs_without_improvement = 0
        
        print("\n" + "="*60)
        print("🚀 STARTING TRAINING")
        print("="*60)
        print(f"📊 Dataset: {len(train_loader.dataset)} train, {len(val_loader.dataset)} val")
        print(f"🌿 Classes: {len(self.class_names)}")
        print("="*60 + "\n")
        
        for epoch in range(start_epoch, self.config.epochs):
            self.current_epoch = epoch
            epoch_start_time = time.time()
            
            # MODIFIED: train_epoch now returns both loss and accuracy
            train_loss, train_accuracy = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)
            self.train_accuracies.append(train_accuracy)
            
            val_accuracy, val_loss = self.validate(val_loader)
            self.val_accuracies.append(val_accuracy)
            self.val_losses.append(val_loss)
            
            # Store learning rate
            current_lr = self.optimizer.param_groups[0]['lr']
            self.learning_rates.append(current_lr)
            
            self.scheduler.step(val_loss)
            epoch_time = time.time() - epoch_start_time
            
            accuracy_color = "🟢" if val_accuracy > 80 else "🟡" if val_accuracy > 60 else "🔴"
            
            print(f"\n📊 Epoch {epoch+1:02d}/{self.config.epochs} Summary:")
            print(f"   ⏱️  Time: {epoch_time:.2f}s")
            print(f"   📉 Train Loss: {train_loss:.4f}")
            print(f"   📈 Train Acc: {train_accuracy:.2f}%")
            print(f"   📊 Val Loss: {val_loss:.4f}")
            print(f"   {accuracy_color} Val Accuracy: {val_accuracy:.2f}%")
            print(f"   🔧 LR: {current_lr:.6f}")
            
            is_best = val_accuracy > self.best_accuracy
            if is_best:
                self.best_accuracy = val_accuracy
                best_epoch = epoch + 1
                epochs_without_improvement = 0
                self.save_checkpoint(epoch + 1, is_best=True)
                print(f"   💾 NEW BEST! Model saved (Accuracy: {val_accuracy:.2f}%)")
            else:
                epochs_without_improvement += 1
                self.save_checkpoint(epoch + 1)
                print(f"   📁 Checkpoint saved")
            
            if epochs_without_improvement >= self.config.patience:
                print(f"\n🛑 EARLY STOPPING at epoch {epoch+1}")
                break
            
            print("-" * 50)
        
        print("\n" + "="*60)
        print("✅ TRAINING COMPLETED")
        print("="*60)
        print(f"🏆 Best Accuracy: {self.best_accuracy:.2f}% (Epoch {best_epoch})")

# Keep the rest of your existing classes and functions (PlantDiseasePredictor, etc.) the same

def main():
    # Initialize configuration
    config = TrainingConfig()
    device = get_gpu_device()
    
    print("🌱      PLANT DISEASE DETECTION SYSTEM      🌱")
    print(f"🔧 Device: {device}")
    print(f"📁 Train data: {config.train_dir}")
    print(f"📁 Test data: {config.test_dir}")
    
    # Load disease database
    try:
        with open("plant_disease_db.json", "r") as f:
            disease_db = json.load(f)
        print("✅ Disease database loaded successfully")
    except FileNotFoundError:
        print("⚠️  Warning: plant_disease_db.json not found, using empty database")
        disease_db = {}
    
    # Data transformations
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(p=0.3),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                           [0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                           [0.229, 0.224, 0.225])
    ])
    
    # Load datasets
    print("📂 Loading datasets...")
    train_dataset = datasets.ImageFolder(config.train_dir, transform=transform)
    test_dataset = datasets.ImageFolder(config.test_dir, transform=val_transform)
    
    # Get class names
    class_names = train_dataset.classes
    
    # Split train into train/val
    train_size = int(0.8 * len(train_dataset))
    val_size = len(train_dataset) - train_size
    train_subset, val_subset = torch.utils.data.random_split(
        train_dataset, [train_size, val_size]
    )
    
    # Create data loaders
    train_loader = DataLoader(train_subset, batch_size=config.batch_size, 
                            shuffle=True, num_workers=2)
    val_loader = DataLoader(val_subset, batch_size=config.batch_size, 
                          shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, 
                           shuffle=False, num_workers=2)
    
    print(f"✅ Data loaded: {len(train_subset)} train, {len(val_subset)} val, {len(test_dataset)} test")
    print(f"🌿 Number of classes: {len(class_names)}")
    print(f"📦 Classes: {class_names}\n")
    
    # Initialize model
    num_classes = len(class_names)
    model = EfficientNet_CBAM(num_classes, model_name='efficientnet_b0').to(device)
    
    # Print model summary
    print("🧠 Model Summary:")
    print(f"   Architecture: EfficientNet-B0 with CBAM")
    print(f"   Output classes: {num_classes}")
    print(f"   Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # Initialize trainer and start training
    trainer = Trainer(model, config, device, class_names)
    trainer.train(train_loader, val_loader)
    
    # Generate comprehensive evaluation reports with training curves
    print("\n📊 GENERATING COMPREHENSIVE EVALUATION REPORTS")
    
    # NEW: Generate comprehensive report with all visualizations
    report_paths = trainer.generate_comprehensive_report(test_loader)
    
    # Final evaluation on test set
    print("\n🧪 Running final evaluation on test set...")
    test_accuracy, test_loss = trainer.validate(test_loader)
    print(f"🎯 Final Test Accuracy: {test_accuracy:.2f}%")
    print(f"📉 Final Test Loss: {test_loss:.4f}")
    
    # Save final model
    torch.save(model.state_dict(), config.model_save_path)
    
    # Initialize predictor
    predictor = PlantDiseasePredictor(model, train_dataset, device, disease_db)
    
    print("\n✅ TRAINING AND EVALUATION COMPLETED!")
    print(f"💾 Model saved as: {config.model_save_path}")
    print(f"🏆 Best model saved as: {config.best_model_save_path}")
    print(f"📊 Results saved in: {config.results_dir}")
    print("📈 Generated visualizations:")
    for name, path in report_paths.items():
        print(f"   📄 {name}: {path}")
    print("🌱 Ready for predictions!")

# Add the missing helper functions
def get_gpu_device():
    if not torch.cuda.is_available():
        raise RuntimeError("GPU not available! Please run on a machine with CUDA-enabled GPU.")
    return torch.device("cuda")

class PlantDiseasePredictor:
    def __init__(self, model: nn.Module, train_dataset: datasets.ImageFolder, 
                 device: torch.device, disease_db: dict):
        self.model = model
        self.train_dataset = train_dataset
        self.device = device
        self.disease_db = disease_db
        self.class_names = train_dataset.classes
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406],
                               [0.229, 0.224, 0.225])
        ])
    
    def predict(self, image_path: str) -> Dict:
        """Predict plant disease from image"""
        self.model.eval()
        
        try:
            image = Image.open(image_path).convert("RGB")
            image_tensor = self.transform(image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(image_tensor)
                probabilities = torch.softmax(outputs, dim=1)
                confidence, predicted = torch.max(probabilities, 1)
                all_probabilities = probabilities.cpu().numpy()[0]
            
            class_name = self.class_names[predicted.item()]
            confidence_score = confidence.item()
            
            # Get top 3 predictions
            top3_indices = np.argsort(all_probabilities)[-3:][::-1]
            top3_predictions = [
                {
                    'class': self.class_names[i],
                    'confidence': float(all_probabilities[i])
                }
                for i in top3_indices
            ]
            
            if "healthy" in class_name.lower():
                plant_name = class_name.split('_')[0]
                result = {
                    "status": "healthy",
                    "plant": plant_name,
                    "confidence": confidence_score,
                    "message": f"✅ Plant is healthy: {plant_name}",
                    "recommendation": self.disease_db.get(plant_name, {}).get("healthy", "No specific recommendations available."),
                    "all_predictions": top3_predictions
                }
            else:
                parts = class_name.split('_')
                plant_name = parts[0]
                disease_name = '_'.join(parts[1:]) if len(parts) > 1 else "Unknown"
                result = {
                    "status": "diseased",
                    "plant": plant_name,
                    "disease": disease_name,
                    "confidence": confidence_score,
                    "message": f"📋 Diagnosed: {plant_name} - {disease_name}",
                    "recommendation": self.disease_db.get(plant_name, {}).get(disease_name, "Consult with a plant expert for specific treatment."),
                    "all_predictions": top3_predictions
                }
            
            return result
            
        except Exception as e:
            return {
                "status": "error",
                "message": f"Error processing image: {str(e)}"
            }

if __name__ == "__main__":
    main()