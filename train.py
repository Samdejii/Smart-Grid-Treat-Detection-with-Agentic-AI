"""
Training Pipeline for Smart Grid Threat Detection Agents
Trains Sentinel and Prophet agents on generated datasets
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import os
from datetime import datetime

from agents.sentinel import SentinelAgent, SentinelTrainer
from agents.prophet import ProphetAgent, ProphetTrainer

class GridStateDataset(Dataset):
    """Dataset for grid state features"""
    
    def __init__(self, csv_path, sequence_length=1, feature_columns=None):
        """
        Initialize dataset
        
        Args:
            csv_path: Path to CSV file
            sequence_length: Number of timesteps in sequence (1 for Sentinel, 60+ for Prophet)
            feature_columns: List of feature column names (None = auto-detect)
        """
        print(f"Loading dataset from {csv_path}...")
        self.df = pd.read_csv(csv_path)
        self.sequence_length = sequence_length
        
        # Identify feature columns (exclude metadata and labels)
        if feature_columns is None:
            exclude_cols = ['timestep', 'hour', 'day', 'label', 'attack_type', 'converged']
            self.feature_columns = [col for col in self.df.columns if col not in exclude_cols]
        else:
            self.feature_columns = feature_columns
        
        # Extract features and labels
        self.features = self.df[self.feature_columns].values
        self.labels = self.df['label'].values if 'label' in self.df.columns else np.zeros(len(self.df))
        
        # Normalize features
        self.scaler = StandardScaler()
        self.features = self.scaler.fit_transform(self.features)
        
        print(f"✅ Loaded {len(self.df):,} samples")
        print(f"   Features: {len(self.feature_columns)} columns")
        print(f"   Attack samples: {self.labels.sum():.0f} ({self.labels.mean()*100:.2f}%)")
        print(f"   Sequence length: {sequence_length}")
    
    def __len__(self):
        # Account for sequence length
        return len(self.features) - self.sequence_length + 1
    
    def __getitem__(self, idx):
        # Get sequence of features
        if self.sequence_length == 1:
            # Single timestep (for Sentinel)
            x = self.features[idx]
            x = x.reshape(1, -1)  # (1, features)
        else:
            # Multiple timesteps (for Prophet)
            x = self.features[idx:idx + self.sequence_length]  # (seq_len, features)
        
        # Label is from the last timestep in sequence
        y = self.labels[idx + self.sequence_length - 1]
        
        return torch.FloatTensor(x), torch.tensor(y, dtype=torch.float32)


class TrainingPipeline:
    """Complete training pipeline for all agents"""
    
    def __init__(self, data_dir='data', model_dir='models', device=None):
        """
        Initialize training pipeline
        
        Args:
            data_dir: Directory containing CSV files
            model_dir: Directory to save trained models
            device: Device to train on (auto-detects if None)
        """
        self.data_dir = data_dir
        self.model_dir = model_dir
        
        # Create model directory
        os.makedirs(model_dir, exist_ok=True)
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        print(f"🚀 Training Pipeline Initialized")
        print(f"   Data directory: {data_dir}")
        print(f"   Model directory: {model_dir}")
        print(f"   Device: {self.device}")
        
        # Check for GPU compatibility
        if torch.cuda.is_available():
            compute_capability = torch.cuda.get_device_capability(0)
            if compute_capability[0] >= 12:  # Blackwell
                print(f"   ⚠️  GPU too new for PyTorch, using CPU")
                self.device = torch.device('cpu')
    
    def load_datasets(self, baseline_path, attacked_paths, sequence_length=1):
        """
        Load and combine datasets
        
        Args:
            baseline_path: Path to baseline CSV
            attacked_paths: List of paths to attacked CSVs
            sequence_length: Sequence length for dataset
        
        Returns:
            Combined dataset
        """
        print(f"\n{'='*60}")
        print(f"LOADING DATASETS (Sequence Length: {sequence_length})")
        print(f"{'='*60}")
        
        # Load baseline
        baseline_dataset = GridStateDataset(baseline_path, sequence_length=sequence_length)
        
        # Load attacked datasets
        attacked_datasets = []
        for path in attacked_paths:
            dataset = GridStateDataset(path, sequence_length=sequence_length)
            attacked_datasets.append(dataset)
        
        # Combine datasets
        # For simplicity, we'll train on attacked data (which includes normal + attack samples)
        # In practice, you might want to balance the datasets
        
        if len(attacked_datasets) == 1:
            combined_dataset = attacked_datasets[0]
        else:
            # Concatenate multiple attacked datasets
            combined_dataset = torch.utils.data.ConcatDataset(attacked_datasets)
        
        print(f"\n✅ Datasets loaded")
        print(f"   Total samples: {len(combined_dataset):,}")
        
        return combined_dataset
    
    def train_sentinel(self, days=7, epochs=20, batch_size=64, learning_rate=0.001):
        """
        Train Sentinel agent
        
        Args:
            days: Number of days of data to use (7 or 30)
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
        """
        print(f"\n{'='*60}")
        print(f"TRAINING SENTINEL AGENT")
        print(f"{'='*60}")
        
        # Load data (single timestep for Sentinel)
        baseline_path = f"{self.data_dir}/baseline_{days}days.csv"
        attacked_paths = [
            f"{self.data_dir}/attacked_fdia_{days}days.csv",
            f"{self.data_dir}/attacked_der_{days}days.csv"
        ]
        
        dataset = self.load_datasets(baseline_path, attacked_paths, sequence_length=1)
        
        # Split into train/val
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        print(f"\n📊 Data Split:")
        print(f"   Training samples: {train_size:,}")
        print(f"   Validation samples: {val_size:,}")
        
        # Create agent
        # Get feature count from dataset
        sample_features = dataset[0][0].shape[-1] if isinstance(dataset, GridStateDataset) else dataset.datasets[0][0][0].shape[-1]
        
        sentinel = SentinelAgent(
            input_size=sample_features,
            hidden_size=128,
            num_layers=3,
            num_heads=4
        )
        
        trainer = SentinelTrainer(sentinel, learning_rate=learning_rate, device=self.device)
        
        # Training loop
        print(f"\n🏋️  Training for {epochs} epochs...")
        train_losses = []
        val_losses = []
        val_accuracies = []
        
        best_val_acc = 0.0
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            print("-" * 60)
            
            # Train
            train_loss, train_acc = trainer.train_epoch(train_loader, epoch)
            
            # Validate
            val_loss, val_acc = trainer.evaluate(val_loader)
            
            # Log
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            val_accuracies.append(val_acc)
            
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                model_path = f"{self.model_dir}/sentinel_best.pth"
                trainer.save_checkpoint(model_path, epoch, val_acc)
        
        # Save final model
        final_model_path = f"{self.model_dir}/sentinel_final.pth"
        trainer.save_checkpoint(final_model_path, epochs, val_accuracies[-1])
        
        # Plot training curves
        self._plot_training_curves(train_losses, val_losses, val_accuracies, "Sentinel")
        
        print(f"\n✅ Sentinel training complete!")
        print(f"   Best validation accuracy: {best_val_acc:.2f}%")
        
        return sentinel, trainer
    
    def train_prophet(self, days=7, epochs=20, batch_size=32, learning_rate=0.0005, sequence_length=60):
        """
        Train Prophet agent
        
        Args:
            days: Number of days of data to use
            epochs: Number of training epochs
            batch_size: Batch size
            learning_rate: Learning rate
            sequence_length: Sequence length (timesteps of history)
        """
        print(f"\n{'='*60}")
        print(f"TRAINING PROPHET AGENT")
        print(f"{'='*60}")
        
        # Load data (sequences for Prophet)
        baseline_path = f"{self.data_dir}/baseline_{days}days.csv"
        attacked_paths = [
            f"{self.data_dir}/attacked_fdia_{days}days.csv",
            f"{self.data_dir}/attacked_der_{days}days.csv"
        ]
        
        dataset = self.load_datasets(baseline_path, attacked_paths, sequence_length=sequence_length)
        
        # Split
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
        
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        
        print(f"\n📊 Data Split:")
        print(f"   Training samples: {train_size:,}")
        print(f"   Validation samples: {val_size:,}")
        
        # Create agent
        sample_features = dataset[0][0].shape[-1] if isinstance(dataset, GridStateDataset) else dataset.datasets[0][0][0].shape[-1]
        
        prophet = ProphetAgent(
            input_size=sample_features,
            hidden_size=256,
            num_layers=3,
            dropout=0.2,
            prediction_horizon=720  # 2 hours
        )
        
        trainer = ProphetTrainer(prophet, learning_rate=learning_rate, device=self.device)
        
        # Training loop
        print(f"\n🏋️  Training for {epochs} epochs...")
        train_losses = []
        val_metrics_list = []
        
        best_val_f1 = 0.0
        
        for epoch in range(epochs):
            print(f"\nEpoch {epoch+1}/{epochs}")
            print("-" * 60)
            
            # Train
            train_loss, train_acc = trainer.train_epoch(train_loader, epoch)
            
            # Validate
            val_metrics = trainer.evaluate(val_loader)
            
            # Log
            train_losses.append(train_loss)
            val_metrics_list.append(val_metrics)
            
            print(f"  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            print(f"  Val Loss: {val_metrics['loss']:.4f}, Val Acc: {val_metrics['accuracy']:.2f}%")
            print(f"  Val Precision: {val_metrics['precision']:.2f}%, Recall: {val_metrics['recall']:.2f}%, F1: {val_metrics['f1']:.2f}%")
            
            # Save best model (based on F1 score)
            if val_metrics['f1'] > best_val_f1:
                best_val_f1 = val_metrics['f1']
                model_path = f"{self.model_dir}/prophet_best.pth"
                trainer.save_checkpoint(model_path, epoch, val_metrics)
        
        # Save final model
        final_model_path = f"{self.model_dir}/prophet_final.pth"
        trainer.save_checkpoint(final_model_path, epochs, val_metrics_list[-1])
        
        # Plot training curves
        val_losses = [m['loss'] for m in val_metrics_list]
        val_accuracies = [m['accuracy'] for m in val_metrics_list]
        self._plot_training_curves(train_losses, val_losses, val_accuracies, "Prophet")
        
        print(f"\n✅ Prophet training complete!")
        print(f"   Best validation F1: {best_val_f1:.2f}%")
        
        return prophet, trainer
    
    def _plot_training_curves(self, train_losses, val_losses, val_accuracies, agent_name):
        """Plot and save training curves"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Loss curves
        ax1.plot(train_losses, label='Train Loss')
        ax1.plot(val_losses, label='Val Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title(f'{agent_name} - Training Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy curve
        ax2.plot(val_accuracies, label='Val Accuracy', color='green')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.set_title(f'{agent_name} - Validation Accuracy')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        
        # Save plot
        plot_path = f"{self.model_dir}/{agent_name.lower()}_training_curves.png"
        plt.savefig(plot_path, dpi=150)
        print(f"   📈 Training curves saved: {plot_path}")
        plt.close()
    
    def train_all(self, days=7, sentinel_epochs=20, prophet_epochs=20):
        """
        Train all agents
        
        Args:
            days: Number of days of data (7 or 30)
            sentinel_epochs: Epochs for Sentinel
            prophet_epochs: Epochs for Prophet
        """
        print(f"\n{'='*60}")
        print(f"TRAINING ALL AGENTS ({days} DAYS OF DATA)")
        print(f"{'='*60}")
        
        start_time = datetime.now()
        
        # Train Sentinel
        sentinel, sentinel_trainer = self.train_sentinel(
            days=days,
            epochs=sentinel_epochs,
            batch_size=64,
            learning_rate=0.001
        )
        
        # Train Prophet
        prophet, prophet_trainer = self.train_prophet(
            days=days,
            epochs=prophet_epochs,
            batch_size=32,
            learning_rate=0.0005,
            sequence_length=60
        )
        
        elapsed = (datetime.now() - start_time).total_seconds()
        
        print(f"\n{'='*60}")
        print(f"✅ ALL AGENTS TRAINED!")
        print(f"{'='*60}")
        print(f"Total training time: {elapsed/60:.1f} minutes ({elapsed/3600:.2f} hours)")
        print(f"\nTrained models saved to: {self.model_dir}/")
        print(f"  - sentinel_best.pth")
        print(f"  - sentinel_final.pth")
        print(f"  - prophet_best.pth")
        print(f"  - prophet_final.pth")
        print(f"\nTraining curves saved as PNG files")
        print(f"\n🎉 Ready for autonomous simulations and experiments!")


# Main execution
if __name__ == "__main__":
    print("🚀 Smart Grid AI Training Pipeline\n")
    
    # Configuration
    DAYS = 7  # CHANGE TO 30 FOR FINAL PUBLICATION TRAINING
    SENTINEL_EPOCHS = 20  # Increase to 50+ for better accuracy
    PROPHET_EPOCHS = 20   # Increase to 50+ for better accuracy
    
    print(f"Configuration:")
    print(f"  Dataset: {DAYS} days")
    print(f"  Sentinel epochs: {SENTINEL_EPOCHS}")
    print(f"  Prophet epochs: {PROPHET_EPOCHS}")
    print(f"  Device: Auto-detect (CPU/GPU)")
    print()
    
    # Check data files exist
    required_files = [
        f'data/baseline_{DAYS}days.csv',
        f'data/attacked_fdia_{DAYS}days.csv',
        f'data/attacked_der_{DAYS}days.csv'
    ]
    
    missing_files = [f for f in required_files if not os.path.exists(f)]
    
    if missing_files:
        print("❌ ERROR: Required data files not found:")
        for f in missing_files:
            print(f"   - {f}")
        print("\nPlease run generate_datasets.py first!")
        exit(1)
    
    print("✅ All required data files found\n")
    
    # Create pipeline
    pipeline = TrainingPipeline(data_dir='data', model_dir='models')
    
    # Train all agents
    pipeline.train_all(days=DAYS, sentinel_epochs=SENTINEL_EPOCHS, prophet_epochs=PROPHET_EPOCHS)
    
    print("\n" + "="*60)
    print("NEXT STEPS:")
    print("="*60)
    print("1. Check training curves in models/ folder")
    print("2. Build demo interface (demo_interactive.py)")
    print("3. Build autonomous simulation (run_autonomous.py)")
    print("4. Run 30-day experiments for publication")
    print("5. Generate results graphs and tables")
    print("\n✅ Training pipeline complete!")