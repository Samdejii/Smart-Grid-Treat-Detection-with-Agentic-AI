"""
Sentinel Agent - Anomaly Detection for Smart Grid Threats
Uses Transformer-based architecture to detect unusual patterns in real-time
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Dict

class SentinelAgent(nn.Module):
    """
    Sentinel: Real-time anomaly detection agent
    
    Architecture: Transformer Encoder
    - Processes grid state features (voltages, power flows)
    - Outputs anomaly score (0 = normal, 1 = anomalous)
    - Trained on baseline data to learn normal patterns
    """
    
    def __init__(self, 
                 input_size: int = 30,
                 hidden_size: int = 128,
                 num_layers: int = 3,
                 num_heads: int = 4,
                 dropout: float = 0.1):
        """
        Initialize Sentinel Agent
        
        Args:
            input_size: Number of input features (bus voltages, loads, etc.)
            hidden_size: Hidden layer dimension
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super(SentinelAgent, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # Input projection
        self.input_projection = nn.Linear(input_size, hidden_size)
        
        # Positional encoding (for sequence awareness)
        self.pos_encoding = nn.Parameter(torch.randn(1, 100, hidden_size))
        
        # Transformer encoder layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 4,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        # Classification head (anomaly score)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
            nn.Sigmoid()  # Output between 0 and 1
        )
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(hidden_size)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input tensor of shape (batch_size, sequence_length, input_size)
        
        Returns:
            Anomaly scores of shape (batch_size, 1)
        """
        batch_size, seq_len, _ = x.shape
        
        # Project input to hidden dimension
        x = self.input_projection(x)
        
        # Add positional encoding
        if seq_len <= self.pos_encoding.shape[1]:
            x = x + self.pos_encoding[:, :seq_len, :]
        
        # Apply layer norm
        x = self.layer_norm(x)
        
        # Transformer encoding
        x = self.transformer_encoder(x)
        
        # Use last timestep for classification
        x = x[:, -1, :]
        
        # Classify
        anomaly_score = self.classifier(x)
        
        return anomaly_score
    
    def detect_anomaly(self, 
                      grid_state: np.ndarray,
                      threshold: float = 0.75,
                      device: torch.device = None) -> Tuple[bool, float]:
        """
        Detect if current grid state is anomalous
        
        Args:
            grid_state: Grid state features (numpy array or dict)
            threshold: Anomaly threshold (default: 0.75)
            device: Device to run inference on (auto-detects if None)
        
        Returns:
            (is_anomalous, anomaly_score)
        """
        if device is None:
            device = next(self.parameters()).device
        
        self.eval()  # Set to evaluation mode
        
        with torch.no_grad():
            # Convert to tensor
            if isinstance(grid_state, dict):
                # Extract features from dict
                features = self._extract_features_from_dict(grid_state)
            else:
                features = grid_state
            
            # Ensure correct shape (batch_size, seq_len, features)
            if len(features.shape) == 1:
                features = features.reshape(1, 1, -1)
            elif len(features.shape) == 2:
                features = features.reshape(1, features.shape[0], features.shape[1])
            
            # Truncate or pad to match input_size
            if features.shape[2] > self.input_size:
                features = features[:, :, :self.input_size]
            elif features.shape[2] < self.input_size:
                padding = torch.zeros(features.shape[0], features.shape[1], 
                                    self.input_size - features.shape[2])
                features = torch.cat([features, padding], dim=2)
            
            # Convert to tensor if numpy
            if isinstance(features, np.ndarray):
                features = torch.FloatTensor(features)
            
            # Move to device
            features = features.to(device)
            
            # Get anomaly score
            score = self.forward(features).item()
            
            # Determine if anomalous
            is_anomalous = score > threshold
            
            return is_anomalous, score
    
    def _extract_features_from_dict(self, state_dict: Dict) -> torch.Tensor:
        """Extract feature vector from state dictionary"""
        features = []
        
        # Voltage statistics
        if 'voltage_mean' in state_dict:
            features.append(state_dict['voltage_mean'])
        if 'voltage_std' in state_dict:
            features.append(state_dict['voltage_std'])
        if 'voltage_min' in state_dict:
            features.append(state_dict['voltage_min'])
        if 'voltage_max' in state_dict:
            features.append(state_dict['voltage_max'])
        
        # Individual bus voltages (first 20)
        for i in range(20):
            key = f'bus_{i}_voltage'
            if key in state_dict:
                features.append(state_dict[key])
        
        # Line loading
        if 'line_loading_mean' in state_dict:
            features.append(state_dict['line_loading_mean'])
        if 'line_loading_std' in state_dict:
            features.append(state_dict['line_loading_std'])
        if 'line_loading_max' in state_dict:
            features.append(state_dict['line_loading_max'])
        
        # Generation and load
        if 'total_gen_mw' in state_dict:
            features.append(state_dict['total_gen_mw'])
        if 'total_load_mw' in state_dict:
            features.append(state_dict['total_load_mw'])
        
        return torch.FloatTensor(features)


class SentinelTrainer:
    """Helper class for training Sentinel agent"""
    
    def __init__(self, agent: SentinelAgent, learning_rate: float = 0.001, device: torch.device = None):
        """
        Initialize trainer
        
        Args:
            agent: SentinelAgent instance
            learning_rate: Learning rate for optimizer
            device: Device to train on (auto-detects if None)
        """
        self.agent = agent
        self.optimizer = torch.optim.Adam(agent.parameters(), lr=learning_rate)
        self.criterion = nn.BCELoss()  # Binary cross-entropy
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = device
        
        self.agent.to(self.device)
        
        # Print GPU info
        print(f"✅ Sentinel Trainer initialized")
        print(f"   Device: {self.device}")
        if torch.cuda.is_available():
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        print(f"   Parameters: {sum(p.numel() for p in agent.parameters()):,}")
    
    def train_epoch(self, train_loader, epoch: int):
        """Train for one epoch"""
        self.agent.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (data, labels) in enumerate(train_loader):
            data, labels = data.to(self.device), labels.to(self.device)
            
            # Zero gradients
            self.optimizer.zero_grad()
            
            # Forward pass
            outputs = self.agent(data)
            loss = self.criterion(outputs, labels.unsqueeze(1).float())
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Statistics
            total_loss += loss.item()
            predictions = (outputs > 0.5).float()
            correct += (predictions == labels.unsqueeze(1)).sum().item()
            total += labels.size(0)
            
            # Progress
            if batch_idx % 10 == 0:
                print(f"  Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}")
        
        avg_loss = total_loss / len(train_loader)
        accuracy = 100 * correct / total
        
        return avg_loss, accuracy
    
    def evaluate(self, val_loader):
        """Evaluate on validation set"""
        self.agent.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, labels in val_loader:
                data, labels = data.to(self.device), labels.to(self.device)
                
                outputs = self.agent(data)
                loss = self.criterion(outputs, labels.unsqueeze(1).float())
                
                total_loss += loss.item()
                predictions = (outputs > 0.5).float()
                correct += (predictions == labels.unsqueeze(1)).sum().item()
                total += labels.size(0)
        
        avg_loss = total_loss / len(val_loader)
        accuracy = 100 * correct / total
        
        return avg_loss, accuracy
    
    def save_checkpoint(self, filepath: str, epoch: int, val_accuracy: float):
        """Save model checkpoint"""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.agent.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'val_accuracy': val_accuracy,
        }, filepath)
        print(f"✅ Checkpoint saved: {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.agent.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"✅ Checkpoint loaded: {filepath}")
        return checkpoint['epoch'], checkpoint['val_accuracy']


# Testing and demonstration
if __name__ == "__main__":
    print("🔍 Testing Sentinel Agent\n")
    
    # Check GPU FIRST
    print("="*60)
    print("GPU CHECK")
    print("="*60)
    
    # Check for RTX 5080 (Blackwell) incompatibility
    gpu_available = torch.cuda.is_available()
    if gpu_available:
        gpu_name = torch.cuda.get_device_name(0)
        compute_capability = torch.cuda.get_device_capability(0)
        print(f"GPU Detected: {gpu_name}")
        print(f"Compute Capability: sm_{compute_capability[0]}{compute_capability[1]}")
        
        # Check if compute capability is supported
        if compute_capability[0] >= 12:  # Blackwell (sm_120+)
            print(f"⚠️  WARNING: {gpu_name} (sm_{compute_capability[0]}{compute_capability[1]}) is too new!")
            print(f"   PyTorch {torch.__version__} doesn't support Blackwell GPUs yet.")
            print(f"   Forcing CPU mode to avoid errors.")
            print(f"   Wait for PyTorch 2.6+ or use nightly builds for GPU support.")
            device = torch.device('cpu')
        else:
            print(f"✅ GPU is compatible! Using CUDA.")
            print(f"   CUDA Version: {torch.version.cuda}")
            print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
            device = torch.device('cuda')
    else:
        print("⚠️  No GPU detected - using CPU")
        device = torch.device('cpu')
    
    print(f"\n🎯 Training Device: {device}")
    
    # Test 1: Create agent
    print("\n" + "="*60)
    print("TEST 1: Creating Sentinel Agent")
    print("="*60)
    
    agent = SentinelAgent(
        input_size=30,
        hidden_size=128,
        num_layers=3,
        num_heads=4
    ).to(device)
    
    print(f"✅ Agent created on {device}")
    print(f"   Input size: 30 features")
    print(f"   Hidden size: 128")
    print(f"   Parameters: {sum(p.numel() for p in agent.parameters()):,}")
    
    # Test 2: Forward pass with dummy data
    print("\n" + "="*60)
    print("TEST 2: Forward Pass Test")
    print("="*60)
    
    dummy_input = torch.randn(2, 10, 30).to(device)
    output = agent(dummy_input)
    
    print(f"✅ Forward pass successful")
    print(f"   Input shape: {dummy_input.shape}")
    print(f"   Output shape: {output.shape}")
    print(f"   Output device: {output.device}")
    print(f"   Output values: {output.squeeze().cpu().detach().numpy()}")
    
    # Test 3: Anomaly detection
    print("\n" + "="*60)
    print("TEST 3: Anomaly Detection (Untrained Model)")
    print("="*60)
    print("⚠️  Note: Model is untrained, so scores are random!")
    print("    After training, abnormal states should score higher.\n")
    
    normal_state = {
        'voltage_mean': 1.02,
        'voltage_std': 0.01,
        'voltage_min': 1.00,
        'voltage_max': 1.04,
        'line_loading_mean': 45.0,
        'total_gen_mw': 1500.0,
        'total_load_mw': 1450.0
    }
    
    is_anomalous, score = agent.detect_anomaly(normal_state, threshold=0.75, device=device)
    print(f"Normal state: Anomalous={is_anomalous}, Score={score:.4f}")
    
    abnormal_state = {
        'voltage_mean': 1.15,
        'voltage_std': 0.08,
        'voltage_min': 0.92,
        'voltage_max': 1.20,
        'line_loading_mean': 95.0,
        'total_gen_mw': 1500.0,
        'total_load_mw': 1600.0
    }
    
    is_anomalous, score = agent.detect_anomaly(abnormal_state, threshold=0.75, device=device)
    print(f"Abnormal state: Anomalous={is_anomalous}, Score={score:.4f}")
    
    # Test 4: Trainer
    print("\n" + "="*60)
    print("TEST 4: Trainer Setup")
    print("="*60)
    
    trainer = SentinelTrainer(agent, learning_rate=0.001, device=device)
    
    print("\n✅ All tests passed!")
    print("\nNext steps:")
    print("1. Create training pipeline to load CSV data")
    print("2. Train Sentinel on baseline data")
    print("3. Validate on attacked data")
    print("4. After training, anomaly detection will work properly!")