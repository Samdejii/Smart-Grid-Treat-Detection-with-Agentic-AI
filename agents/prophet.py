"""
Prophet Agent - Predictive Threat Detection for Smart Grid
Uses LSTM to forecast threats 2-4 hours ahead by analyzing temporal patterns
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple, Dict, List

class ProphetAgent(nn.Module):
    """
    Prophet: Predictive threat forecasting agent
    
    Architecture: LSTM (Long Short-Term Memory)
    - Analyzes sequences of grid states over time
    - Predicts future threat probability 2-4 hours ahead
    - Trained on historical attack patterns
    """
    
    def __init__(self,
                 input_size: int = 30,
                 hidden_size: int = 256,
                 num_layers: int = 3,
                 dropout: float = 0.2,
                 prediction_horizon: int = 720):  # 2 hours @ 10-sec resolution
        """
        Initialize Prophet Agent
        
        Args:
            input_size: Number of input features per timestep
            hidden_size: LSTM hidden dimension
            num_layers: Number of LSTM layers
            dropout: Dropout probability
            prediction_horizon: How many timesteps ahead to predict (default: 720 = 2 hours)
        """
        super(ProphetAgent, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.prediction_horizon = prediction_horizon
        
        # LSTM layers
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=False
        )
        
        # Attention mechanism (helps focus on important timesteps)
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1)
        )
        
        # Prediction head
        self.predictor = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, hidden_size // 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 4, 1),
            nn.Sigmoid()  # Threat probability (0-1)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass
        
        Args:
            x: Input sequence of shape (batch_size, sequence_length, input_size)
        
        Returns:
            Threat probabilities of shape (batch_size, 1)
        """
        batch_size, seq_len, _ = x.shape
        
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Apply attention to LSTM outputs
        attention_scores = self.attention(lstm_out)  # (batch, seq_len, 1)
        attention_weights = torch.softmax(attention_scores, dim=1)
        
        # Weighted sum of LSTM outputs
        context = torch.sum(attention_weights * lstm_out, dim=1)  # (batch, hidden_size)
        
        # Predict threat probability
        threat_prob = self.predictor(context)
        
        return threat_prob
    
    def predict_threat(self,
                      grid_history: np.ndarray,
                      threshold: float = 0.80,
                      device: torch.device = None) -> Tuple[bool, float, int]:
        """
        Predict if a threat will occur in the prediction horizon
        
        Args:
            grid_history: Historical grid states (numpy array or list of dicts)
            threshold: Threat threshold (default: 0.80)
            device: Device to run inference on
        
        Returns:
            (threat_predicted, threat_probability, time_to_threat_minutes)
        """
        if device is None:
            device = next(self.parameters()).device
        
        self.eval()
        
        with torch.no_grad():
            # Convert to tensor
            if isinstance(grid_history, list):
                # List of state dicts
                features = [self._extract_features_from_dict(state) for state in grid_history]
                features = torch.stack(features).unsqueeze(0)  # (1, seq_len, features)
            else:
                features = grid_history
            
            # Ensure correct shape
            if len(features.shape) == 2:
                features = features.unsqueeze(0)  # Add batch dimension
            
            # Pad or truncate to input_size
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
            
            # Get threat probability
            threat_prob = self.forward(features).item()
            
            # Predict threat
            threat_predicted = threat_prob > threshold
            
            # Estimate time to threat (simplified: assume threat in middle of horizon)
            time_to_threat_seconds = self.prediction_horizon * 10  # 10-sec resolution
            time_to_threat_minutes = time_to_threat_seconds // 60
            
            return threat_predicted, threat_prob, time_to_threat_minutes
    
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
    
    def get_attention_weights(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get attention weights for interpretability
        Shows which timesteps the model focuses on
        """
        self.eval()
        with torch.no_grad():
            lstm_out, _ = self.lstm(x)
            attention_scores = self.attention(lstm_out)
            attention_weights = torch.softmax(attention_scores, dim=1)
            return attention_weights.squeeze(-1)  # (batch, seq_len)


class ProphetTrainer:
    """Helper class for training Prophet agent"""
    
    def __init__(self, agent: ProphetAgent, learning_rate: float = 0.0005, device: torch.device = None):
        """
        Initialize trainer
        
        Args:
            agent: ProphetAgent instance
            learning_rate: Learning rate for optimizer
            device: Device to train on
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
        
        # Print info
        print(f"✅ Prophet Trainer initialized")
        print(f"   Device: {self.device}")
        if torch.cuda.is_available():
            print(f"   GPU: {torch.cuda.get_device_name(0)}")
            print(f"   GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        print(f"   Parameters: {sum(p.numel() for p in agent.parameters()):,}")
        print(f"   Prediction Horizon: {agent.prediction_horizon} timesteps ({agent.prediction_horizon * 10 // 60} minutes)")
    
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
            
            # Gradient clipping (helps with LSTM training)
            torch.nn.utils.clip_grad_norm_(self.agent.parameters(), max_norm=1.0)
            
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
        
        # Metrics for threat prediction
        true_positives = 0
        false_positives = 0
        true_negatives = 0
        false_negatives = 0
        
        with torch.no_grad():
            for data, labels in val_loader:
                data, labels = data.to(self.device), labels.to(self.device)
                
                outputs = self.agent(data)
                loss = self.criterion(outputs, labels.unsqueeze(1).float())
                
                total_loss += loss.item()
                predictions = (outputs > 0.5).float()
                
                # Confusion matrix
                true_positives += ((predictions == 1) & (labels.unsqueeze(1) == 1)).sum().item()
                false_positives += ((predictions == 1) & (labels.unsqueeze(1) == 0)).sum().item()
                true_negatives += ((predictions == 0) & (labels.unsqueeze(1) == 0)).sum().item()
                false_negatives += ((predictions == 0) & (labels.unsqueeze(1) == 1)).sum().item()
                
                correct += (predictions == labels.unsqueeze(1)).sum().item()
                total += labels.size(0)
        
        avg_loss = total_loss / len(val_loader)
        accuracy = 100 * correct / total
        
        # Calculate precision, recall, F1
        precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) > 0 else 0
        recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        metrics = {
            'loss': avg_loss,
            'accuracy': accuracy,
            'precision': precision * 100,
            'recall': recall * 100,
            'f1': f1 * 100
        }
        
        return metrics
    
    def save_checkpoint(self, filepath: str, epoch: int, metrics: Dict):
        """Save model checkpoint"""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.agent.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
        }, filepath)
        print(f"✅ Checkpoint saved: {filepath}")
    
    def load_checkpoint(self, filepath: str):
        """Load model checkpoint"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.agent.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"✅ Checkpoint loaded: {filepath}")
        return checkpoint['epoch'], checkpoint['metrics']


# Testing and demonstration
if __name__ == "__main__":
    print("🔮 Testing Prophet Agent\n")
    
    # Check device
    print("="*60)
    print("DEVICE CHECK")
    print("="*60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        compute_capability = torch.cuda.get_device_capability(0)
        print(f"GPU Detected: {gpu_name}")
        print(f"Compute Capability: sm_{compute_capability[0]}{compute_capability[1]}")
        
        if compute_capability[0] >= 12:  # Blackwell
            print(f"⚠️  WARNING: GPU too new for PyTorch {torch.__version__}")
            print(f"   Using CPU mode")
            device = torch.device('cpu')
        else:
            print(f"✅ Using GPU: {gpu_name}")
    else:
        print("⚠️  No GPU detected")
    
    print(f"🎯 Training Device: {device}\n")
    
    # Test 1: Create agent
    print("="*60)
    print("TEST 1: Creating Prophet Agent")
    print("="*60)
    
    agent = ProphetAgent(
        input_size=30,
        hidden_size=256,
        num_layers=3,
        dropout=0.2,
        prediction_horizon=720  # 2 hours
    ).to(device)
    
    print(f"✅ Agent created on {device}")
    print(f"   Input size: 30 features")
    print(f"   Hidden size: 256")
    print(f"   LSTM layers: 3")
    print(f"   Prediction horizon: 720 timesteps (2 hours)")
    print(f"   Parameters: {sum(p.numel() for p in agent.parameters()):,}")
    
    # Test 2: Forward pass with sequence data
    print("\n" + "="*60)
    print("TEST 2: Forward Pass Test (Sequence Processing)")
    print("="*60)
    
    # Simulate 60 timesteps (10 minutes) of history
    dummy_sequence = torch.randn(2, 60, 30).to(device)  # batch=2, seq=60, features=30
    output = agent(dummy_sequence)
    
    print(f"✅ Forward pass successful")
    print(f"   Input shape: {dummy_sequence.shape}")
    print(f"   Output shape: {output.shape}")
    print(f"   Output device: {output.device}")
    print(f"   Threat probabilities: {output.squeeze().cpu().detach().numpy()}")
    
    # Test 3: Threat prediction
    print("\n" + "="*60)
    print("TEST 3: Threat Prediction (Untrained Model)")
    print("="*60)
    print("⚠️  Note: Model is untrained, predictions are random!")
    print("    After training, it will learn attack patterns.\n")
    
    # Create sequence of normal states
    normal_history = []
    for t in range(60):  # 10 minutes of history
        state = {
            'voltage_mean': 1.02 + np.random.normal(0, 0.005),
            'voltage_std': 0.01,
            'voltage_min': 1.00,
            'voltage_max': 1.04,
            'line_loading_mean': 45.0,
            'total_gen_mw': 1500.0,
            'total_load_mw': 1450.0
        }
        normal_history.append(state)
    
    threat_pred, threat_prob, eta_minutes = agent.predict_threat(
        normal_history, threshold=0.80, device=device
    )
    print(f"Normal sequence:")
    print(f"  Threat predicted: {threat_pred}")
    print(f"  Threat probability: {threat_prob:.4f}")
    print(f"  ETA if threat: {eta_minutes} minutes\n")
    
    # Create sequence with anomaly trend
    anomalous_history = []
    for t in range(60):
        # Gradually increasing voltage (potential attack pattern)
        state = {
            'voltage_mean': 1.02 + (t / 60) * 0.15,  # Rising trend
            'voltage_std': 0.01 + (t / 60) * 0.05,   # Increasing variation
            'voltage_min': 1.00,
            'voltage_max': 1.04 + (t / 60) * 0.15,
            'line_loading_mean': 45.0 + (t / 60) * 30,  # Increasing load
            'total_gen_mw': 1500.0,
            'total_load_mw': 1450.0 + (t / 60) * 100
        }
        anomalous_history.append(state)
    
    threat_pred, threat_prob, eta_minutes = agent.predict_threat(
        anomalous_history, threshold=0.80, device=device
    )
    print(f"Anomalous sequence (rising voltage trend):")
    print(f"  Threat predicted: {threat_pred}")
    print(f"  Threat probability: {threat_prob:.4f}")
    print(f"  ETA if threat: {eta_minutes} minutes")
    
    # Test 4: Attention weights
    print("\n" + "="*60)
    print("TEST 4: Attention Mechanism")
    print("="*60)
    
    attention_weights = agent.get_attention_weights(dummy_sequence)
    print(f"✅ Attention weights computed")
    print(f"   Shape: {attention_weights.shape}")
    print(f"   First sample attention (sum={attention_weights[0].sum():.4f}):")
    print(f"   {attention_weights[0][:10].cpu().numpy()}")  # First 10 timesteps
    
    # Test 5: Trainer
    print("\n" + "="*60)
    print("TEST 5: Trainer Setup")
    print("="*60)
    
    trainer = ProphetTrainer(agent, learning_rate=0.0005, device=device)
    
    print("\n✅ All tests passed!")
    print("\nNext steps:")
    print("1. Create training pipeline to prepare sequence data")
    print("2. Train Prophet on historical attack patterns")
    print("3. Validate predictive accuracy")
    print("4. After training, Prophet will forecast threats 2-4 hours ahead!")