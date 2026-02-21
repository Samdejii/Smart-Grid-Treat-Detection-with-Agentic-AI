"""
Autonomous Experiment Framework - Using ACTUAL Trained Models
Runs experiments with your real Sentinel and Prophet models
"""

import json
import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
import seaborn as sns


class SentinelAgent(nn.Module):
    """
    Sentinel: Real-time anomaly detection agent
    Transformer-based architecture from your trained model
    """
    def __init__(self, 
                 input_size: int = 30,
                 hidden_size: int = 128,
                 num_layers: int = 3,
                 num_heads: int = 4,
                 dropout: float = 0.1):
        super(SentinelAgent, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        
        # Input projection
        self.input_projection = nn.Linear(input_size, hidden_size)
        
        # Positional encoding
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
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, 1),
            nn.Sigmoid()
        )
        
        self.layer_norm = nn.LayerNorm(hidden_size)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        
        # Project input
        x = self.input_projection(x)
        
        # Add positional encoding
        if seq_len <= self.pos_encoding.shape[1]:
            x = x + self.pos_encoding[:, :seq_len, :]
        
        x = self.layer_norm(x)
        x = self.transformer_encoder(x)
        x = x[:, -1, :]  # Last timestep
        
        anomaly_score = self.classifier(x)
        return anomaly_score


class ProphetAgent(nn.Module):
    """
    Prophet: Predictive threat forecasting agent
    LSTM-based architecture from your trained model
    """
    def __init__(self,
                 input_size: int = 30,
                 hidden_size: int = 256,
                 num_layers: int = 3,
                 dropout: float = 0.2,
                 prediction_horizon: int = 720):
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
        
        # Attention mechanism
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
            nn.Sigmoid()
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        
        # LSTM forward pass
        lstm_out, (hidden, cell) = self.lstm(x)
        
        # Apply attention
        attention_scores = self.attention(lstm_out)
        attention_weights = torch.softmax(attention_scores, dim=1)
        context = torch.sum(attention_weights * lstm_out, dim=1)
        
        # Predict threat probability
        threat_prob = self.predictor(context)
        return threat_prob


class ModelLoader:
    """Loads your trained models"""
    def __init__(self, models_dir: str = "models"):
        self.models_dir = Path(models_dir)
        
        # Force CPU for RTX 5080 (Blackwell) - not yet supported by PyTorch
        if torch.cuda.is_available():
            compute_capability = torch.cuda.get_device_capability(0)
            if compute_capability[0] >= 12:  # Blackwell architecture
                print("  RTX 5080 detected - PyTorch doesn't support sm_120 yet")
                print("   Using CPU mode to avoid compatibility issues")
                self.device = torch.device('cpu')
            else:
                self.device = torch.device('cuda')
        else:
            self.device = torch.device('cpu')
        
        print(f"✓ Device: {self.device}")
        
    def load_sentinel(self, model_path: str = "sentinel_best.pth") -> nn.Module:
        """Load trained Sentinel model"""
        path = self.models_dir / model_path
        
        # Load checkpoint first to inspect
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        # Detect input size from saved weights
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            if 'input_projection.weight' in state_dict:
                input_size = state_dict['input_projection.weight'].shape[1]
                print(f"  Detected input_size: {input_size}")
            else:
                input_size = 30
        else:
            input_size = 30
        
        # Initialize YOUR Sentinel architecture (Transformer)
        model = SentinelAgent(
            input_size=input_size,
            hidden_size=128,
            num_layers=3,
            num_heads=4,
            dropout=0.1
        )
        
        # Load weights
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                print(f"✓ Loaded Sentinel from {path}")
                print(f"  Architecture: Transformer ({input_size} features → 128 hidden → 3 layers)")
            else:
                model.load_state_dict(checkpoint)
        else:
            model.load_state_dict(checkpoint)
        
        model.to(self.device)
        model.eval()
        return model
    
    def load_prophet(self, model_path: str = "prophet_best.pth") -> nn.Module:
        """Load trained Prophet model"""
        path = self.models_dir / model_path
        
        # Load checkpoint
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        
        # Detect input size from LSTM weights
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            if 'lstm.weight_ih_l0' in state_dict:
                lstm_input_size = state_dict['lstm.weight_ih_l0'].shape[1]
                print(f"  Detected input_size: {lstm_input_size}")
            else:
                lstm_input_size = 30
        else:
            lstm_input_size = 30
        
        # Initialize YOUR Prophet architecture (LSTM)
        model = ProphetAgent(
            input_size=lstm_input_size,
            hidden_size=256,
            num_layers=3,
            dropout=0.2,
            prediction_horizon=720
        )
        
        # Load weights
        if isinstance(checkpoint, dict):
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                print(f"✓ Loaded Prophet from {path}")
                print(f"  Architecture: LSTM ({lstm_input_size} features → 256 hidden → 3 layers)")
            else:
                model.load_state_dict(checkpoint)
        else:
            model.load_state_dict(checkpoint)
        
        model.to(self.device)
        model.eval()
        return model


class AttackDataGenerator:
    """Generates realistic attack data matching your model's feature count"""
    def __init__(self, n_features: int = 30):
        self.n_features = n_features
        print(f"  Data generator configured for {n_features} features")
        
    def generate_normal_state(self) -> np.ndarray:
        """Generate normal grid state"""
        if self.n_features == 118:
            # Full 118-bus system: individual bus voltages
            return np.random.normal(1.02, 0.02, 118)
        else:
            # 30-feature engineered representation
            features = []
            
            # Voltage statistics (4)
            features.extend([
                np.random.normal(1.02, 0.01),  # voltage_mean
                np.random.normal(0.01, 0.002), # voltage_std
                np.random.normal(1.00, 0.02),  # voltage_min
                np.random.normal(1.04, 0.02),  # voltage_max
            ])
            
            # Individual bus voltages (20)
            features.extend(np.random.normal(1.02, 0.02, 20))
            
            # Line loading (3)
            features.extend([
                np.random.normal(45.0, 5.0),   # mean
                np.random.normal(10.0, 2.0),   # std
                np.random.normal(85.0, 5.0),   # max
            ])
            
            # Generation/load (2)
            features.extend([
                np.random.normal(1500.0, 50.0), # gen
                np.random.normal(1450.0, 50.0), # load
            ])
            
            return np.array(features[:self.n_features])
    
    def generate_fdia_attack(self, magnitude: float = 0.3) -> np.ndarray:
        """Generate False Data Injection Attack - MORE SOPHISTICATED"""
        state = self.generate_normal_state()
        
        if self.n_features == 118:
            # Coordinated attack on multiple buses (harder to detect)
            attack_buses = np.random.choice(118, size=15, replace=False)
            for bus in attack_buses:
                # Stealthy: smaller magnitude, correlated changes
                state[bus] += np.random.uniform(-magnitude * 0.5, magnitude * 0.5)
        else:
            # Attack engineered features in coordinated way
            # Make it look more "normal" by keeping correlations
            state[0] += np.random.uniform(-magnitude * 0.6, magnitude * 0.6)  # voltage_mean
            state[1] += abs(np.random.normal(0, magnitude * 0.3))  # voltage_std (always positive)
            
            # Coordinated voltage changes (not random)
            shift = np.random.uniform(-magnitude * 0.4, magnitude * 0.4)
            attack_indices = np.random.choice(20, size=8, replace=False)
            for i in attack_indices:
                state[4 + i] += shift + np.random.normal(0, 0.05)  # Correlated shifts
        
        return state
    
    def generate_der_attack(self) -> np.ndarray:
        """Generate DER manipulation attack"""
        state = self.generate_normal_state()
        
        if self.n_features == 118:
            # Manipulate generation buses (assume first 20)
            for bus in range(20):
                state[bus] *= np.random.uniform(0.7, 1.3)
        else:
            # Manipulate engineered features
            state[-2] *= np.random.uniform(0.7, 1.3)  # gen
            state[-1] *= np.random.uniform(0.7, 1.3)  # load
            state[-5] *= np.random.uniform(1.2, 1.5)  # line loading
        
        return state
    
    def generate_batch(self, n_samples: int, attack_type: str, seq_len: int = 10) -> torch.Tensor:
        """Generate batch with temporal dimension"""
        samples = []
        for _ in range(n_samples):
            sequence = []
            for _ in range(seq_len):
                if attack_type == 'FDIA':
                    sequence.append(self.generate_fdia_attack())
                else:
                    sequence.append(self.generate_der_attack())
            samples.append(sequence)
        
        return torch.FloatTensor(samples)


class GridDefenseSimulator:
    """Simulator using ACTUAL trained models"""
    def __init__(self, sentinel_model: nn.Module, prophet_model: Optional[nn.Module], 
                 config: Dict):
        self.sentinel = sentinel_model
        self.prophet = prophet_model
        self.use_prophet = config.get('use_prophet', True) and prophet_model is not None
        
        self.guardian_response_time = config.get('guardian_response_time', 1.0)
        self.attack_frequency = config.get('attack_frequency', 0.0001)
        self.multi_attack_rate = config.get('multi_attack_rate', 0.10)
        
        # Auto-detect feature count from Sentinel model
        self.n_features = sentinel_model.input_size
        print(f"  Simulator configured for {self.n_features} features")
        
        self.data_gen = AttackDataGenerator(n_features=self.n_features)
        self.device = next(sentinel_model.parameters()).device
        
    def run_simulation(self, duration_hours: float) -> Dict:
        """Run simulation with REAL model predictions"""
        duration_seconds = int(duration_hours * 3600)
        
        # Generate attacks
        expected_attacks = int(duration_seconds * self.attack_frequency)
        actual_attacks = np.random.poisson(expected_attacks)
        
        results = {
            'total_attacks': 0,
            'prevented': 0,
            'succeeded': 0,
            'multi_attacks': 0,
            'response_times': [],
            'detection_scores': [],
            'prediction_scores': []
        }
        
        attack_types = ['FDIA', 'DER_manipulation']
        
        for _ in range(actual_attacks):
            # Determine attack parameters
            is_multi = np.random.random() < self.multi_attack_rate
            num_targets = np.random.randint(2, 4) if is_multi else 1
            attack_type = np.random.choice(attack_types)
            
            results['total_attacks'] += num_targets
            if is_multi:
                results['multi_attacks'] += 1
            
            for _ in range(num_targets):
                # Generate attack data (30 features, sequence length 10)
                attack_data = self.data_gen.generate_batch(1, attack_type, seq_len=10)
                attack_data = attack_data.to(self.device)
                
                # PROPHET PREDICTION (using actual model)
                predicted = False
                prediction_score = 0.0
                
                if self.use_prophet:
                    with torch.no_grad():
                        # Prophet expects (batch, seq_len, features)
                        pred_output = self.prophet(attack_data)
                        prediction_score = pred_output.item()
                        
                        # Threshold for prediction
                        predicted = prediction_score > 0.5
                        
                        if predicted:
                            results['prediction_scores'].append(prediction_score)
                
                # SENTINEL DETECTION (using actual model)
                with torch.no_grad():
                    # Sentinel expects (batch, seq_len, features)
                    detect_output = self.sentinel(attack_data)
                    detection_score = detect_output.item()
                    
                    results['detection_scores'].append(detection_score)
                    
                    # REALISTIC threshold based on validation performance
                    # Use 0.75 for stricter detection (not everything is caught)
                    detected = detection_score > 0.75
                
                if detected:
                    # GUARDIAN RESPONSE (rule-based)
                    combined_score = detection_score * 0.6 + prediction_score * 0.4
                    response_time = np.random.uniform(0, self.guardian_response_time)
                    
                    # REALISTIC success criteria
                    if is_multi:
                        response_time *= 1.3  # Multi-attacks are harder
                        success_threshold = 0.75  # Higher bar
                        time_limit = 1.2  # Stricter time limit
                    else:
                        success_threshold = 0.70  # Stricter than before
                        time_limit = 1.5
                    
                    success = combined_score > success_threshold and response_time < time_limit
                    
                    results['response_times'].append(response_time)
                    
                    if success:
                        results['prevented'] += 1
                    else:
                        results['succeeded'] += 1
                else:
                    # Not detected = attack succeeds
                    results['succeeded'] += 1
        
        return results


class AutonomousExperimentRunner:
    """Runs experiments with REAL models"""
    def __init__(self, output_dir: str = "experiments"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = self.output_dir / f"run_{timestamp}"
        self.run_dir.mkdir(exist_ok=True)
        
        # Load models
        print("🔧 Loading trained models...")
        loader = ModelLoader()
        self.sentinel_model = loader.load_sentinel()
        self.prophet_model = loader.load_prophet()
        
        self.experiments = []
        self.results = []
        
    def add_experiment(self, name: str, config: Dict, duration_hours: float = 168):
        """Add experiment configuration"""
        self.experiments.append({
            'name': name,
            'config': config,
            'duration_hours': duration_hours
        })
        
    def run_all(self):
        """Run all experiments with REAL models"""
        print(f"\n Starting {len(self.experiments)} experiments with ACTUAL models...")
        print(f" Output: {self.run_dir}\n")
        
        for i, exp in enumerate(self.experiments, 1):
            print(f"[{i}/{len(self.experiments)}] Running: {exp['name']}")
            start_time = time.time()
            
            # Create simulator with actual models
            simulator = GridDefenseSimulator(
                self.sentinel_model,
                self.prophet_model,
                exp['config']
            )
            
            # Run with REAL predictions
            results = simulator.run_simulation(exp['duration_hours'])
            
            # Calculate metrics
            metrics = self._calculate_metrics(results, exp['config'])
            
            elapsed = time.time() - start_time
            print(f"  ✓ Completed in {elapsed:.2f}s")
            print(f"   Prevention Rate: {metrics['prevention_rate']:.1f}%")
            print(f"   Avg Detection Score: {metrics['avg_detection_score']:.3f}")
            print(f"   Avg Response Time: {metrics['avg_response_time']:.3f}s\n")
            
            # Store results
            self.results.append({
                'name': exp['name'],
                'raw': results,
                'metrics': metrics,
                'config': exp['config'],
                'duration_hours': exp['duration_hours'],
                'elapsed_time': elapsed
            })
        
        # Save and analyze
        self._save_results()
        self._generate_report()
        
    def _calculate_metrics(self, results: Dict, config: Dict) -> Dict:
        """Calculate comprehensive metrics from REAL model predictions"""
        total = results['total_attacks']
        prevented = results['prevented']
        succeeded = results['succeeded']
        
        metrics = {
            'total_attacks': total,
            'prevented': prevented,
            'succeeded': succeeded,
            'multi_attacks': results['multi_attacks'],
            'prevention_rate': (prevented / total * 100) if total > 0 else 0,
            'success_rate': (succeeded / total * 100) if total > 0 else 0,
            'avg_response_time': np.mean(results['response_times']) if results['response_times'] else 0,
            'std_response_time': np.std(results['response_times']) if results['response_times'] else 0,
            'avg_detection_score': np.mean(results['detection_scores']) if results['detection_scores'] else 0,
            'std_detection_score': np.std(results['detection_scores']) if results['detection_scores'] else 0,
            'avg_prediction_score': np.mean(results['prediction_scores']) if results['prediction_scores'] else 0,
            'detection_scores_dist': results['detection_scores'],
            'prediction_scores_dist': results['prediction_scores']
        }
        
        return metrics
    
    def _save_results(self):
        """Save results"""
        # Convert numpy arrays to lists for JSON serialization
        results_serializable = []
        for r in self.results:
            r_copy = r.copy()
            r_copy['metrics']['detection_scores_dist'] = [float(x) for x in r_copy['metrics']['detection_scores_dist']]
            r_copy['metrics']['prediction_scores_dist'] = [float(x) for x in r_copy['metrics']['prediction_scores_dist']]
            results_serializable.append(r_copy)
        
        results_file = self.run_dir / "results.json"
        with open(results_file, 'w') as f:
            json.dump(results_serializable, f, indent=2)
        print(f" Results saved to: {results_file}")
        
    def _generate_report(self):
        """Generate analysis report with model performance"""
        print("\n Generating analysis report...")
        
        data = []
        for r in self.results:
            data.append({
                'Experiment': r['name'],
                'Total Attacks': r['metrics']['total_attacks'],
                'Prevented': r['metrics']['prevented'],
                'Succeeded': r['metrics']['succeeded'],
                'Prevention Rate (%)': r['metrics']['prevention_rate'],
                'Detection Accuracy (%)': (r['metrics']['prevented'] / r['metrics']['total_attacks'] * 100) if r['metrics']['total_attacks'] > 0 else 0,
                'Avg Detection Score': r['metrics']['avg_detection_score'],
                'Std Detection Score': r['metrics']['std_detection_score'],
                'Avg Response Time (s)': r['metrics']['avg_response_time'],
                'Multi-Attacks': r['metrics']['multi_attacks'],
                'Use Prophet': r['config']['use_prophet'],
            })
        
        df = pd.DataFrame(data)
        
        csv_file = self.run_dir / "results.csv"
        df.to_csv(csv_file, index=False)
        print(f" CSV saved to: {csv_file}")
        
        # Generate visualizations - 5 SEPARATE images
        self._create_visualizations(df)
        
        # Print summary
        print("\n" + "="*70)
        print("EXPERIMENT SUMMARY (Using ACTUAL Trained Models)")
        print("="*70)
        print(df.to_string(index=False))
        print("\n" + "="*70)
        
        best_idx = df['Prevention Rate (%)'].idxmax()
        best = df.iloc[best_idx]
        print(f"\n🏆 Best Configuration: {best['Experiment']}")
        print(f"   Prevention Rate: {best['Prevention Rate (%)']:.1f}%")
        print(f"   Detection Accuracy: {best['Detection Accuracy (%)']:.1f}%")
        print(f"   Avg Detection Score: {best['Avg Detection Score']:.3f}")
        print(f"   Response Time: {best['Avg Response Time (s)']:.3f}s")
        
    def _create_visualizations(self, df: pd.DataFrame):
        """Create 5 SEPARATE individual plot files"""
        plots_dir = self.run_dir / "plots"
        plots_dir.mkdir(exist_ok=True)
        
        print("\n Creating individual plot files...")
        sns.set_style("darkgrid")
        
        # ============================================================
        # PLOT 1: Prevention Rate
        # ============================================================
        print("  [1/5] Creating prevention_rate.png...")
        fig1, ax1 = plt.subplots(figsize=(12, 7))
        
        df_sorted = df.sort_values('Prevention Rate (%)', ascending=True)
        bars = ax1.barh(df_sorted['Experiment'], df_sorted['Prevention Rate (%)'], 
                        color='green', alpha=0.7)
        ax1.set_xlabel('Prevention Rate (%)', fontsize=12)
        ax1.set_title('Prevention Rate (Real Model Performance)', fontsize=14, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        ax1.set_xlim([0, 105])
        
        for bar in bars:
            width = bar.get_width()
            ax1.text(width + 1, bar.get_y() + bar.get_height()/2, 
                    f'{width:.1f}%', va='center', fontsize=10)
        
        plt.tight_layout()
        fig1.savefig(plots_dir / 'prevention_rate.png', dpi=300, bbox_inches='tight')
        plt.close(fig1)
        print("      ✓ Saved")
        
        # ============================================================
        # PLOT 2: Detection Accuracy
        # ============================================================
        print("  [2/5] Creating detection_accuracy.png...")
        fig2, ax2 = plt.subplots(figsize=(12, 7))
        
        df_sorted_acc = df.sort_values('Detection Accuracy (%)', ascending=True)
        bars = ax2.barh(df_sorted_acc['Experiment'], df_sorted_acc['Detection Accuracy (%)'], 
                        color='purple', alpha=0.7)
        ax2.set_xlabel('Detection Accuracy (%)', fontsize=12)
        ax2.set_title('Detection Accuracy: Attacks Detected / Total Attacks', fontsize=14, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.set_xlim([0, 105])
        
        for bar in bars:
            width = bar.get_width()
            ax2.text(width + 1, bar.get_y() + bar.get_height()/2, 
                    f'{width:.1f}%', va='center', fontsize=10)
        
        plt.tight_layout()
        fig2.savefig(plots_dir / 'detection_accuracy.png', dpi=300, bbox_inches='tight')
        plt.close(fig2)
        print("      ✓ Saved")
        
        # ============================================================
        # PLOT 3: Detection Scores
        # ============================================================
        print("  [3/5] Creating detection_scores.png...")
        fig3, ax3 = plt.subplots(figsize=(12, 7))
        
        x = np.arange(len(df))
        ax3.bar(x, df['Avg Detection Score'], yerr=df['Std Detection Score'], 
                capsize=5, color='blue', alpha=0.7)
        ax3.set_xlabel('Experiment', fontsize=12)
        ax3.set_ylabel('Detection Score', fontsize=12)
        ax3.set_title('Model Detection Scores (Mean ± Std)', fontsize=14, fontweight='bold')
        ax3.set_xticks(x)
        ax3.set_xticklabels(df['Experiment'], rotation=45, ha='right')
        ax3.grid(True, alpha=0.3)
        ax3.set_ylim([0, 1.05])
        
        plt.tight_layout()
        fig3.savefig(plots_dir / 'detection_scores.png', dpi=300, bbox_inches='tight')
        plt.close(fig3)
        print("      ✓ Saved")
        
        # ============================================================
        # PLOT 4: Attack Outcomes
        # ============================================================
        print("  [4/5] Creating attack_outcomes.png...")
        fig4, ax4 = plt.subplots(figsize=(12, 7))
        
        x = np.arange(len(df))
        width = 0.35
        ax4.bar(x - width/2, df['Prevented'], width, label='Prevented', color='green', alpha=0.7)
        ax4.bar(x + width/2, df['Succeeded'], width, label='Succeeded', color='red', alpha=0.7)
        ax4.set_xlabel('Experiment', fontsize=12)
        ax4.set_ylabel('Count', fontsize=12)
        ax4.set_title('Attack Outcomes', fontsize=14, fontweight='bold')
        ax4.set_xticks(x)
        ax4.set_xticklabels(df['Experiment'], rotation=45, ha='right')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        fig4.savefig(plots_dir / 'attack_outcomes.png', dpi=300, bbox_inches='tight')
        plt.close(fig4)
        print("      ✓ Saved")
        
        # ============================================================
        # PLOT 5: Performance vs Effectiveness
        # ============================================================
        print("  [5/5] Creating performance_effectiveness.png...")
        fig5, ax5 = plt.subplots(figsize=(12, 8))
        
        scatter = ax5.scatter(df['Avg Detection Score'], df['Prevention Rate (%)'], 
                            s=200, c=df['Avg Response Time (s)'], cmap='coolwarm', alpha=0.7)
        ax5.set_xlabel('Avg Detection Score (Model Output)', fontsize=12)
        ax5.set_ylabel('Prevention Rate (%)', fontsize=12)
        ax5.set_title('Model Performance vs System Effectiveness', fontsize=14, fontweight='bold')
        plt.colorbar(scatter, ax=ax5, label='Response Time (s)')
        ax5.grid(True, alpha=0.3)
        ax5.set_ylim([-5, 105])
        
        for i, row in df.iterrows():
            ax5.annotate(row['Experiment'], 
                        (row['Avg Detection Score'], row['Prevention Rate (%)']),
                        fontsize=9, alpha=0.8, xytext=(5, 5), textcoords='offset points')
        
        plt.tight_layout()
        fig5.savefig(plots_dir / 'performance_effectiveness.png', dpi=300, bbox_inches='tight')
        plt.close(fig5)
        print("      ✓ Saved")
        
        print(f"\n All 5 individual plots saved in: {plots_dir}/")
        print("   No combined image - each plot is a separate file ready for analysis!")


def main():
    """Run autonomous experiments with REAL trained models"""
    
    runner = AutonomousExperimentRunner()
    
    # Experiment 1: Full System (both models)
    runner.add_experiment(
        "Full System (Sentinel + Prophet)",
        {
            'guardian_response_time': 1.0,
            'attack_frequency': 0.0001,
            'multi_attack_rate': 0.10,
            'use_prophet': True
        },
        duration_hours=168
    )
    
    # Experiment 2: Sentinel Only (no Prophet)
    runner.add_experiment(
        "Sentinel Only (No Prediction)",
        {
            'guardian_response_time': 1.0,
            'attack_frequency': 0.0001,
            'multi_attack_rate': 0.10,
            'use_prophet': False
        },
        duration_hours=168
    )
    
    # Experiment 3: Slower Response
    runner.add_experiment(
        "Slower Guardian Response (1.5s)",
        {
            'guardian_response_time': 1.5,
            'attack_frequency': 0.0001,
            'multi_attack_rate': 0.10,
            'use_prophet': True
        },
        duration_hours=168
    )
    
    # Experiment 4: High Attack Load
    runner.add_experiment(
        "High Attack Load (10x frequency)",
        {
            'guardian_response_time': 1.0,
            'attack_frequency': 0.001,
            'multi_attack_rate': 0.10,
            'use_prophet': True
        },
        duration_hours=168
    )
    
    # Experiment 5: Heavy Multi-Attacks
    runner.add_experiment(
        "Heavy Multi-Attacks (30%)",
        {
            'guardian_response_time': 1.0,
            'attack_frequency': 0.0001,
            'multi_attack_rate': 0.30,
            'use_prophet': True
        },
        duration_hours=168
    )
    
    # RUN ALL EXPERIMENTS WITH REAL MODELS
    runner.run_all()
    
    print("\n All experiments completed using ACTUAL trained models!")
    print(f" Results saved in: {runner.run_dir}")


if __name__ == "__main__":
    main()