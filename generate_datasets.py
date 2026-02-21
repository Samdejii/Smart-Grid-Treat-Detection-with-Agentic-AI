"""
Data Generator for Smart Grid Threat Detection
Generates training datasets with normal operation and attack scenarios
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random
import os
import json
from digital_twin import SmartGridDigitalTwin

class DatasetGenerator:
    """
    Generates training datasets for AI agents
    Creates baseline (normal) and attacked (with threats) datasets
    """
    
    def __init__(self, grid_mode='ieee_118', time_resolution=10):
        """
        Initialize dataset generator
        
        Args:
            grid_mode: 'nyc_15' or 'ieee_118'
            time_resolution: Seconds between samples (default: 10)
        """
        self.grid_mode = grid_mode
        self.time_resolution = time_resolution
        self.twin = SmartGridDigitalTwin(mode=grid_mode)
        
        # Create output directory
        os.makedirs('data', exist_ok=True)
        
        print(f"✅ Dataset Generator initialized")
        print(f"   Grid: {grid_mode}")
        print(f"   Time resolution: {time_resolution} seconds")
    
    def generate_baseline(self, days=7):
        """
        Generate baseline dataset (normal operation, no attacks)
        
        Args:
            days: Number of days to simulate (7 or 30)
                  7 days = ~60,480 samples (at 10-sec resolution)
                  30 days = ~259,200 samples
        """
        print(f"\n{'='*60}")
        print(f"GENERATING BASELINE DATASET ({days} DAYS)")
        print(f"{'='*60}")
        
        total_seconds = days * 86400
        total_samples = total_seconds // self.time_resolution
        
        print(f"Total samples: {total_samples:,}")
        print(f"Estimated time: {total_samples // 1000} - {total_samples // 500} minutes")
        print(f"Starting generation...")
        
        results = []
        start_time = datetime.now()
        
        for sample_idx in range(total_samples):
            timestep = sample_idx * self.time_resolution
            
            # Run simulation
            state = self.twin.run_simulation(timestep)
            
            # Extract features for ML
            features = self._extract_features(state, timestep)
            features['label'] = 0  # No attack
            features['attack_type'] = 'none'
            
            results.append(features)
            
            # Progress update every 1000 samples
            if (sample_idx + 1) % 1000 == 0:
                elapsed = (datetime.now() - start_time).total_seconds()
                rate = (sample_idx + 1) / elapsed
                remaining = (total_samples - sample_idx - 1) / rate
                print(f"  Progress: {sample_idx+1:,}/{total_samples:,} ({(sample_idx+1)/total_samples*100:.1f}%) - "
                      f"ETA: {remaining/60:.1f} min")
        
        # Save to CSV
        df = pd.DataFrame(results)
        filename = f'data/baseline_{days}days.csv'
        df.to_csv(filename, index=False)
        
        elapsed_time = (datetime.now() - start_time).total_seconds()
        print(f"\n Baseline dataset generated!")
        print(f"   File: {filename}")
        print(f"   Samples: {len(df):,}")
        print(f"   Time taken: {elapsed_time/60:.1f} minutes")
        print(f"   File size: {os.path.getsize(filename) / (1024*1024):.1f} MB")
        
        return df
    
    def generate_attacked_fdia(self, days=7, num_attacks=50):
        """
        Generate dataset with FDIA (False Data Injection Attacks)
        
        Args:
            days: Number of days to simulate (7 or 30)
            num_attacks: Number of attacks to inject
                        7 days: 50-80 attacks recommended
                        30 days: 200-300 attacks recommended
        """
        print(f"\n{'='*60}")
        print(f"GENERATING FDIA ATTACK DATASET ({days} DAYS)")
        print(f"{'='*60}")
        
        total_seconds = days * 86400
        total_samples = total_seconds // self.time_resolution
        
        # Select random attack times (spread throughout simulation)
        attack_timesteps = sorted(random.sample(range(total_samples), num_attacks))
        attack_durations = [random.randint(30, 300) // self.time_resolution for _ in range(num_attacks)]  # 30s-5min
        
        # Select target buses (high-load buses in IEEE 118)
        # For IEEE 118: buses with significant loads
        if self.grid_mode == 'ieee_118':
            target_buses = [10, 25, 49, 54, 59, 77, 80, 92, 100, 110]  # High-load buses
        else:
            target_buses = [5, 6, 7, 8, 9]  # NYC grid critical buses
        
        print(f"Total samples: {total_samples:,}")
        print(f"Attacks: {num_attacks}")
        print(f"Target buses: {target_buses}")
        print(f"Starting generation...")
        
        results = []
        attack_log = []
        start_time = datetime.now()
        current_attack_idx = 0
        active_attack = None
        
        for sample_idx in range(total_samples):
            timestep = sample_idx * self.time_resolution
            
            # Check if we should start a new attack
            if current_attack_idx < len(attack_timesteps) and sample_idx == attack_timesteps[current_attack_idx]:
                target_bus = random.choice(target_buses)
                corruption_level = random.uniform(0.10, 0.25)  # 10-25% corruption
                duration = attack_durations[current_attack_idx]
                
                self.twin.inject_fdia_attack(target_bus, corruption_level, duration)
                
                active_attack = {
                    'start_sample': sample_idx,
                    'end_sample': sample_idx + duration,
                    'target_bus': target_bus,
                    'corruption_level': corruption_level,
                    'type': 'FDIA'
                }
                attack_log.append(active_attack)
                current_attack_idx += 1
                
                print(f"  💥 Attack {current_attack_idx}/{num_attacks}: Bus {target_bus}, "
                      f"Corruption {corruption_level:.2f}, Duration {duration*self.time_resolution}s")
            
            # Run simulation
            state = self.twin.run_simulation(timestep)
            
            # Check if currently under attack
            is_attacked = active_attack and sample_idx <= active_attack['end_sample']
            
            # Clear attack if duration expired
            if active_attack and sample_idx > active_attack['end_sample']:
                self.twin.clear_attacks()
                active_attack = None
            
            # Extract features
            features = self._extract_features(state, timestep)
            features['label'] = 1 if is_attacked else 0
            features['attack_type'] = 'FDIA' if is_attacked else 'none'
            
            results.append(features)
            
            # Progress update
            if (sample_idx + 1) % 1000 == 0:
                elapsed = (datetime.now() - start_time).total_seconds()
                rate = (sample_idx + 1) / elapsed
                remaining = (total_samples - sample_idx - 1) / rate
                print(f"  Progress: {sample_idx+1:,}/{total_samples:,} ({(sample_idx+1)/total_samples*100:.1f}%) - "
                      f"ETA: {remaining/60:.1f} min")
        
        # Save to CSV
        df = pd.DataFrame(results)
        filename = f'data/attacked_fdia_{days}days.csv'
        df.to_csv(filename, index=False)
        
        # Save attack log
        with open(f'data/attack_log_fdia_{days}days.json', 'w') as f:
            json.dump(attack_log, f, indent=2)
        
        elapsed_time = (datetime.now() - start_time).total_seconds()
        attack_ratio = df['label'].sum() / len(df) * 100
        
        print(f"\n FDIA dataset generated!")
        print(f"   File: {filename}")
        print(f"   Samples: {len(df):,}")
        print(f"   Attacks: {num_attacks}")
        print(f"   Attack ratio: {attack_ratio:.2f}%")
        print(f"   Time taken: {elapsed_time/60:.1f} minutes")
        print(f"   File size: {os.path.getsize(filename) / (1024*1024):.1f} MB")
        
        return df
    
    def generate_attacked_der(self, days=7, num_attacks=40):
        """
        Generate dataset with DER manipulation attacks
        
        Args:
            days: Number of days to simulate (7 or 30)
            num_attacks: Number of attacks to inject
                        7 days: 30-50 attacks recommended
                        30 days: 120-200 attacks recommended
        """
        print(f"\n{'='*60}")
        print(f"GENERATING DER ATTACK DATASET ({days} DAYS)")
        print(f"{'='*60}")
        
        total_seconds = days * 86400
        total_samples = total_seconds // self.time_resolution
        
        # Select random attack times
        attack_timesteps = sorted(random.sample(range(total_samples), num_attacks))
        attack_durations = [random.randint(60, 600) // self.time_resolution for _ in range(num_attacks)]  # 1-10min
        
        # For IEEE 118: target generator buses
        # For simplicity, we'll manipulate generation at key buses
        if self.grid_mode == 'ieee_118':
            target_gens = list(range(min(10, len(self.twin.net.gen))))  # First 10 generators
        else:
            target_gens = [0, 1, 2]  # NYC grid generators
        
        print(f"Total samples: {total_samples:,}")
        print(f"Attacks: {num_attacks}")
        print(f"Target generators: {len(target_gens)}")
        print(f"Starting generation...")
        
        results = []
        attack_log = []
        start_time = datetime.now()
        current_attack_idx = 0
        active_attack = None
        
        for sample_idx in range(total_samples):
            timestep = sample_idx * self.time_resolution
            
            # Check if we should start a new attack
            if current_attack_idx < len(attack_timesteps) and sample_idx == attack_timesteps[current_attack_idx]:
                if len(target_gens) > 0:
                    target_gen = random.choice(target_gens)
                    # Manipulate generation (reduce or increase by 20-50%)
                    manipulation_factor = random.uniform(0.5, 1.5)
                    duration = attack_durations[current_attack_idx]
                    
                    # Store original value
                    original_value = self.twin.net.gen.at[target_gen, 'p_mw'] if target_gen < len(self.twin.net.gen) else 0
                    malicious_setpoint = original_value * manipulation_factor
                    
                    # Note: inject_der_attack expects sgen index, but we're using gen
                    # For IEEE 118, we'll directly manipulate gen values
                    if target_gen < len(self.twin.net.gen):
                        self.twin.net.gen.at[target_gen, 'p_mw'] = malicious_setpoint
                    
                    active_attack = {
                        'start_sample': sample_idx,
                        'end_sample': sample_idx + duration,
                        'target_gen': target_gen,
                        'original_value': original_value,
                        'malicious_setpoint': malicious_setpoint,
                        'type': 'DER_manipulation'
                    }
                    attack_log.append(active_attack)
                    current_attack_idx += 1
                    
                    print(f"  💥 Attack {current_attack_idx}/{num_attacks}: Gen {target_gen}, "
                          f"{malicious_setpoint:.1f}MW, Duration {duration*self.time_resolution}s")
            
            # Run simulation
            state = self.twin.run_simulation(timestep)
            
            # Check if currently under attack
            is_attacked = active_attack and sample_idx <= active_attack['end_sample']
            
            # Restore original value if attack expired
            if active_attack and sample_idx > active_attack['end_sample']:
                if active_attack['target_gen'] < len(self.twin.net.gen):
                    self.twin.net.gen.at[active_attack['target_gen'], 'p_mw'] = active_attack['original_value']
                active_attack = None
            
            # Extract features
            features = self._extract_features(state, timestep)
            features['label'] = 1 if is_attacked else 0
            features['attack_type'] = 'DER_manipulation' if is_attacked else 'none'
            
            results.append(features)
            
            # Progress update
            if (sample_idx + 1) % 1000 == 0:
                elapsed = (datetime.now() - start_time).total_seconds()
                rate = (sample_idx + 1) / elapsed
                remaining = (total_samples - sample_idx - 1) / rate
                print(f"  Progress: {sample_idx+1:,}/{total_samples:,} ({(sample_idx+1)/total_samples*100:.1f}%) - "
                      f"ETA: {remaining/60:.1f} min")
        
        # Save to CSV
        df = pd.DataFrame(results)
        filename = f'data/attacked_der_{days}days.csv'
        df.to_csv(filename, index=False)
        
        # Save attack log
        with open(f'data/attack_log_der_{days}days.json', 'w') as f:
            json.dump(attack_log, f, indent=2)
        
        elapsed_time = (datetime.now() - start_time).total_seconds()
        attack_ratio = df['label'].sum() / len(df) * 100
        
        print(f"\n DER attack dataset generated!")
        print(f"   File: {filename}")
        print(f"   Samples: {len(df):,}")
        print(f"   Attacks: {num_attacks}")
        print(f"   Attack ratio: {attack_ratio:.2f}%")
        print(f"   Time taken: {elapsed_time/60:.1f} minutes")
        print(f"   File size: {os.path.getsize(filename) / (1024*1024):.1f} MB")
        
        return df
    
    def _extract_features(self, state, timestep):
        """
        Extract ML features from grid state
        
        Returns dict of features for training
        """
        features = {
            'timestep': timestep,
            'hour': (timestep // 3600) % 24,
            'day': timestep // 86400,
            'converged': int(state['converged'])
        }
        
        # Bus voltages (key features)
        if 'bus_voltages' in state:
            voltages = state['bus_voltages']
            features['voltage_mean'] = np.mean(voltages)
            features['voltage_std'] = np.std(voltages)
            features['voltage_min'] = np.min(voltages)
            features['voltage_max'] = np.max(voltages)
            
            # Individual bus voltages (up to first 20 buses for manageable feature count)
            for i, v in enumerate(voltages[:20]):
                features[f'bus_{i}_voltage'] = v
        
        # Power flows
        if 'line_loading' in state:
            loading = state['line_loading']
            features['line_loading_mean'] = np.mean(loading)
            features['line_loading_std'] = np.std(loading)
            features['line_loading_max'] = np.max(loading)
        
        # Generation
        if 'gen_p_mw' in state:
            features['total_gen_mw'] = sum(state['gen_p_mw'])
        
        # Loads
        if 'load_p_mw' in state:
            features['total_load_mw'] = sum(state['load_p_mw'])
        
        return features
    
    def generate_all(self, days=7):
        """
        Generate all datasets (baseline + both attack types)
        
        Args:
            days: Number of days (7 or 30)
        """
        print(f"\n{'='*60}")
        print(f"GENERATING ALL DATASETS ({days} DAYS)")
        print(f"{'='*60}\n")
        
        total_start = datetime.now()
        
        # Baseline
        df_baseline = self.generate_baseline(days=days)
        
        # FDIA attacks
        # Scale attack count with days
        fdia_attacks = 50 if days == 7 else 200
        df_fdia = self.generate_attacked_fdia(days=days, num_attacks=fdia_attacks)
        
        # DER attacks
        der_attacks = 40 if days == 7 else 150
        df_der = self.generate_attacked_der(days=days, num_attacks=der_attacks)
        
        total_time = (datetime.now() - total_start).total_seconds()
        
        print(f"\n{'='*60}")
        print(f" ALL DATASETS GENERATED!")
        print(f"{'='*60}")
        print(f"Total time: {total_time/60:.1f} minutes ({total_time/3600:.2f} hours)")
        print(f"\nGenerated files:")
        print(f"  1. data/baseline_{days}days.csv")
        print(f"  2. data/attacked_fdia_{days}days.csv")
        print(f"  3. data/attacked_der_{days}days.csv")
        print(f"  4. data/attack_log_fdia_{days}days.json")
        print(f"  5. data/attack_log_der_{days}days.json")
        print(f"\nNext step: Build AI agents and train on this data!")


# Main execution
if __name__ == "__main__":
    print(" Smart Grid Dataset Generator")
    print("="*60)
    
    # Configuration
    DAYS = 7  # CHANGE THIS TO 30 FOR PUBLICATION DATASETS
    # For development/testing: Use 7 days (faster, ~1-2 hours generation)
    # For publication: Use 30 days (more data, ~4-6 hours generation)
    
    GRID_MODE = 'ieee_118'  # Use IEEE 118-bus (proven to work)
    TIME_RESOLUTION = 10     # Sample every 10 seconds
    
    print(f"Configuration:")
    print(f"  Days: {DAYS}")
    print(f"  Grid: {GRID_MODE}")
    print(f"  Resolution: {TIME_RESOLUTION}s")
    print()
    
    # Create generator
    generator = DatasetGenerator(grid_mode=GRID_MODE, time_resolution=TIME_RESOLUTION)
    
    # Generate all datasets
    generator.generate_all(days=DAYS)
    
    print("\n Dataset generation complete!")
    print("Ready to build AI agents and training pipeline.")



#===========================================================================================================================#


