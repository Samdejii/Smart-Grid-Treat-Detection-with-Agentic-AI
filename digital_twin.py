"""
Digital Twin for Smart Grid Threat Detection
Supports both 15-node NYC custom grid and IEEE 123-bus standard benchmark
"""

import pandapower as pp
import pandapower.networks as pn
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import json

class SmartGridDigitalTwin:
    """
    Digital Twin simulator for smart grid operations
    Supports two modes:
    - 'nyc_15': 15-node NYC smart grid with named locations
    - 'ieee_118': IEEE 118-bus standard benchmark system
    """
    
    def __init__(self, mode='nyc_15', base_time=None):
        """
        Initialize digital twin
        
        Args:
            mode: 'nyc_15' or 'ieee_118'
            base_time: Starting datetime (defaults to now)
        """
        self.mode = mode
        self.base_time = base_time or datetime.now()
        self.current_timestep = 0
        
        # Attack state tracking
        self.active_attacks = []
        self.attack_history = []
        
        # Create the grid
        if mode == 'nyc_15':
            self.net = self._create_nyc_15_node()
            print(" Created 15-node NYC smart grid")
        elif mode == 'ieee_118':
            self.net = self._create_ieee_123_bus()
        else:
            raise ValueError(f"Unknown mode: {mode}")
        
        # Store original values for attack restoration
        self._store_baseline_state()
        
    def _create_nyc_15_node(self):
        """Create custom 15-node NYC smart grid with named locations"""
        net = pp.create_empty_network(name="NYC_Smart_Grid")
        
        # Simpler, guaranteed-to-work topology
        # All buses at same voltage level initially
        
        # Main transmission buses (110kV)
        bus0 = pp.create_bus(net, vn_kv=110, name="External_Grid_Connection", type="b")
        bus1 = pp.create_bus(net, vn_kv=110, name="Transmission_Hub_Manhattan", type="b")
        bus2 = pp.create_bus(net, vn_kv=110, name="Transmission_Hub_Brooklyn", type="b")
        
        # Generation buses (110kV)
        bus3 = pp.create_bus(net, vn_kv=110, name="Solar_Farm_Long_Island", type="b")
        bus4 = pp.create_bus(net, vn_kv=110, name="Wind_Farm_Offshore_Atlantic", type="b")
        
        # Distribution buses (20kV)
        bus5 = pp.create_bus(net, vn_kv=20, name="Hospital_District_Mount_Sinai", type="b")
        bus6 = pp.create_bus(net, vn_kv=20, name="Financial_District_Wall_Street", type="b")
        bus7 = pp.create_bus(net, vn_kv=20, name="Residential_District_Upper_East_Side", type="b")
        bus8 = pp.create_bus(net, vn_kv=20, name="Airport_Hub_JFK", type="b")
        bus9 = pp.create_bus(net, vn_kv=20, name="Industrial_Zone_Brooklyn_Navy_Yard", type="b")
        bus10 = pp.create_bus(net, vn_kv=20, name="Commercial_District_Midtown", type="b")
        bus11 = pp.create_bus(net, vn_kv=20, name="University_Campus_Columbia", type="b")
        bus12 = pp.create_bus(net, vn_kv=20, name="Battery_Storage_Brooklyn_ESS", type="b")
        bus13 = pp.create_bus(net, vn_kv=20, name="EV_Charging_Station_Queens", type="b")
        bus14 = pp.create_bus(net, vn_kv=20, name="Residential_Solar_Astoria", type="b")
        
        # External grid (slack bus - provides/absorbs power as needed)
        pp.create_ext_grid(net, bus0, vm_pu=1.02, name="External_Grid")
        
        # Connect external grid to main transmission hub
        pp.create_line(net, bus0, bus1, length_km=10, std_type="149-AL1/24-ST1A 110.0", name="Line_Grid_to_Manhattan")
        
        # Transmission network (110kV level)
        pp.create_line(net, bus1, bus2, length_km=15, std_type="149-AL1/24-ST1A 110.0", name="Line_Manhattan_Brooklyn")
        pp.create_line(net, bus1, bus3, length_km=50, std_type="149-AL1/24-ST1A 110.0", name="Line_Manhattan_Solar")
        pp.create_line(net, bus2, bus4, length_km=70, std_type="149-AL1/24-ST1A 110.0", name="Line_Brooklyn_Wind")
        
        # DER Generators (at transmission level, will be realistic later)
        pp.create_sgen(net, bus3, p_mw=60, q_mvar=0, name="Solar_Farm_60MW", type="PV")
        pp.create_sgen(net, bus4, p_mw=50, q_mvar=0, name="Wind_Farm_50MW", type="WP")
        
        # Transformers from transmission (110kV) to distribution (20kV)
        pp.create_transformer(net, bus1, bus5, std_type="25 MVA 110/20 kV", name="Trafo_Hospital")
        pp.create_transformer(net, bus1, bus6, std_type="63 MVA 110/20 kV", name="Trafo_Financial")
        pp.create_transformer(net, bus1, bus7, std_type="25 MVA 110/20 kV", name="Trafo_Residential_UES")
        pp.create_transformer(net, bus1, bus8, std_type="40 MVA 110/20 kV", name="Trafo_Airport")
        pp.create_transformer(net, bus1, bus10, std_type="40 MVA 110/20 kV", name="Trafo_Commercial")
        pp.create_transformer(net, bus2, bus9, std_type="40 MVA 110/20 kV", name="Trafo_Industrial")
        pp.create_transformer(net, bus2, bus11, std_type="25 MVA 110/20 kV", name="Trafo_University")
        pp.create_transformer(net, bus2, bus12, std_type="25 MVA 110/20 kV", name="Trafo_Battery")
        pp.create_transformer(net, bus2, bus13, std_type="25 MVA 110/20 kV", name="Trafo_EV")
        pp.create_transformer(net, bus2, bus14, std_type="25 MVA 110/20 kV", name="Trafo_Residential_Astoria")
        
        # Distribution loads (20kV level)
        pp.create_load(net, bus5, p_mw=25, q_mvar=5, name="Hospital_Load_25MW")
        pp.create_load(net, bus6, p_mw=45, q_mvar=9, name="Financial_Load_45MW")
        pp.create_load(net, bus7, p_mw=15, q_mvar=3, name="Residential_Load_15MW")
        pp.create_load(net, bus8, p_mw=30, q_mvar=6, name="Airport_Load_30MW")
        pp.create_load(net, bus9, p_mw=40, q_mvar=8, name="Industrial_Load_40MW")
        pp.create_load(net, bus10, p_mw=35, q_mvar=7, name="Commercial_Load_35MW")
        pp.create_load(net, bus11, p_mw=10, q_mvar=2, name="University_Load_10MW")
        pp.create_load(net, bus13, p_mw=5, q_mvar=1, name="EV_Charging_5MW")
        pp.create_load(net, bus14, p_mw=8, q_mvar=2, name="Residential_Load_8MW")
        
        # Battery and rooftop solar (distribution level DERs)
        pp.create_storage(net, bus12, p_mw=0, max_e_mwh=50, soc_percent=50, 
                         name="Battery_50MWh", max_p_mw=25, min_p_mw=-25)
        pp.create_sgen(net, bus14, p_mw=2, q_mvar=0, name="Rooftop_Solar_2MW", type="PV")
        
        return net
    
    def _create_ieee_123_bus(self):
        """Load IEEE 118-bus standard benchmark system"""
        try:
            # Pandapower has built-in IEEE test systems
            net = pn.case118()  # IEEE 118-bus standard benchmark
            net.name = "IEEE_118_Bus_System"
            print(" Loaded IEEE 118-bus standard benchmark system")
            return net
        except Exception as e:
            print(f" Error loading IEEE system: {e}")
            print("Falling back to 15-node system")
            return self._create_nyc_15_node()
    
    def _store_baseline_state(self):
        """Store original state for attack restoration"""
        self.baseline_state = {
            'bus_vm_pu': self.net.bus.vm_pu.copy() if 'vm_pu' in self.net.bus.columns else None,
            'gen_p_mw': self.net.gen.p_mw.copy() if len(self.net.gen) > 0 else None,
            'sgen_p_mw': self.net.sgen.p_mw.copy() if len(self.net.sgen) > 0 else None,
            'load_p_mw': self.net.load.p_mw.copy() if len(self.net.load) > 0 else None,
        }
    
    def run_simulation(self, timestep=None):
        """
        Run power flow simulation for one timestep
        
        Args:
            timestep: Current simulation timestep (seconds from start)
        
        Returns:
            dict: Current grid state
        """
        if timestep is not None:
            self.current_timestep = timestep
        
        # Update loads and generation based on time of day
        self._update_time_varying_components()
        
        # Run power flow
        try:
            pp.runpp(self.net, algorithm='nr', calculate_voltage_angles=True)
            converged = True
        except Exception as e:
            print(f"  Power flow did not converge at timestep {self.current_timestep}: {e}")
            converged = False
        
        # Get current state
        state = self.get_state()
        state['converged'] = converged
        state['timestep'] = self.current_timestep
        
        return state
    
    def _update_time_varying_components(self):
        """Update loads and generation based on time of day"""
        # Skip time-varying updates for IEEE 118 (already has its own profiles)
        if self.mode != 'nyc_15':
            return
        
        # Calculate current time
        current_time = self.base_time + timedelta(seconds=self.current_timestep)
        hour = current_time.hour
        day_of_week = current_time.weekday()  # 0=Monday, 6=Sunday
        
        # Conservative load profile (smaller variations to maintain stability)
        # Peak at 2pm-8pm, low at 2am-6am
        if 2 <= hour < 6:
            load_factor = 0.75  # Night minimum (was 0.5, now more conservative)
        elif 6 <= hour < 9:
            load_factor = 0.85  # Morning ramp
        elif 9 <= hour < 14:
            load_factor = 0.95  # Midday
        elif 14 <= hour < 20:
            load_factor = 1.0  # Peak
        elif 20 <= hour < 23:
            load_factor = 0.90  # Evening
        else:
            load_factor = 0.80  # Late night
        
        # Smaller weekend load reduction
        if day_of_week >= 5:  # Saturday/Sunday
            load_factor *= 0.95  # Was 0.8, now more conservative
        
        # Store baseline values if not already stored (for this specific timestep)
        if not hasattr(self, '_baseline_loads_stored'):
            self._baseline_loads = self.net.load.p_mw.copy()
            self._baseline_loads_stored = True
        
        # Apply load factor to all loads
        for idx in range(len(self.net.load)):
            self.net.load.at[idx, 'p_mw'] = self._baseline_loads[idx] * load_factor
            # Keep reactive power proportional
            self.net.load.at[idx, 'q_mvar'] = self._baseline_loads[idx] * 0.2 * load_factor
        
        # Solar generation profile (follows sun position)
        if 6 <= hour <= 18:
            # Solar peaks at noon (hour 12)
            solar_factor = max(0, np.sin((hour - 6) * np.pi / 12))
        else:
            solar_factor = 0
        
        # Update solar generators (indices based on new topology)
        # Solar farm is first sgen (index 0)
        if len(self.net.sgen) > 0:
            self.net.sgen.at[0, 'p_mw'] = 60 * solar_factor  # Max 60 MW
        
        # Rooftop solar is last sgen (index 2 if it exists)
        if len(self.net.sgen) > 2:
            self.net.sgen.at[2, 'p_mw'] = 2 * solar_factor  # Max 2 MW
        
        # Wind generation profile (more stable, less random)
        if len(self.net.sgen) > 1:
            # Smoother variation, no random noise
            wind_variation = 0.8 + 0.2 * np.sin(hour * np.pi / 12)
            self.net.sgen.at[1, 'p_mw'] = 50 * wind_variation  # Max 50 MW
    
    def get_state(self):
        """
        Get current grid state as dictionary
        
        Returns:
            dict: Grid measurements (voltage, power flow, etc.)
        """
        state = {
            'timestamp': self.base_time + timedelta(seconds=self.current_timestep),
            'timestep': self.current_timestep,
        }
        
        # Bus voltages
        if self.net.converged:
            state['bus_voltages'] = self.net.res_bus.vm_pu.tolist()
            state['bus_angles'] = self.net.res_bus.va_degree.tolist()
        else:
            state['bus_voltages'] = [np.nan] * len(self.net.bus)
            state['bus_angles'] = [np.nan] * len(self.net.bus)
        
        # Power flows
        if len(self.net.res_line) > 0:
            state['line_loading'] = self.net.res_line.loading_percent.tolist()
            state['line_p_mw'] = self.net.res_line.p_from_mw.tolist()
        
        # Generation
        if len(self.net.res_gen) > 0:
            state['gen_p_mw'] = self.net.res_gen.p_mw.tolist()
        if len(self.net.res_sgen) > 0:
            state['sgen_p_mw'] = self.net.res_sgen.p_mw.tolist()
        
        # Loads
        if len(self.net.res_load) > 0:
            state['load_p_mw'] = self.net.res_load.p_mw.tolist()
        
        # Storage
        if len(self.net.storage) > 0:
            state['storage_soc'] = self.net.storage.soc_percent.tolist()
        
        return state
    
    def inject_fdia_attack(self, target_bus, corruption_level=0.15, duration=1):
        """
        Inject False Data Injection Attack (FDIA)
        Corrupts voltage measurements at target bus
        
        Args:
            target_bus: Bus index to attack
            corruption_level: Magnitude of corruption (0.15 = 15% error)
            duration: Attack duration in timesteps
        """
        attack = {
            'type': 'FDIA',
            'target_bus': target_bus,
            'corruption_level': corruption_level,
            'start_time': self.current_timestep,
            'end_time': self.current_timestep + duration,
            'original_value': None
        }
        
        # Corrupt voltage setpoint (simulating bad sensor data)
        if 'vm_pu' in self.net.bus.columns and target_bus < len(self.net.bus):
            attack['original_value'] = self.net.bus.at[target_bus, 'vm_pu']
            # Inject false data
            corrupted_value = attack['original_value'] * (1 + corruption_level)
            self.net.bus.at[target_bus, 'vm_pu'] = corrupted_value
        
        self.active_attacks.append(attack)
        self.attack_history.append(attack.copy())
        
        bus_name = self.net.bus.at[target_bus, 'name'] if 'name' in self.net.bus.columns else f"Bus {target_bus}"
        print(f"💥 FDIA Attack injected on {bus_name} (corruption: {corruption_level*100:.1f}%)")
        
        return attack
    
    def inject_der_attack(self, target_gen, malicious_setpoint=0, duration=1):
        """
        Inject DER manipulation attack
        Sends false commands to DER inverters
        
        Args:
            target_gen: Generator index to attack (sgen table)
            malicious_setpoint: False power setpoint (MW)
            duration: Attack duration in timesteps
        """
        attack = {
            'type': 'DER_manipulation',
            'target_gen': target_gen,
            'malicious_setpoint': malicious_setpoint,
            'start_time': self.current_timestep,
            'end_time': self.current_timestep + duration,
            'original_value': None
        }
        
        # Manipulate DER output
        if target_gen < len(self.net.sgen):
            attack['original_value'] = self.net.sgen.at[target_gen, 'p_mw']
            # Send malicious command
            self.net.sgen.at[target_gen, 'p_mw'] = malicious_setpoint
        
        self.active_attacks.append(attack)
        self.attack_history.append(attack.copy())
        
        gen_name = self.net.sgen.at[target_gen, 'name'] if 'name' in self.net.sgen.columns else f"Gen {target_gen}"
        print(f"💥 DER Attack injected on {gen_name} (setpoint: {malicious_setpoint} MW)")
        
        return attack
    
    def clear_attacks(self):
        """Remove all active attacks, restore normal operation"""
        for attack in self.active_attacks:
            if attack['type'] == 'FDIA' and attack['original_value'] is not None:
                self.net.bus.at[attack['target_bus'], 'vm_pu'] = attack['original_value']
            elif attack['type'] == 'DER_manipulation' and attack['original_value'] is not None:
                self.net.sgen.at[attack['target_gen'], 'p_mw'] = attack['original_value']
        
        self.active_attacks = []
        print(" All attacks cleared, grid restored to normal")
    
    def get_grid_info(self):
        """Get summary information about the grid"""
        info = {
            'mode': self.mode,
            'num_buses': len(self.net.bus),
            'num_lines': len(self.net.line),
            'num_generators': len(self.net.gen) + len(self.net.sgen),
            'num_loads': len(self.net.load),
            'total_generation_capacity_mw': self.net.gen.p_mw.sum() + self.net.sgen.p_mw.sum() if len(self.net.gen) > 0 or len(self.net.sgen) > 0 else 0,
            'total_load_mw': self.net.load.p_mw.sum() if len(self.net.load) > 0 else 0,
        }
        
        if self.mode == 'nyc_15':
            info['bus_names'] = self.net.bus['name'].tolist()
        
        return info
    
    def save_state(self, filename):
        """Save current grid state to file"""
        state = self.get_state()
        with open(filename, 'w') as f:
            json.dump(state, f, indent=2, default=str)
        print(f" State saved to {filename}")
    
    def print_summary(self):
        """Print grid summary"""
        info = self.get_grid_info()
        print("\n" + "="*60)
        print(f"SMART GRID DIGITAL TWIN - {self.mode.upper()}")
        print("="*60)
        print(f"Buses:              {info['num_buses']}")
        print(f"Lines:              {info['num_lines']}")
        print(f"Generators:         {info['num_generators']}")
        print(f"Loads:              {info['num_loads']}")
        print(f"Total Generation:   {info['total_generation_capacity_mw']:.1f} MW")
        print(f"Total Load:         {info['total_load_mw']:.1f} MW")
        print("="*60)
        
        if self.mode == 'nyc_15':
            print("\nNamed Locations:")
            for idx, name in enumerate(info['bus_names']):
                print(f"  Bus {idx}: {name}")
        print()


# Testing and demonstration
if __name__ == "__main__":
    print(" Testing Digital Twin Simulator\n")
    
    # Test 1: Create 15-node NYC grid
    print("="*60)
    print("TEST 1: Creating 15-node NYC Smart Grid")
    print("="*60)
    twin_nyc = SmartGridDigitalTwin(mode='nyc_15')
    twin_nyc.print_summary()
    
    # Run simulation
    print("\n  Running normal operation simulation...")
    state = twin_nyc.run_simulation(timestep=0)
    print(f" Simulation converged: {state['converged']}")
    print(f"   Sample voltage (Bus 0): {state['bus_voltages'][0]:.4f} pu")
    
    # Inject FDIA attack
    print("\n  Injecting FDIA attack on Hospital District (Bus 6)...")
    twin_nyc.inject_fdia_attack(target_bus=6, corruption_level=0.15)
    state_attacked = twin_nyc.run_simulation(timestep=10)
    print(f"   Voltage after attack (Bus 6): {state_attacked['bus_voltages'][6]:.4f} pu")
    
    # Clear attacks
    twin_nyc.clear_attacks()
    state_cleared = twin_nyc.run_simulation(timestep=20)
    print(f"   Voltage after clearing (Bus 6): {state_cleared['bus_voltages'][6]:.4f} pu")
    
    # Test 2: IEEE 118-bus
    print("\n" + "="*60)
    print("TEST 2: Creating IEEE 118-bus System")
    print("="*60)
    twin_ieee = SmartGridDigitalTwin(mode='ieee_118')
    twin_ieee.print_summary()
    
    print("\n All tests completed!")
    print("\nNext steps:")
    print("1. Run: python digital_twin.py")
    print("2. Integrate with data generator")
    print("3. Build AI agents")


#===========================================================================================================================#

# Quick diagnostic
if __name__ == "__main__":
    print("Testing grid creation only...")
    twin = SmartGridDigitalTwin(mode='nyc_15')
    
    # Check generation vs load
    print(f"\nTotal Generation: {twin.net.gen.p_mw.sum() + twin.net.sgen.p_mw.sum():.1f} MW")
    print(f"Total Load: {twin.net.load.p_mw.sum():.1f} MW")
    
    # Try power flow with more iterations
    try:
        pp.runpp(twin.net, max_iteration=50, enforce_q_lims=False)
        print(" Power flow converged!")
    except Exception as e:
        print(f" Power flow failed: {e}")



#===========================================================================================================================#


from digital_twin import SmartGridDigitalTwin

# Create IEEE 118-bus
twin = SmartGridDigitalTwin(mode='ieee_118')

# Test 1 hour
print("Testing IEEE 118-bus for 1 hour...")
for timestep in range(3600):
    state = twin.run_simulation(timestep)
    if not state['converged']:
        print(f"❌ Failed at timestep {timestep}")
        break
    
    if timestep % 600 == 0:  # Progress every 10 minutes
        print(f"   {timestep//60} minutes completed")
else:
    print(" IEEE 118-bus works perfectly!")


#===========================================================================================================================#

from digital_twin import SmartGridDigitalTwin
import pandas as pd

# Create grid
twin = SmartGridDigitalTwin(mode='nyc_15')

# Test critical timesteps throughout the day
test_timesteps = [
    0,      # Midnight start
    3600,   # 1 AM
    21600,  # 6 AM (sunrise)
    43200,  # Noon (solar peak)
    64800,  # 6 PM (sunset)
    86399,  # 11:59:59 PM (where it failed)
]

results = []
for ts in test_timesteps:
    hour = ts // 3600
    state = twin.run_simulation(timestep=ts)
    
    # Get generation and load
    total_gen = sum(twin.net.res_sgen.p_mw) if len(twin.net.res_sgen) > 0 else 0
    total_load = sum(twin.net.res_load.p_mw) if len(twin.net.res_load) > 0 else 0
    ext_grid = twin.net.res_ext_grid.p_mw.sum() if len(twin.net.res_ext_grid) > 0 else 0
    
    results.append({
        'hour': hour,
        'converged': state['converged'],
        'total_gen_mw': total_gen,
        'total_load_mw': total_load,
        'ext_grid_mw': ext_grid,
        'balance': total_gen + ext_grid - total_load
    })
    
    print(f"Hour {hour:2d}: Converged={state['converged']}, Gen={total_gen:.1f} MW, Load={total_load:.1f} MW, ExtGrid={ext_grid:.1f} MW")

df = pd.DataFrame(results)
print("\n" + "="*60)
print(df)



#===========================================================================================================================#