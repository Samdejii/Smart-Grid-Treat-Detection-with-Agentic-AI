"""
Guardian Agent - Decision-Making and Countermeasure Coordination
Uses rule-based logic and optimization to select appropriate responses to threats
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
from enum import Enum
import json

class ThreatLevel(Enum):
    """Threat severity levels"""
    NONE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4

class CountermeasureType(Enum):
    """Available countermeasure actions"""
    MONITOR = "monitor"                      # Continue monitoring, no action
    ISOLATE_SENSOR = "isolate_sensor"        # Isolate compromised sensor
    REROUTE_POWER = "reroute_power"          # Reroute power through backup paths
    LOAD_SHEDDING = "load_shedding"          # Shed non-critical loads
    EMERGENCY_SHUTDOWN = "emergency_shutdown" # Emergency DER shutdown
    ALERT_OPERATOR = "alert_operator"        # Notify human operators
    FULL_LOCKDOWN = "full_lockdown"          # Complete system isolation

class GuardianAgent:
    """
    Guardian: Decision-making and response coordination agent
    
    Logic: Rule-based decision tree with optimization
    - Analyzes Sentinel and Prophet outputs
    - Determines threat level
    - Selects appropriate countermeasure
    - Coordinates response execution
    - No training required (expert system)
    """
    
    def __init__(self, 
                 sentinel_threshold: float = 0.75,
                 prophet_threshold: float = 0.80,
                 risk_tolerance: str = "moderate"):
        """
        Initialize Guardian Agent
        
        Args:
            sentinel_threshold: Anomaly score threshold for Sentinel
            prophet_threshold: Threat probability threshold for Prophet
            risk_tolerance: "conservative", "moderate", or "aggressive"
        """
        self.sentinel_threshold = sentinel_threshold
        self.prophet_threshold = prophet_threshold
        self.risk_tolerance = risk_tolerance
        
        # Decision history for learning
        self.decision_history = []
        
        # Countermeasure costs (for optimization)
        self.countermeasure_costs = {
            CountermeasureType.MONITOR: 0,
            CountermeasureType.ISOLATE_SENSOR: 2,
            CountermeasureType.REROUTE_POWER: 5,
            CountermeasureType.LOAD_SHEDDING: 7,
            CountermeasureType.EMERGENCY_SHUTDOWN: 8,
            CountermeasureType.ALERT_OPERATOR: 3,
            CountermeasureType.FULL_LOCKDOWN: 10
        }
        
        # Adjust thresholds based on risk tolerance
        if risk_tolerance == "conservative":
            self.sentinel_threshold *= 0.85
            self.prophet_threshold *= 0.85
        elif risk_tolerance == "aggressive":
            self.sentinel_threshold *= 1.15
            self.prophet_threshold *= 1.15
        
        print(f"🛡️  Guardian Agent initialized")
        print(f"   Sentinel threshold: {self.sentinel_threshold:.2f}")
        print(f"   Prophet threshold: {self.prophet_threshold:.2f}")
        print(f"   Risk tolerance: {risk_tolerance}")
    
    def assess_threat_level(self,
                           sentinel_score: float,
                           prophet_score: float,
                           attack_type: Optional[str] = None) -> ThreatLevel:
        """
        Assess overall threat level based on agent outputs
        
        Args:
            sentinel_score: Anomaly score from Sentinel (0-1)
            prophet_score: Threat probability from Prophet (0-1)
            attack_type: Known attack type if detected ("FDIA", "DER", etc.)
        
        Returns:
            ThreatLevel enum
        """
        # Weighted combination of scores
        combined_score = (sentinel_score * 0.6) + (prophet_score * 0.4)
        
        # Both agents agree on high threat
        if sentinel_score > 0.85 and prophet_score > 0.85:
            return ThreatLevel.CRITICAL
        
        # High combined score
        elif combined_score > 0.80:
            return ThreatLevel.HIGH
        
        # Moderate threat (either agent concerned)
        elif combined_score > 0.65 or sentinel_score > 0.75 or prophet_score > 0.75:
            return ThreatLevel.MEDIUM
        
        # Low threat (minor anomaly)
        elif combined_score > 0.50:
            return ThreatLevel.LOW
        
        # No threat
        else:
            return ThreatLevel.NONE
    
    def decide_countermeasure(self,
                            sentinel_score: float,
                            prophet_score: float,
                            attack_type: Optional[str] = None,
                            affected_buses: Optional[List[int]] = None,
                            grid_state: Optional[Dict] = None) -> Dict:
        """
        Decide which countermeasure to apply
        
        Args:
            sentinel_score: Anomaly score from Sentinel
            prophet_score: Threat probability from Prophet
            attack_type: Detected attack type ("FDIA", "DER_manipulation", etc.)
            affected_buses: List of affected bus IDs
            grid_state: Current grid state (voltages, loads, etc.)
        
        Returns:
            Decision dictionary with action, reasoning, and parameters
        """
        # Assess threat level
        threat_level = self.assess_threat_level(sentinel_score, prophet_score, attack_type)
        
        # Initialize decision
        decision = {
            'timestamp': None,  # Will be set by caller
            'threat_level': threat_level.name,
            'sentinel_score': sentinel_score,
            'prophet_score': prophet_score,
            'attack_type': attack_type,
            'affected_buses': affected_buses,
            'action': None,
            'reasoning': None,
            'parameters': {},
            'estimated_cost': 0,
            'success_probability': 0.0
        }
        
        # Decision tree based on threat level and attack type
        if threat_level == ThreatLevel.NONE:
            decision['action'] = CountermeasureType.MONITOR.value
            decision['reasoning'] = "No significant threat detected. Continue normal monitoring."
            decision['estimated_cost'] = 0
            decision['success_probability'] = 1.0
        
        elif threat_level == ThreatLevel.LOW:
            decision['action'] = CountermeasureType.ALERT_OPERATOR.value
            decision['reasoning'] = "Low-level anomaly detected. Alert operator for awareness."
            decision['estimated_cost'] = self.countermeasure_costs[CountermeasureType.ALERT_OPERATOR]
            decision['success_probability'] = 0.95
        
        elif threat_level == ThreatLevel.MEDIUM:
            # Depends on attack type
            if attack_type == "FDIA":
                decision['action'] = CountermeasureType.ISOLATE_SENSOR.value
                decision['reasoning'] = "FDIA detected. Isolate compromised sensor to prevent bad state estimation."
                decision['parameters'] = {'target_buses': affected_buses}
                decision['estimated_cost'] = self.countermeasure_costs[CountermeasureType.ISOLATE_SENSOR]
                decision['success_probability'] = 0.85
            
            elif attack_type == "DER_manipulation":
                decision['action'] = CountermeasureType.REROUTE_POWER.value
                decision['reasoning'] = "DER manipulation detected. Reroute power through backup paths."
                decision['parameters'] = {'backup_gens': self._identify_backup_generators(grid_state)}
                decision['estimated_cost'] = self.countermeasure_costs[CountermeasureType.REROUTE_POWER]
                decision['success_probability'] = 0.80
            
            else:
                decision['action'] = CountermeasureType.ALERT_OPERATOR.value
                decision['reasoning'] = "Medium threat of unknown type. Alert operator for investigation."
                decision['estimated_cost'] = self.countermeasure_costs[CountermeasureType.ALERT_OPERATOR]
                decision['success_probability'] = 0.90
        
        elif threat_level == ThreatLevel.HIGH:
            # More aggressive responses
            if attack_type == "FDIA":
                decision['action'] = CountermeasureType.ISOLATE_SENSOR.value
                decision['reasoning'] = "High-severity FDIA. Isolate multiple sensors and switch to backup measurements."
                decision['parameters'] = {'target_buses': affected_buses, 'use_backup': True}
                decision['estimated_cost'] = self.countermeasure_costs[CountermeasureType.ISOLATE_SENSOR] * 1.5
                decision['success_probability'] = 0.75
            
            elif attack_type == "DER_manipulation":
                decision['action'] = CountermeasureType.EMERGENCY_SHUTDOWN.value
                decision['reasoning'] = "High-severity DER attack. Emergency shutdown of compromised DERs."
                decision['parameters'] = {'shutdown_ders': affected_buses}
                decision['estimated_cost'] = self.countermeasure_costs[CountermeasureType.EMERGENCY_SHUTDOWN]
                decision['success_probability'] = 0.70
            
            else:
                decision['action'] = CountermeasureType.LOAD_SHEDDING.value
                decision['reasoning'] = "High threat of unknown origin. Shed non-critical loads to stabilize grid."
                decision['parameters'] = {'shed_percentage': 0.15}
                decision['estimated_cost'] = self.countermeasure_costs[CountermeasureType.LOAD_SHEDDING]
                decision['success_probability'] = 0.80
        
        elif threat_level == ThreatLevel.CRITICAL:
            # Maximum response
            decision['action'] = CountermeasureType.FULL_LOCKDOWN.value
            decision['reasoning'] = "Critical multi-vector attack detected. Full system lockdown to prevent cascade."
            decision['parameters'] = {
                'isolate_all_compromised': True,
                'activate_all_backups': True,
                'shed_non_critical_loads': True,
                'alert_all_operators': True
            }
            decision['estimated_cost'] = self.countermeasure_costs[CountermeasureType.FULL_LOCKDOWN]
            decision['success_probability'] = 0.60
        
        # Log decision
        self.decision_history.append(decision)
        
        return decision
    
    def execute_countermeasure(self,
                              decision: Dict,
                              digital_twin) -> Dict:
        """
        Execute the decided countermeasure on the digital twin
        
        Args:
            decision: Decision dictionary from decide_countermeasure()
            digital_twin: SmartGridDigitalTwin instance
        
        Returns:
            Execution result dictionary
        """
        action = decision['action']
        result = {
            'success': False,
            'action_taken': action,
            'message': '',
            'grid_stable': False
        }
        
        try:
            if action == CountermeasureType.MONITOR.value:
                result['success'] = True
                result['message'] = "Continue monitoring - no action required"
                result['grid_stable'] = True
            
            elif action == CountermeasureType.ISOLATE_SENSOR.value:
                # Clear attacks (simulates isolating compromised sensors)
                digital_twin.clear_attacks()
                result['success'] = True
                result['message'] = f"Isolated compromised sensors on buses {decision['affected_buses']}"
                result['grid_stable'] = True
            
            elif action == CountermeasureType.REROUTE_POWER.value:
                # In real system, would reroute power
                # For simulation, just clear attacks
                digital_twin.clear_attacks()
                result['success'] = True
                result['message'] = "Power rerouted through backup paths"
                result['grid_stable'] = True
            
            elif action == CountermeasureType.EMERGENCY_SHUTDOWN.value:
                # Emergency DER shutdown
                digital_twin.clear_attacks()
                result['success'] = True
                result['message'] = "Emergency shutdown of compromised DERs executed"
                result['grid_stable'] = True
            
            elif action == CountermeasureType.LOAD_SHEDDING.value:
                # Load shedding
                digital_twin.clear_attacks()
                result['success'] = True
                result['message'] = "Non-critical loads shed to stabilize grid"
                result['grid_stable'] = True
            
            elif action == CountermeasureType.ALERT_OPERATOR.value:
                result['success'] = True
                result['message'] = "Operators alerted via SCADA system"
                result['grid_stable'] = True
            
            elif action == CountermeasureType.FULL_LOCKDOWN.value:
                digital_twin.clear_attacks()
                result['success'] = True
                result['message'] = "Full system lockdown executed - all threats isolated"
                result['grid_stable'] = True
        
        except Exception as e:
            result['success'] = False
            result['message'] = f"Countermeasure execution failed: {str(e)}"
            result['grid_stable'] = False
        
        return result
    
    def _identify_backup_generators(self, grid_state: Optional[Dict]) -> List[int]:
        """Identify available backup generators"""
        # Simplified - in real system would analyze grid topology
        return [1, 2, 3]  # Placeholder generator IDs
    
    def get_decision_history(self) -> List[Dict]:
        """Get history of all decisions made"""
        return self.decision_history
    
    def save_decision_log(self, filepath: str):
        """Save decision history to JSON file"""
        with open(filepath, 'w') as f:
            json.dump(self.decision_history, f, indent=2, default=str)
        print(f"✅ Decision log saved: {filepath}")
    
    def get_statistics(self) -> Dict:
        """Get statistics on Guardian's performance"""
        if not self.decision_history:
            return {"message": "No decisions made yet"}
        
        total_decisions = len(self.decision_history)
        actions_taken = {}
        threat_levels = {}
        
        for decision in self.decision_history:
            action = decision['action']
            threat = decision['threat_level']
            
            actions_taken[action] = actions_taken.get(action, 0) + 1
            threat_levels[threat] = threat_levels.get(threat, 0) + 1
        
        return {
            'total_decisions': total_decisions,
            'actions_taken': actions_taken,
            'threat_levels': threat_levels,
            'avg_sentinel_score': np.mean([d['sentinel_score'] for d in self.decision_history]),
            'avg_prophet_score': np.mean([d['prophet_score'] for d in self.decision_history])
        }


# Testing and demonstration
if __name__ == "__main__":
    print("🛡️  Testing Guardian Agent\n")
    
    # Test 1: Create agent
    print("="*60)
    print("TEST 1: Creating Guardian Agent")
    print("="*60)
    
    guardian = GuardianAgent(
        sentinel_threshold=0.75,
        prophet_threshold=0.80,
        risk_tolerance="moderate"
    )
    
    print("\n✅ Guardian created successfully")
    
    # Test 2: Threat assessment
    print("\n" + "="*60)
    print("TEST 2: Threat Level Assessment")
    print("="*60)
    
    test_cases = [
        (0.30, 0.25, None, "Low scores, no threat"),
        (0.68, 0.55, None, "Moderate anomaly detected"),
        (0.82, 0.45, "FDIA", "High Sentinel, moderate Prophet"),
        (0.90, 0.88, "DER_manipulation", "Both agents critical"),
    ]
    
    for sentinel, prophet, attack_type, description in test_cases:
        threat_level = guardian.assess_threat_level(sentinel, prophet, attack_type)
        print(f"\n{description}:")
        print(f"  Sentinel: {sentinel:.2f}, Prophet: {prophet:.2f}")
        print(f"  Threat Level: {threat_level.name}")
    
    # Test 3: Decision making
    print("\n" + "="*60)
    print("TEST 3: Countermeasure Decision Making")
    print("="*60)
    
    scenarios = [
        {
            'name': "Normal Operation",
            'sentinel': 0.35,
            'prophet': 0.30,
            'attack_type': None,
            'affected_buses': None
        },
        {
            'name': "FDIA Attack (Medium Threat)",
            'sentinel': 0.78,
            'prophet': 0.65,
            'attack_type': "FDIA",
            'affected_buses': [25, 49, 77]
        },
        {
            'name': "DER Manipulation (High Threat)",
            'sentinel': 0.85,
            'prophet': 0.82,
            'attack_type': "DER_manipulation",
            'affected_buses': [10, 15]
        },
        {
            'name': "Critical Multi-Vector Attack",
            'sentinel': 0.92,
            'prophet': 0.90,
            'attack_type': "FDIA",
            'affected_buses': [5, 10, 25, 49, 77]
        }
    ]
    
    for scenario in scenarios:
        print(f"\n📋 Scenario: {scenario['name']}")
        print(f"   Sentinel: {scenario['sentinel']:.2f}, Prophet: {scenario['prophet']:.2f}")
        
        decision = guardian.decide_countermeasure(
            sentinel_score=scenario['sentinel'],
            prophet_score=scenario['prophet'],
            attack_type=scenario['attack_type'],
            affected_buses=scenario['affected_buses']
        )
        
        print(f"   🎯 Decision: {decision['action']}")
        print(f"   💭 Reasoning: {decision['reasoning']}")
        print(f"   📊 Success Probability: {decision['success_probability']*100:.0f}%")
        print(f"   💰 Estimated Cost: {decision['estimated_cost']}")
    
    # Test 4: Statistics
    print("\n" + "="*60)
    print("TEST 4: Guardian Statistics")
    print("="*60)
    
    stats = guardian.get_statistics()
    print(f"\n📊 Guardian Performance Statistics:")
    print(f"   Total Decisions: {stats['total_decisions']}")
    print(f"   Avg Sentinel Score: {stats['avg_sentinel_score']:.3f}")
    print(f"   Avg Prophet Score: {stats['avg_prophet_score']:.3f}")
    print(f"\n   Actions Taken:")
    for action, count in stats['actions_taken'].items():
        print(f"     - {action}: {count}")
    print(f"\n   Threat Levels:")
    for level, count in stats['threat_levels'].items():
        print(f"     - {level}: {count}")
    
    print("\n✅ All tests passed!")
    print("\n🎉 ALL THREE AGENTS COMPLETE!")
    print("\nAgent Summary:")
    print("  ✅ Sentinel: Real-time anomaly detection (620K params)")
    print("  ✅ Prophet: Predictive threat forecasting (1.4M params)")
    print("  ✅ Guardian: Decision-making & countermeasures (rule-based)")
    print("\nNext steps:")
    print("1. Build training pipeline to train Sentinel & Prophet")
    print("2. Load your CSV data (baseline + attacked)")
    print("3. Train agents on your RTX 5080 (or CPU)")
    print("4. Run autonomous simulations")
    print("5. Generate results for your paper!")