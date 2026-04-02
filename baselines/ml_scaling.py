"""
=====================================================
 ML-Only Auto Scaling Baseline
 AI-Based Predictive Cloud Auto-Scaling Optimizer
=====================================================
 Implements auto-scaling strictly based on forecasted
 workload from the Transformer model, without taking
 complex RL balancing (e.g. costs vs latency) into
 account.
=====================================================
"""

import math

class MLScaler:
    """
    Purely predictive scaling based on TFT forecasts.
    
    Rules:
      - required_servers = predicted_workload / server_capacity
      - Bounded by min_servers and max_servers
    """
    def __init__(self, min_servers, max_servers, server_capacity):
        self.min_servers = min_servers
        self.max_servers = max_servers
        self.server_capacity = server_capacity
        
        # Proactively target a utilization level where latency remains acceptable.
        # This prevents predicting exactly capacity and suffering latency degradation.
        self.target_load_ratio = 0.6 
        
    def scale(self, predicted_workload):
        """
        Calculates proactive scaling decision based on forecasted workload.
        
        Args:
            predicted_workload: Float representing forecasted aggregate workload
            
        Returns:
            new_server_count: Updated number of servers (clipped to bounds)
        """
        # Calculate optimal capacity to maintain target load ratio
        # Avoid division by zero
        target_capacity_per_server = max(self.server_capacity * self.target_load_ratio, 1)
        
        # Determine strict server requirement
        required_servers = math.ceil(predicted_workload / target_capacity_per_server)
            
        # Enforce physical infrastructure boundaries
        new_servers = max(self.min_servers, min(self.max_servers, required_servers))
        
        return new_servers
