"""
=====================================================
 Threshold-Based Auto Scaling Baseline
 AI-Based Predictive Cloud Auto-Scaling Optimizer
=====================================================
 Implements industry-standard reactive auto-scaling
 using CPU/Memory load bounds.
=====================================================
"""

import math

class ThresholdScaler:
    """
    Standard threshold-based scaling logic based on load bounds.
    
    Rules:
      - If load_ratio > 0.7: increase servers by scale_step
      - If load_ratio < 0.3: decrease servers by scale_step
      - Else: maintain current servers
    """
    def __init__(self, min_servers, max_servers, scale_step, server_capacity):
        self.min_servers = min_servers
        self.max_servers = max_servers
        self.scale_step = scale_step
        self.server_capacity = server_capacity
        
    def scale(self, current_workload, current_servers):
        """
        Calculates reactive scaling decision based on current workload.
        
        Args:
            current_workload: Float representing aggregate workload metric
            current_servers: Integer representing active servers
            
        Returns:
            new_server_count: Updated number of servers (clipped to bounds)
        """
        total_capacity = current_servers * self.server_capacity
        
        # Calculate current load ratio (avoid division by 0)
        load_ratio = current_workload / max(total_capacity, 1)
        
        new_servers = current_servers
        
        # Apply standard threshold reactive rules
        if load_ratio > 0.7:
            # Scale up to handle high load
            new_servers = current_servers + self.scale_step
        elif load_ratio < 0.3:
            # Scale down to save costs during under-utilization
            new_servers = current_servers - self.scale_step
            
        # Enforce physical infrastructure boundaries
        new_servers = max(self.min_servers, min(self.max_servers, new_servers))
        
        return new_servers
