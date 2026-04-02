"""
=====================================================
 Scaler Module
 AI-Based Predictive Cloud Auto-Scaling Optimizer
=====================================================
 Wrapper around MinMaxScaler for normalizing and
 denormalizing traffic data per cloud region.
=====================================================
"""

import numpy as np
from sklearn.preprocessing import MinMaxScaler


class TrafficScaler:
    """
    Handles normalization and inverse normalization of
    traffic data. Maintains separate scalers per region
    to preserve each region's unique traffic distribution.
    """

    def __init__(self):
        # Dictionary to store one scaler per region
        self.scalers = {}

    def fit_transform(self, data, region_name):
        """
        Fit the scaler on traffic data and transform it to [0, 1] range.

        Args:
            data: 1D numpy array of raw traffic values
            region_name: Name of the region (e.g., 'US', 'EU', 'Asia')

        Returns:
            Normalized numpy array scaled to [0, 1]
        """
        scaler = MinMaxScaler(feature_range=(0, 1))
        data_reshaped = data.reshape(-1, 1)
        scaled_data = scaler.fit_transform(data_reshaped)

        # Store the fitted scaler for later inverse transform
        self.scalers[region_name] = scaler

        print(f"[Scaler] Region '{region_name}': "
              f"min={data.min():.0f}, max={data.max():.0f} → scaled to [0, 1]")

        return scaled_data.flatten()

    def inverse_transform(self, data, region_name):
        """
        Convert normalized values back to original scale.

        Args:
            data: Normalized numpy array
            region_name: Name of the region

        Returns:
            Denormalized numpy array in original scale
        """
        if region_name not in self.scalers:
            raise ValueError(f"No scaler fitted for region '{region_name}'. "
                             f"Call fit_transform() first.")

        scaler = self.scalers[region_name]
        data_reshaped = np.array(data).reshape(-1, 1)
        original_data = scaler.inverse_transform(data_reshaped)

        return original_data.flatten()

    def get_scaler(self, region_name):
        """
        Get the fitted scaler for a specific region.

        Args:
            region_name: Name of the region

        Returns:
            Fitted MinMaxScaler instance
        """
        return self.scalers.get(region_name)
