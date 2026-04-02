"""
=====================================================
 Anomaly Detector Module
 AI-Based Predictive Cloud Auto-Scaling Optimizer
=====================================================
 Uses Isolation Forest to detect anomalous workload
 spikes in the workload data. Anomaly flags are fed
 to the RL environment to enable emergency scaling
 actions during unexpected workload surges.
=====================================================
"""

import numpy as np
from sklearn.ensemble import IsolationForest
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ANOMALY_CONFIG


class TrafficAnomalyDetector:
    """
    Detects anomalous workload patterns using Isolation Forest.

    Isolation Forest works by randomly partitioning data points.
    Anomalies (outliers) are isolated in fewer partitions because
    they differ significantly from the majority of the data.
    """

    def __init__(self, contamination=None, n_estimators=None):
        """
        Initialize the anomaly detector.

        Args:
            contamination: Expected fraction of anomalies (0.0 to 0.5)
            n_estimators: Number of isolation trees
        """
        self.contamination = contamination or ANOMALY_CONFIG["contamination"]
        self.n_estimators = n_estimators or ANOMALY_CONFIG["n_estimators"]

        # Initialize Isolation Forest model
        self.model = IsolationForest(
            contamination=self.contamination,
            n_estimators=self.n_estimators,
            random_state=ANOMALY_CONFIG["random_state"],
            n_jobs=-1  # Use all CPU cores for faster training
        )

        self.is_fitted = False
        print(f"[AnomalyDetector] Initialized with contamination={self.contamination}, "
              f"n_estimators={self.n_estimators}")

    def fit(self, workload_data):
        """
        Train the Isolation Forest on historical workload data.

        We create multiple features from the raw workload to
        improve anomaly detection accuracy:
          - Raw workload value
          - Rolling mean (smoothed trend)
          - Rolling standard deviation (volatility)
          - Rate of change (workload acceleration)

        Args:
            workload_data: 1D numpy array of workload values
        """
        # Build feature matrix for richer anomaly detection
        features = self._extract_features(workload_data)

        # Fit the Isolation Forest model
        self.model.fit(features)
        self.is_fitted = True

        # Count anomalies in training data for summary
        labels = self.model.predict(features)
        n_anomalies = np.sum(labels == -1)
        pct = (n_anomalies / len(labels)) * 100

        print(f"[AnomalyDetector] Fitted on {len(workload_data)} samples")
        print(f"[AnomalyDetector] Detected {n_anomalies} anomalies ({pct:.1f}%)")

    def detect(self, traffic_data):
        """
        Detect anomalies in workload data.

        Args:
            traffic_data: 1D numpy array of workload values

        Returns:
            dict with:
              - flags: Binary array (1=anomaly, 0=normal)
              - scores: Anomaly scores (lower = more anomalous)
              - indices: Indices of anomalous points
        """
        if not self.is_fitted:
            raise RuntimeError("Anomaly detector not fitted. Call fit() first.")

        features = self._extract_features(traffic_data)

        # Predict: -1 = anomaly, 1 = normal
        raw_labels = self.model.predict(features)

        # Get anomaly scores (negative = more anomalous)
        scores = self.model.decision_function(features)

        # Convert to binary flags: 1 = anomaly, 0 = normal
        flags = (raw_labels == -1).astype(int)

        # Get indices of anomalous points
        anomaly_indices = np.where(flags == 1)[0]

        n_anomalies = int(flags.sum())
        print(f"[AnomalyDetector] Found {n_anomalies} anomalies "
              f"in {len(traffic_data)} samples")

        return {
            "flags": flags,
            "scores": scores,
            "indices": anomaly_indices,
            "count": n_anomalies,
        }

    def _extract_features(self, traffic_data):
        """
        Extract multi-dimensional features from raw traffic
        for more accurate anomaly detection.

        Features:
          1. Raw traffic value
          2. Rolling mean (window=5) — captures trend
          3. Rolling std (window=5) — captures volatility
          4. Rate of change — captures sudden spikes

        Args:
            traffic_data: 1D numpy array

        Returns:
            2D numpy array of shape (n_samples, 4)
        """
        traffic = np.array(traffic_data, dtype=float)

        # Feature 1: Raw traffic values
        raw = traffic.copy()

        # Feature 2: Rolling mean (captures trend)
        window = 5
        rolling_mean = np.convolve(
            traffic, np.ones(window) / window, mode='same'
        )

        # Feature 3: Rolling standard deviation (captures volatility)
        rolling_std = np.array([
            np.std(traffic[max(0, i - window):i + 1])
            for i in range(len(traffic))
        ])

        # Feature 4: Rate of change (captures sudden spikes)
        rate_of_change = np.diff(traffic, prepend=traffic[0])

        # Stack all features into a 2D matrix
        features = np.column_stack([
            raw, rolling_mean, rolling_std, rate_of_change
        ])

        return features

    def get_anomaly_summary(self, traffic_data, flags):
        """
        Generate a summary report of detected anomalies.

        Args:
            traffic_data: Original traffic values
            flags: Binary anomaly flags

        Returns:
            dict with summary statistics
        """
        anomaly_values = traffic_data[flags == 1]
        normal_values = traffic_data[flags == 0]

        return {
            "total_points": len(traffic_data),
            "anomaly_count": int(flags.sum()),
            "anomaly_percentage": float(flags.mean() * 100),
            "anomaly_mean_workload": float(anomaly_values.mean()) if len(anomaly_values) > 0 else 0,
            "normal_mean_workload": float(normal_values.mean()) if len(normal_values) > 0 else 0,
            "anomaly_max_workload": float(anomaly_values.max()) if len(anomaly_values) > 0 else 0,
        }
