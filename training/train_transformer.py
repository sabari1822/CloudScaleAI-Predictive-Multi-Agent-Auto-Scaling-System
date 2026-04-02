"""
=====================================================
 Transformer Training Pipeline
 AI-Based Predictive Cloud Auto-Scaling Optimizer
=====================================================
 Trains the Temporal Fusion Transformer on traffic
 data for each cloud region. Saves trained models
 and generates predictions with confidence intervals.
=====================================================
"""

import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODEL_DIR, REGION_NAMES, TFT_CONFIG, TRAFFIC_COLUMN
from models.transformer_model import TrafficPredictor
from utils.data_loader import create_sequences, split_train_test
from utils.scaler import TrafficScaler


def train_transformer_for_region(region_name, traffic_data, scaler):
    """
    Train a TFT model for a single region.

    Args:
        region_name: Name of the cloud region
        traffic_data: Raw traffic values (numpy array)
        scaler: TrafficScaler instance

    Returns:
        dict with model, predictions, actuals, and confidence data
    """
    print(f"\n{'='*55}")
    print(f"  Training TFT for Region: {region_name}")
    print(f"{'='*55}")

    # Step 1: Normalize the traffic data
    scaled_data = scaler.fit_transform(traffic_data, region_name)

    # Step 2: Create windowed sequences
    X, y = create_sequences(scaled_data)
    print(f"[Train-TFT] Created {len(X)} sequences")

    # Step 3: Split into train/test sets
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    # Step 4: Initialize and train the TFT model
    predictor = TrafficPredictor()
    epoch_losses = predictor.train(X_train, y_train)

    # Step 5: Generate predictions with confidence intervals
    predictions = predictor.predict(X_test)

    # Step 6: Inverse transform predictions back to original scale
    pred_lower = scaler.inverse_transform(predictions["lower"], region_name)
    pred_median = scaler.inverse_transform(predictions["median"], region_name)
    pred_upper = scaler.inverse_transform(predictions["upper"], region_name)
    actual = scaler.inverse_transform(y_test.flatten(), region_name)

    # Step 7: Calculate confidence widths (uncertainty measure)
    confidence_widths = pred_upper - pred_lower

    # Step 8: Save the trained model
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, f"tft_{region_name}.pth")
    predictor.save_model(model_path)

    print(f"[Train-TFT] Region '{region_name}' complete:")
    print(f"  Median prediction MAE: {np.mean(np.abs(actual - pred_median)):.0f}")
    print(f"  Avg confidence width: {np.mean(confidence_widths):.0f}")

    return {
        "model": predictor,
        "predictions": {
            "lower": pred_lower,
            "median": pred_median,
            "upper": pred_upper,
        },
        "actual": actual,
        "confidence_widths": confidence_widths,
        "epoch_losses": epoch_losses,
        "y_test_scaled": y_test,
    }


def train_all_regions(regional_data):
    """
    Train TFT models for all cloud regions.

    Args:
        regional_data: dict mapping region_name to DataFrame

    Returns:
        dict mapping region_name to training results
    """
    scaler = TrafficScaler()
    results = {}

    for region_name in REGION_NAMES:
        if region_name in regional_data:
            traffic = regional_data[region_name][TRAFFIC_COLUMN].values
            results[region_name] = train_transformer_for_region(
                region_name, traffic, scaler
            )

    print(f"\n[Train-TFT] All {len(results)} regional models trained successfully!")
    return results, scaler
