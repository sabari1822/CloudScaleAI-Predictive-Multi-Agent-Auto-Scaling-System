"""
=====================================================
 Temporal Fusion Transformer Model
 AI-Based Predictive Cloud Auto-Scaling Optimizer
=====================================================
 Implements a simplified Temporal Fusion Transformer
 (TFT) using PyTorch for time-series forecasting.
 Outputs quantile predictions (10th, 50th, 90th)
 to provide confidence intervals for uncertainty-
 aware decision making.
=====================================================
"""

import torch
import torch.nn as nn
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TFT_CONFIG, SEQUENCE_LENGTH


# ====================================================
# Gated Residual Network (GRN)
# ====================================================
# Core building block of TFT that enables selective
# information flow through gating mechanisms.
class GatedResidualNetwork(nn.Module):
    """
    Gated Residual Network applies non-linear processing
    with a gating mechanism to control information flow.
    """

    def __init__(self, input_dim, hidden_dim, output_dim, dropout=0.1):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        self.gate = nn.Linear(hidden_dim, output_dim)
        self.sigmoid = nn.Sigmoid()
        self.layer_norm = nn.LayerNorm(output_dim)

        # Skip connection: match dimensions if needed
        if input_dim != output_dim:
            self.skip = nn.Linear(input_dim, output_dim)
        else:
            self.skip = None

    def forward(self, x):
        # Skip connection
        residual = self.skip(x) if self.skip is not None else x

        # Non-linear processing
        hidden = self.elu(self.fc1(x))
        hidden = self.dropout(hidden)

        # Gating mechanism — controls what information passes through
        output = self.fc2(hidden)
        gate = self.sigmoid(self.gate(hidden))

        # Apply gate and add residual connection
        gated_output = gate * output
        return self.layer_norm(gated_output + residual)


# ====================================================
# Temporal Fusion Transformer Architecture
# ====================================================
class TemporalFusionTransformer(nn.Module):
    """
    Simplified Temporal Fusion Transformer for time-series
    traffic prediction with quantile outputs.

    Architecture:
      1. Input embedding layer (Linear projection)
      2. Positional encoding
      3. GRN-based variable selection
      4. Multi-head self-attention encoder
      5. GRN post-attention processing
      6. Quantile output heads (10%, 50%, 90%)
    """

    def __init__(self, input_dim=1, d_model=None, n_heads=None,
                 n_layers=None, d_ff=None, dropout=None, quantiles=None):
        super().__init__()

        # Load defaults from config if not provided
        self.d_model = d_model or TFT_CONFIG["d_model"]
        self.n_heads = n_heads or TFT_CONFIG["n_heads"]
        self.n_layers = n_layers or TFT_CONFIG["n_encoder_layers"]
        self.d_ff = d_ff or TFT_CONFIG["d_ff"]
        self.dropout_rate = dropout or TFT_CONFIG["dropout"]
        self.quantiles = quantiles or TFT_CONFIG["quantiles"]

        # Input embedding: project raw features to d_model dimensions
        self.input_embedding = nn.Linear(input_dim, self.d_model)

        # Positional encoding to capture temporal order
        self.positional_encoding = nn.Parameter(
            torch.randn(1, SEQUENCE_LENGTH, self.d_model) * 0.1
        )

        # Variable selection via GRN
        self.variable_selection = GatedResidualNetwork(
            self.d_model, self.d_ff, self.d_model, self.dropout_rate
        )

        # Transformer encoder with multi-head self-attention
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=self.d_ff,
            dropout=self.dropout_rate,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=self.n_layers
        )

        # Post-attention GRN for further non-linear processing
        self.post_attention_grn = GatedResidualNetwork(
            self.d_model, self.d_ff, self.d_model, self.dropout_rate
        )

        # Quantile output heads — one linear layer per quantile
        # This enables uncertainty estimation through prediction intervals
        self.quantile_heads = nn.ModuleList([
            nn.Linear(self.d_model, 1) for _ in self.quantiles
        ])

    def forward(self, x):
        """
        Forward pass through the TFT.

        Args:
            x: Input tensor of shape (batch, sequence_length, 1)

        Returns:
            List of quantile predictions, each of shape (batch, 1)
        """
        # Step 1: Embed input features
        embedded = self.input_embedding(x)

        # Step 2: Add positional encoding
        embedded = embedded + self.positional_encoding[:, :x.size(1), :]

        # Step 3: Variable selection through GRN
        selected = self.variable_selection(embedded)

        # Step 4: Self-attention encoder
        attended = self.transformer_encoder(selected)

        # Step 5: Post-attention processing
        processed = self.post_attention_grn(attended)

        # Step 6: Take the last time step's output for prediction
        final_output = processed[:, -1, :]

        # Step 7: Generate quantile predictions
        quantile_outputs = [head(final_output) for head in self.quantile_heads]

        return quantile_outputs


# ====================================================
# Quantile Loss Function
# ====================================================
class QuantileLoss(nn.Module):
    """
    Quantile loss (pinball loss) for training the TFT
    to output calibrated prediction intervals.

    For quantile q:
      - If actual > predicted: loss = q * |actual - predicted|
      - If actual < predicted: loss = (1-q) * |predicted - actual|
    """

    def __init__(self, quantiles=None):
        super().__init__()
        self.quantiles = quantiles or TFT_CONFIG["quantiles"]

    def forward(self, predictions, targets):
        """
        Calculate the combined quantile loss across all quantiles.

        Args:
            predictions: List of quantile prediction tensors
            targets: Actual target values

        Returns:
            Scalar loss value
        """
        losses = []
        for i, q in enumerate(self.quantiles):
            pred = predictions[i]
            errors = targets - pred
            # Pinball loss: asymmetric penalty based on quantile
            loss = torch.max(q * errors, (q - 1) * errors)
            losses.append(loss.mean())

        return sum(losses) / len(losses)


# ====================================================
# Model Wrapper for Training and Prediction
# ====================================================
class TrafficPredictor:
    """
    High-level wrapper that manages the TFT model lifecycle:
    training, prediction, and confidence interval generation.
    """

    def __init__(self, device=None):
        # Auto-detect device (GPU if available, else CPU)
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = TemporalFusionTransformer().to(self.device)
        self.criterion = QuantileLoss()
        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=TFT_CONFIG["learning_rate"]
        )
        print(f"[TFT] Model initialized on device: {self.device}")

    def train(self, X_train, y_train, epochs=None, batch_size=None):
        """
        Train the Temporal Fusion Transformer model.

        Args:
            X_train: Training input sequences (numpy array)
            y_train: Training targets (numpy array)
            epochs: Number of training epochs
            batch_size: Mini-batch size

        Returns:
            List of epoch losses for monitoring
        """
        epochs = epochs or TFT_CONFIG["epochs"]
        batch_size = batch_size or TFT_CONFIG["batch_size"]

        # Convert numpy arrays to PyTorch tensors
        X_tensor = torch.FloatTensor(X_train).to(self.device)
        y_tensor = torch.FloatTensor(y_train).reshape(-1, 1).to(self.device)

        # Create a DataLoader for mini-batch training
        dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
        loader = torch.utils.data.DataLoader(
            dataset, batch_size=batch_size, shuffle=True
        )

        self.model.train()
        epoch_losses = []

        print(f"[TFT] Training for {epochs} epochs...")
        for epoch in range(epochs):
            total_loss = 0
            num_batches = 0

            for batch_X, batch_y in loader:
                # Forward pass
                quantile_preds = self.model(batch_X)

                # Calculate quantile loss
                loss = self.criterion(quantile_preds, batch_y)

                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()
                num_batches += 1

            avg_loss = total_loss / num_batches
            epoch_losses.append(avg_loss)

            if (epoch + 1) % 5 == 0 or epoch == 0:
                print(f"  Epoch [{epoch+1}/{epochs}] Loss: {avg_loss:.6f}")

        print(f"[TFT] Training complete. Final loss: {epoch_losses[-1]:.6f}")
        return epoch_losses

    def predict(self, X_test):
        """
        Generate predictions with confidence intervals.

        Args:
            X_test: Test input sequences (numpy array)

        Returns:
            dict with 'lower', 'median', 'upper' numpy arrays
        """
        self.model.eval()
        X_tensor = torch.FloatTensor(X_test).to(self.device)

        with torch.no_grad():
            quantile_preds = self.model(X_tensor)

        # Extract quantile predictions (10th, 50th, 90th percentiles)
        predictions = {
            "lower": quantile_preds[0].cpu().numpy().flatten(),   # 10th percentile
            "median": quantile_preds[1].cpu().numpy().flatten(),  # 50th percentile
            "upper": quantile_preds[2].cpu().numpy().flatten(),   # 90th percentile
        }

        return predictions

    def get_confidence_width(self, predictions):
        """
        Calculate the width of the confidence interval.
        Wider intervals indicate higher uncertainty.

        Args:
            predictions: dict from predict() method

        Returns:
            Numpy array of confidence widths
        """
        return predictions["upper"] - predictions["lower"]

    def save_model(self, filepath):
        """Save the trained model weights to disk."""
        torch.save(self.model.state_dict(), filepath)
        print(f"[TFT] Model saved to: {filepath}")

    def load_model(self, filepath):
        """Load pre-trained model weights from disk."""
        self.model.load_state_dict(
            torch.load(filepath, map_location=self.device)
        )
        print(f"[TFT] Model loaded from: {filepath}")
