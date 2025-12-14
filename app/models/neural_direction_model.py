"""Neural network model for direction prediction with LSTM and Attention."""

import numpy as np
import pandas as pd
from typing import Optional, Dict, Any, Tuple
import joblib
from sklearn.preprocessing import StandardScaler

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import Dataset, DataLoader
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None
    nn = None
    Dataset = object  # Fallback base class
    DataLoader = None

from app.models.base_model import BaseModel


if TORCH_AVAILABLE:
    class TimeSeriesDataset(Dataset):
        """Dataset for time series sequences."""
        
        def __init__(self, sequences: np.ndarray, targets: np.ndarray):
            self.sequences = torch.FloatTensor(sequences)
            self.targets = torch.LongTensor(targets)
        
        def __len__(self):
            return len(self.sequences)
        
        def __getitem__(self, idx):
            return self.sequences[idx], self.targets[idx]
else:
    # Placeholder class if PyTorch is not available
    class TimeSeriesDataset:
        """Placeholder for TimeSeriesDataset when PyTorch is not available."""
        pass


if TORCH_AVAILABLE:
    class TemporalAttention(nn.Module):
        """Multi-head self-attention for temporal sequences."""
        
        def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.1):
            super().__init__()
            assert d_model % n_heads == 0, "d_model must be divisible by n_heads"
            
            self.d_model = d_model
            self.n_heads = n_heads
            self.d_k = d_model // n_heads
            
            self.w_q = nn.Linear(d_model, d_model)
            self.w_k = nn.Linear(d_model, d_model)
            self.w_v = nn.Linear(d_model, d_model)
            self.w_o = nn.Linear(d_model, d_model)
            
            self.dropout = nn.Dropout(dropout)
            self.layer_norm = nn.LayerNorm(d_model)
        
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            batch_size, seq_len, d_model = x.size()
            residual = x
            
            # Multi-head attention
            Q = self.w_q(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
            K = self.w_k(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
            V = self.w_v(x).view(batch_size, seq_len, self.n_heads, self.d_k).transpose(1, 2)
            
            scores = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.d_k)
            attn_weights = torch.softmax(scores, dim=-1)
            attn_weights = self.dropout(attn_weights)
            
            attn_output = torch.matmul(attn_weights, V)
            attn_output = attn_output.transpose(1, 2).contiguous().view(
                batch_size, seq_len, d_model
            )
            
            output = self.w_o(attn_output)
            output = self.dropout(output)
            output = self.layer_norm(output + residual)
            
            return output
    
    class NeuralDirectionModelArchitecture(nn.Module):
        """Neural network architecture for direction prediction."""
        
        def __init__(
            self,
            input_dim: int,
            hidden_dim: int = 128,
            num_layers: int = 2,
            n_heads: int = 8,
            dropout: float = 0.2,
            sequence_length: int = 24
        ):
            super().__init__()
            
            self.hidden_dim = hidden_dim
            self.num_layers = num_layers
            self.sequence_length = sequence_length
            
            # Input projection
            self.input_proj = nn.Linear(input_dim, hidden_dim)
            
            # LSTM encoder
            self.lstm = nn.LSTM(
                hidden_dim,
                hidden_dim,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0,
                bidirectional=False
            )
            
            # Attention mechanism
            self.attention = TemporalAttention(hidden_dim, n_heads=n_heads, dropout=dropout)
            
            # Feature fusion
            self.fusion = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.LayerNorm(hidden_dim)
            )
            
            # Direction prediction head
            self.direction_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 2, 3)  # 3 classes: buy, sell, hold
            )
            
            # Confidence head
            self.confidence_head = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 4),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim // 4, 1),
                nn.Sigmoid()  # Confidence between 0 and 1
            )
        
        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            Forward pass.
            
            Args:
                x: Input tensor of shape (batch_size, sequence_length, input_dim)
                
            Returns:
                Tuple of (direction_logits, confidence)
            """
            # Input projection
            x = self.input_proj(x)
            
            # LSTM encoding
            lstm_out, _ = self.lstm(x)
            
            # Attention
            attn_out = self.attention(lstm_out)
            
            # Use last timestep for prediction
            last_hidden = attn_out[:, -1, :]
            
            # Feature fusion
            fused = self.fusion(last_hidden)
            
            # Direction prediction
            direction_logits = self.direction_head(fused)
            
            # Confidence estimation
            confidence = self.confidence_head(fused)
            
            return direction_logits, confidence
else:
    # Placeholder classes if PyTorch is not available
    TemporalAttention = None
    NeuralDirectionModelArchitecture = None


class NeuralDirectionModel(BaseModel):
    """Neural network model for direction prediction."""
    
    def __init__(
        self,
        sequence_length: int = 24,
        hidden_dim: int = 128,
        num_layers: int = 2,
        n_heads: int = 8,
        dropout: float = 0.2,
        learning_rate: float = 1e-4,
        batch_size: int = 32,
        epochs: int = 50,
        device: Optional[str] = None,
        **kwargs
    ):
        """Initialize neural direction model.
        
        Args:
            sequence_length: Length of input sequences
            hidden_dim: Hidden dimension for LSTM and attention
            num_layers: Number of LSTM layers
            n_heads: Number of attention heads
            dropout: Dropout rate
            learning_rate: Learning rate for optimizer
            batch_size: Batch size for training
            epochs: Number of training epochs
            device: Device to use ('cuda' or 'cpu')
        """
        super().__init__(**kwargs)
        
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for NeuralDirectionModel")
        
        self.sequence_length = sequence_length
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.n_heads = n_heads
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        
        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        self.scaler = StandardScaler()
        self.model = None
        self.input_dim = None
        
        # Training history
        self.train_history = {
            "train_loss": [],
            "val_loss": [],
            "train_acc": [],
            "val_acc": []
        }
    
    def _create_sequences(
        self,
        X: np.ndarray,
        y: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Create sequences for LSTM input.
        
        Args:
            X: Feature array of shape (n_samples, n_features)
            y: Target array (optional)
            
        Returns:
            Tuple of (sequences, targets) where sequences is (n_samples, seq_len, n_features)
        """
        sequences = []
        targets = [] if y is not None else None
        
        for i in range(self.sequence_length, len(X)):
            seq = X[i - self.sequence_length:i]
            sequences.append(seq)
            if y is not None:
                targets.append(y[i])
        
        sequences = np.array(sequences)
        if targets is not None:
            targets = np.array(targets)
        
        return sequences, targets
    
    def train(
        self,
        X: pd.DataFrame,
        y: Optional[pd.DataFrame] = None,
        profit_targets: Optional[pd.DataFrame] = None,
        validation_split: float = 0.2,
        **kwargs
    ) -> None:
        """Train the neural network model.
        
        Args:
            X: Feature matrix
            y: Target labels (optional)
            profit_targets: DataFrame with profit_buy, profit_sell, profit_hold columns
                          (used to derive direction labels if y is not provided)
            validation_split: Fraction of data to use for validation
        """
        if profit_targets is None and y is None:
            raise ValueError("Either y or profit_targets must be provided")
        
        self.feature_columns = list(X.columns)
        X_array = X.values
        
        # Create direction labels from profit targets if needed
        if y is None:
            # Convert profit targets to direction labels
            # Direction is the action with maximum profit
            best_action = profit_targets.idxmax(axis=1).str.replace("profit_", "")
            # Map to indices: buy=0, sell=1, hold=2
            direction_map = {"buy": 0, "sell": 1, "hold": 2}
            y_array = np.array([direction_map.get(action, 2) for action in best_action])
        else:
            # Convert y to numpy array and map to indices
            if isinstance(y, pd.DataFrame):
                y_array = y.values.flatten()
            else:
                y_array = np.array(y)
            
            # Map labels to indices if they're strings
            if y_array.dtype == object:
                direction_map = {"buy": 0, "sell": 1, "hold": 2}
                y_array = np.array([direction_map.get(str(label), 2) for label in y_array])
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X_array)
        
        # Create sequences
        X_seq, y_seq = self._create_sequences(X_scaled, y_array)
        
        if len(X_seq) == 0:
            raise ValueError(f"Not enough data to create sequences. Need at least {self.sequence_length + 1} samples")
        
        # Split train/validation
        split_idx = int(len(X_seq) * (1 - validation_split))
        X_train = X_seq[:split_idx]
        X_val = X_seq[split_idx:]
        y_train = y_seq[:split_idx]
        y_val = y_seq[split_idx:]
        
        # Initialize model
        self.input_dim = X_seq.shape[2]
        self.model = NeuralDirectionModelArchitecture(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            n_heads=self.n_heads,
            dropout=self.dropout,
            sequence_length=self.sequence_length
        ).to(self.device)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=1e-5
        )
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=self.epochs,
            eta_min=1e-6
        )
        
        # Create data loaders
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for training")
        train_dataset = TimeSeriesDataset(X_train, y_train)
        val_dataset = TimeSeriesDataset(X_val, y_val)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False)
        
        # Training loop
        best_val_loss = float('inf')
        patience = 10
        patience_counter = 0
        
        for epoch in range(self.epochs):
            # Training
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            for batch_X, batch_y in train_loader:
                batch_X = batch_X.to(self.device)
                batch_y = batch_y.to(self.device)
                
                optimizer.zero_grad()
                logits, confidence = self.model(batch_X)
                loss = criterion(logits, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(logits.data, 1)
                train_total += batch_y.size(0)
                train_correct += (predicted == batch_y).sum().item()
            
            # Validation
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                for batch_X, batch_y in val_loader:
                    batch_X = batch_X.to(self.device)
                    batch_y = batch_y.to(self.device)
                    
                    logits, confidence = self.model(batch_X)
                    loss = criterion(logits, batch_y)
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(logits.data, 1)
                    val_total += batch_y.size(0)
                    val_correct += (predicted == batch_y).sum().item()
            
            train_loss /= len(train_loader)
            val_loss /= len(val_loader)
            train_acc = train_correct / train_total if train_total > 0 else 0.0
            val_acc = val_correct / val_total if val_total > 0 else 0.0
            
            self.train_history["train_loss"].append(train_loss)
            self.train_history["val_loss"].append(val_loss)
            self.train_history["train_acc"].append(train_acc)
            self.train_history["val_acc"].append(val_acc)
            
            scheduler.step()
            
            # Early stopping
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch + 1}")
                    break
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch + 1}/{self.epochs}: "
                      f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}, "
                      f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")
        
        self.is_trained = True
        print("Training completed!")
    
    def predict_direction(
        self,
        X: pd.DataFrame,
        return_confidence: bool = False
    ) -> np.ndarray:
        """Predict direction for each sample.
        
        Args:
            X: Feature matrix
            return_confidence: Whether to return confidence scores
            
        Returns:
            Array of predicted directions ('buy', 'sell', 'hold') or tuple with confidence
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        X_array = X[self.feature_columns].values
        X_scaled = self.scaler.transform(X_array)
        
        # Create sequences (pad if necessary)
        if len(X_scaled) < self.sequence_length:
            # Pad with first value
            padding = np.tile(X_scaled[0:1], (self.sequence_length - len(X_scaled), 1))
            X_scaled = np.vstack([padding, X_scaled])
        
        X_seq, _ = self._create_sequences(X_scaled)
        
        if len(X_seq) == 0:
            # Single prediction with padding
            if len(X_scaled) < self.sequence_length:
                padding = np.tile(X_scaled[0:1], (self.sequence_length - len(X_scaled), 1))
                X_seq = np.vstack([padding, X_scaled])[np.newaxis, :, :]
            else:
                X_seq = X_scaled[-self.sequence_length:][np.newaxis, :, :]
        
        # Predict
        self.model.eval()
        X_tensor = torch.FloatTensor(X_seq).to(self.device)
        
        with torch.no_grad():
            logits, confidence = self.model(X_tensor)
            _, predicted = torch.max(logits, 1)
            predicted = predicted.cpu().numpy()
            confidence = confidence.cpu().numpy().flatten()
        
        # Map indices to labels
        direction_map = {0: "buy", 1: "sell", 2: "hold"}
        directions = np.array([direction_map[idx] for idx in predicted])
        
        # If original X was shorter than sequence_length, return single prediction
        if len(X) < self.sequence_length:
            directions = directions[-1:]
            confidence = confidence[-1:]
        
        if return_confidence:
            return directions, confidence
        return directions
    
    def predict_profit(self, X: pd.DataFrame) -> pd.DataFrame:
        """Predict expected profit for each action.
        
        This method converts direction predictions to profit estimates.
        
        Args:
            X: Feature matrix
            
        Returns:
            DataFrame with columns: profit_buy, profit_sell, profit_hold
        """
        directions, confidence = self.predict_direction(X, return_confidence=True)
        
        # Convert direction predictions to profit estimates
        # Use confidence as a proxy for expected profit magnitude
        profits = pd.DataFrame(index=X.index)
        profits["profit_buy"] = 0.0
        profits["profit_sell"] = 0.0
        profits["profit_hold"] = 0.0
        
        for i, (direction, conf) in enumerate(zip(directions, confidence)):
            # Set profit for predicted direction based on confidence
            # Higher confidence = higher expected profit
            profit_value = conf * 0.05  # Scale confidence to reasonable profit range (0-5%)
            
            if direction == "buy":
                profits.iloc[i, profits.columns.get_loc("profit_buy")] = profit_value
            elif direction == "sell":
                profits.iloc[i, profits.columns.get_loc("profit_sell")] = profit_value
            else:
                profits.iloc[i, profits.columns.get_loc("profit_hold")] = 0.0
        
        return profits
    
    def get_confidence(self, X: pd.DataFrame) -> np.ndarray:
        """Get confidence scores for predictions.
        
        Args:
            X: Feature matrix
            
        Returns:
            Array of confidence scores (0-1)
        """
        _, confidence = self.predict_direction(X, return_confidence=True)
        return confidence
    
    def incremental_update(
        self,
        X_new: pd.DataFrame,
        y_new: Optional[pd.DataFrame] = None,
        profit_targets_new: Optional[pd.DataFrame] = None
    ) -> None:
        """Update model with new data (fine-tuning).
        
        Args:
            X_new: New feature data
            y_new: New labels (optional)
            profit_targets_new: New profit targets (optional)
        """
        if not self.is_trained:
            raise ValueError("Model must be trained before incremental update")
        
        # Fine-tune on new data with lower learning rate
        original_lr = self.learning_rate
        self.learning_rate = original_lr * 0.1
        
        try:
            self.train(
                X_new,
                y=y_new,
                profit_targets=profit_targets_new,
                validation_split=0.2,
                epochs=10  # Fewer epochs for fine-tuning
            )
        finally:
            self.learning_rate = original_lr
    
    def get_feature_importance(self) -> Optional[Dict[str, float]]:
        """Neural networks don't provide direct feature importance."""
        # Could implement permutation importance or gradient-based importance
        return None
    
    def save(self, path: str) -> None:
        """Save model to file."""
        if not self.is_trained:
            raise ValueError("Model must be trained before saving")
        
        model_data = {
            "model_state_dict": self.model.state_dict(),
            "scaler": self.scaler,
            "feature_columns": self.feature_columns,
            "is_trained": self.is_trained,
            "input_dim": self.input_dim,
            "sequence_length": self.sequence_length,
            "hidden_dim": self.hidden_dim,
            "num_layers": self.num_layers,
            "n_heads": self.n_heads,
            "dropout": self.dropout,
            "train_history": self.train_history,
            "device": str(self.device)
        }
        joblib.dump(model_data, path)
    
    def load(self, path: str) -> None:
        """Load model from file."""
        model_data = joblib.load(path)
        
        self.scaler = model_data["scaler"]
        self.feature_columns = model_data["feature_columns"]
        self.is_trained = model_data["is_trained"]
        self.input_dim = model_data["input_dim"]
        self.sequence_length = model_data["sequence_length"]
        self.hidden_dim = model_data["hidden_dim"]
        self.num_layers = model_data["num_layers"]
        self.n_heads = model_data["n_heads"]
        self.dropout = model_data["dropout"]
        self.train_history = model_data.get("train_history", {})
        
        device_str = model_data.get("device", "cpu")
        self.device = torch.device(device_str)
        
        # Reinitialize model
        self.model = NeuralDirectionModelArchitecture(
            input_dim=self.input_dim,
            hidden_dim=self.hidden_dim,
            num_layers=self.num_layers,
            n_heads=self.n_heads,
            dropout=self.dropout,
            sequence_length=self.sequence_length
        ).to(self.device)
        
        # Load state dict
        self.model.load_state_dict(model_data["model_state_dict"])
        self.model.eval()
