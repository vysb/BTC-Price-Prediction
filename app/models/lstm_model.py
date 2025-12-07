"""LSTM model for profit prediction using time series."""

import numpy as np
import pandas as pd
from typing import Optional, Dict
import joblib
from sklearn.preprocessing import MinMaxScaler

try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    from tensorflow.keras.optimizers import Adam
    TENSORFLOW_AVAILABLE = True
    KerasModel = keras.Model
except ImportError:
    TENSORFLOW_AVAILABLE = False
    KerasModel = None
    # Don't print warning here, let it fail gracefully when model is instantiated


from app.models.base_model import BaseModel


class LSTMModel(BaseModel):
    """LSTM model for predicting profit using time series sequences."""
    
    def __init__(
        self,
        sequence_length: int = 24,
        lstm_units: int = 50,
        dropout: float = 0.2,
        learning_rate: float = 0.001,
        epochs: int = 50,
        batch_size: int = 32,
        **kwargs
    ):
        """Initialize LSTM model."""
        super().__init__(**kwargs)
        
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required for LSTM model")
        
        self.sequence_length = sequence_length
        self.lstm_units = lstm_units
        self.dropout = dropout
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        
        self.scaler = MinMaxScaler()
        self.model_buy = None
        self.model_sell = None
        self.model_hold = None
    
    def _create_sequences(self, data: np.ndarray) -> tuple:
        """Create sequences for LSTM input."""
        X, y = [], []
        for i in range(self.sequence_length, len(data)):
            X.append(data[i - self.sequence_length:i])
            y.append(data[i])
        return np.array(X), np.array(y)
    
    def _create_model(self, input_shape: tuple):
        """Create LSTM model architecture."""
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required for LSTM model")
        
        model = Sequential([
            LSTM(self.lstm_units, return_sequences=True, input_shape=input_shape),
            Dropout(self.dropout),
            LSTM(self.lstm_units, return_sequences=False),
            Dropout(self.dropout),
            Dense(1)
        ])
        
        model.compile(
            optimizer=Adam(learning_rate=self.learning_rate),
            loss="mse",
            metrics=["mae"]
        )
        
        return model
    
    def train(
        self,
        X: pd.DataFrame,
        y: Optional[pd.DataFrame] = None,
        profit_targets: Optional[pd.DataFrame] = None,
        validation_split: float = 0.2,
        **kwargs
    ) -> None:
        """Train LSTM models for each action."""
        if profit_targets is None:
            raise ValueError("profit_targets must be provided for training")
        
        required_cols = ["profit_buy", "profit_sell", "profit_hold"]
        for col in required_cols:
            if col not in profit_targets.columns:
                raise ValueError(f"profit_targets must contain {col}")
        
        self.feature_columns = list(X.columns)
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X.values)
        
        # Split data
        split_idx = int(len(X_scaled) * (1 - validation_split))
        X_train = X_scaled[:split_idx]
        X_val = X_scaled[split_idx:]
        
        profit_train = profit_targets.iloc[:split_idx]
        profit_val = profit_targets.iloc[split_idx:]
        
        # Create sequences
        X_train_seq, y_train_buy = self._create_sequences(
            np.column_stack([X_train, profit_train["profit_buy"].values])
        )
        X_val_seq, y_val_buy = self._create_sequences(
            np.column_stack([X_val, profit_val["profit_buy"].values])
        )
        
        # Train buy model
        print("Training LSTM buy model...")
        self.model_buy = self._create_model((X_train_seq.shape[1], X_train_seq.shape[2] - 1))
        self.model_buy.fit(
            X_train_seq[:, :, :-1],  # Exclude target from input
            y_train_buy[:, -1],  # Only profit target
            validation_data=(X_val_seq[:, :, :-1], y_val_buy[:, -1]),
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=1
        )
        
        # Similar for sell and hold
        _, y_train_sell = self._create_sequences(
            np.column_stack([X_train, profit_train["profit_sell"].values])
        )
        _, y_val_sell = self._create_sequences(
            np.column_stack([X_val, profit_val["profit_sell"].values])
        )
        
        print("Training LSTM sell model...")
        self.model_sell = self._create_model((X_train_seq.shape[1], X_train_seq.shape[2] - 1))
        self.model_sell.fit(
            X_train_seq[:, :, :-1],
            y_train_sell[:, -1],
            validation_data=(X_val_seq[:, :, :-1], y_val_sell[:, -1]),
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=1
        )
        
        _, y_train_hold = self._create_sequences(
            np.column_stack([X_train, profit_train["profit_hold"].values])
        )
        _, y_val_hold = self._create_sequences(
            np.column_stack([X_val, profit_val["profit_hold"].values])
        )
        
        print("Training LSTM hold model...")
        self.model_hold = self._create_model((X_train_seq.shape[1], X_train_seq.shape[2] - 1))
        self.model_hold.fit(
            X_train_seq[:, :, :-1],
            y_train_hold[:, -1],
            validation_data=(X_val_seq[:, :, :-1], y_val_hold[:, -1]),
            epochs=self.epochs,
            batch_size=self.batch_size,
            verbose=1
        )
        
        self.is_trained = True
        print("LSTM training completed")
    
    def predict_profit(self, X: pd.DataFrame) -> pd.DataFrame:
        """Predict expected profit for each action."""
        if not self.is_trained:
            raise ValueError("Model must be trained before prediction")
        
        X_scaled = self.scaler.transform(X[self.feature_columns].values)
        
        # Create sequences
        if len(X_scaled) < self.sequence_length:
            # Pad with zeros if not enough data
            padding = np.zeros((self.sequence_length - len(X_scaled), X_scaled.shape[1]))
            X_scaled = np.vstack([padding, X_scaled])
        
        X_seq = []
        for i in range(self.sequence_length, len(X_scaled) + 1):
            X_seq.append(X_scaled[i - self.sequence_length:i])
        X_seq = np.array(X_seq)
        
        # Predict
        profit_buy = self.model_buy.predict(X_seq, verbose=0).flatten()
        profit_sell = self.model_sell.predict(X_seq, verbose=0).flatten()
        profit_hold = self.model_hold.predict(X_seq, verbose=0).flatten()
        
        # If we padded, adjust predictions
        if len(profit_buy) > len(X):
            profit_buy = profit_buy[-len(X):]
            profit_sell = profit_sell[-len(X):]
            profit_hold = profit_hold[-len(X):]
        
        return pd.DataFrame({
            "profit_buy": profit_buy,
            "profit_sell": profit_sell,
            "profit_hold": profit_hold
        })
    
    def incremental_update(
        self,
        X_new: pd.DataFrame,
        y_new: Optional[pd.DataFrame] = None,
        profit_targets_new: Optional[pd.DataFrame] = None
    ) -> None:
        """Update model with new data (retrain on combined data)."""
        # For LSTM, incremental update means retraining on all data
        # This is a simplified version - in production, you'd want to
        # maintain a buffer of recent data
        print("LSTM incremental update: retraining recommended")
        # Note: Full retraining is needed for LSTM
    
    def get_feature_importance(self) -> Dict[str, float]:
        """LSTM doesn't provide direct feature importance."""
        # Could use attention mechanisms or permutation importance
        return {}
    
    def save(self, path: str) -> None:
        """Save model to file."""
        model_data = {
            "model_buy": self.model_buy,
            "model_sell": self.model_sell,
            "model_hold": self.model_hold,
            "scaler": self.scaler,
            "feature_columns": self.feature_columns,
            "is_trained": self.is_trained,
            "sequence_length": self.sequence_length,
            "params": {
                "lstm_units": self.lstm_units,
                "dropout": self.dropout,
                "learning_rate": self.learning_rate,
                "epochs": self.epochs,
                "batch_size": self.batch_size
            }
        }
        joblib.dump(model_data, path)
    
    def load(self, path: str) -> None:
        """Load model from file."""
        model_data = joblib.load(path)
        self.model_buy = model_data["model_buy"]
        self.model_sell = model_data["model_sell"]
        self.model_hold = model_data["model_hold"]
        self.scaler = model_data["scaler"]
        self.feature_columns = model_data["feature_columns"]
        self.is_trained = model_data["is_trained"]
        self.sequence_length = model_data.get("sequence_length", 24)
        
        params = model_data.get("params", {})
        self.lstm_units = params.get("lstm_units", 50)
        self.dropout = params.get("dropout", 0.2)
        self.learning_rate = params.get("learning_rate", 0.001)
        self.epochs = params.get("epochs", 50)
        self.batch_size = params.get("batch_size", 32)
