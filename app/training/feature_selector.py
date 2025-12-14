"""Feature selection for extrema-based trading models."""

import pandas as pd
import numpy as np
from typing import List, Optional, Dict
from sklearn.feature_selection import (
    mutual_info_regression,
    SelectKBest,
    f_regression,
    SelectFromModel
)
from sklearn.ensemble import RandomForestRegressor
import warnings
warnings.filterwarnings('ignore')


class ExtremaFeatureSelector:
    """Feature selector optimized for extrema detection."""
    
    def __init__(
        self,
        method: str = "combined",
        n_features: Optional[int] = None,
        min_importance: float = 0.001,
        use_mutual_info: bool = True,
        use_model_importance: bool = True,
        random_state: int = 42
    ):
        """Initialize feature selector.
        
        Args:
            method: Selection method - "mutual_info", "model_importance", "combined", or "all"
            n_features: Number of features to select (None = auto)
            min_importance: Minimum importance threshold
            use_mutual_info: Use mutual information for selection
            use_model_importance: Use model-based importance
            random_state: Random seed
        """
        self.method = method
        self.n_features = n_features
        self.min_importance = min_importance
        self.use_mutual_info = use_mutual_info
        self.use_model_importance = use_model_importance
        self.random_state = random_state
        
        self.selected_features_ = None
        self.feature_scores_ = None
        self.selector_ = None
    
    def fit(
        self,
        X: pd.DataFrame,
        y: pd.DataFrame,
        extrema_labels: Optional[pd.DataFrame] = None
    ) -> "ExtremaFeatureSelector":
        """Fit feature selector.
        
        Args:
            X: Feature matrix
            y: Target values (profit_buy, profit_sell, profit_hold)
            extrema_labels: Optional DataFrame with buy_signal, sell_signal columns
        
        Returns:
            Self
        """
        X_array = X.values
        feature_names = list(X.columns)
        
        # Combine targets for feature selection
        # Focus on buy and sell signals
        if extrema_labels is not None:
            # Use extrema labels if available
            if "buy_signal" in extrema_labels.columns:
                y_buy = extrema_labels["buy_signal"].values
            else:
                y_buy = (y["profit_buy"] > 0.01).astype(int).values
            
            if "sell_signal" in extrema_labels.columns:
                y_sell = extrema_labels["sell_signal"].values
            else:
                y_sell = (y["profit_sell"] > 0.01).astype(int).values
        else:
            # Use profit targets
            y_buy = (y["profit_buy"] > 0.01).astype(int).values
            y_sell = (y["profit_sell"] > 0.01).astype(int).values
        
        # Combine buy and sell signals (weighted)
        y_combined = y_buy.astype(float) + y_sell.astype(float) * 0.5
        
        # Calculate feature scores using different methods
        scores = {}
        
        if self.use_mutual_info or self.method in ["mutual_info", "combined"]:
            # Mutual information
            try:
                mi_scores = mutual_info_regression(
                    X_array,
                    y_combined,
                    random_state=self.random_state,
                    n_neighbors=3
                )
                scores["mutual_info"] = dict(zip(feature_names, mi_scores))
            except Exception as e:
                print(f"Warning: Mutual information failed: {e}")
                scores["mutual_info"] = {name: 0.0 for name in feature_names}
        
        if self.use_model_importance or self.method in ["model_importance", "combined"]:
            # Model-based importance (Random Forest)
            try:
                rf = RandomForestRegressor(
                    n_estimators=50,
                    max_depth=10,
                    random_state=self.random_state,
                    n_jobs=-1
                )
                rf.fit(X_array, y_combined)
                importances = rf.feature_importances_
                scores["model_importance"] = dict(zip(feature_names, importances))
            except Exception as e:
                print(f"Warning: Model importance failed: {e}")
                scores["model_importance"] = {name: 0.0 for name in feature_names}
        
        # F-regression scores
        try:
            f_selector = SelectKBest(f_regression, k="all")
            f_selector.fit(X_array, y_combined)
            f_scores = f_selector.scores_
            scores["f_regression"] = dict(zip(feature_names, f_scores))
        except Exception as e:
            print(f"Warning: F-regression failed: {e}")
            scores["f_regression"] = {name: 0.0 for name in feature_names}
        
        # Combine scores based on method
        if self.method == "mutual_info":
            combined_scores = scores.get("mutual_info", {})
        elif self.method == "model_importance":
            combined_scores = scores.get("model_importance", {})
        elif self.method == "combined":
            # Normalize and combine scores
            normalized_scores = {}
            for method_name, method_scores in scores.items():
                if method_scores:
                    max_score = max(method_scores.values()) if max(method_scores.values()) > 0 else 1.0
                    for name, score in method_scores.items():
                        if name not in normalized_scores:
                            normalized_scores[name] = []
                        normalized_scores[name].append(score / max_score)
            
            # Average normalized scores
            combined_scores = {
                name: np.mean(scores_list) if scores_list else 0.0
                for name, scores_list in normalized_scores.items()
            }
        else:  # "all"
            # Use all features
            combined_scores = {name: 1.0 for name in feature_names}
        
        self.feature_scores_ = combined_scores
        
        # Select features
        if self.method == "all":
            self.selected_features_ = feature_names
        else:
            # Filter by minimum importance
            filtered_scores = {
                name: score
                for name, score in combined_scores.items()
                if score >= self.min_importance
            }
            
            # Select top N features
            if self.n_features is not None:
                sorted_features = sorted(
                    filtered_scores.items(),
                    key=lambda x: x[1],
                    reverse=True
                )
                self.selected_features_ = [name for name, _ in sorted_features[:self.n_features]]
            else:
                # Auto-select: top 50% or features above median
                sorted_features = sorted(
                    filtered_scores.items(),
                    key=lambda x: x[1],
                    reverse=True
                )
                if len(sorted_features) > 0:
                    median_score = np.median([score for _, score in sorted_features])
                    self.selected_features_ = [
                        name for name, score in sorted_features
                        if score >= median_score
                    ]
                else:
                    self.selected_features_ = feature_names
        
        # Ensure we have at least some features
        if len(self.selected_features_) == 0:
            print("Warning: No features selected, using all features")
            self.selected_features_ = feature_names
        
        # Prioritize extrema-related features
        extrema_keywords = [
            "extrema", "min", "max", "oversold", "overbought",
            "dist_to_", "is_near_", "trend_reversal", "volatility_at_extrema"
        ]
        extrema_features = [
            name for name in self.selected_features_
            if any(keyword in name.lower() for keyword in extrema_keywords)
        ]
        
        # If we have extrema features, ensure they're included
        if len(extrema_features) > 0 and len(extrema_features) < len(self.selected_features_) * 0.3:
            # Add top extrema features if they're underrepresented
            all_extrema_scores = {
                name: score
                for name, score in combined_scores.items()
                if any(keyword in name.lower() for keyword in extrema_keywords)
            }
            if all_extrema_scores:
                top_extrema = sorted(
                    all_extrema_scores.items(),
                    key=lambda x: x[1],
                    reverse=True
                )[:max(10, len(self.selected_features_) // 5)]
                top_extrema_names = [name for name, _ in top_extrema]
                # Add missing extrema features
                for name in top_extrema_names:
                    if name not in self.selected_features_:
                        self.selected_features_.append(name)
        
        return self
    
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform feature matrix to selected features.
        
        Args:
            X: Feature matrix
        
        Returns:
            DataFrame with selected features only
        """
        if self.selected_features_ is None:
            raise ValueError("Feature selector must be fitted first")
        
        # Ensure all selected features exist
        available_features = [f for f in self.selected_features_ if f in X.columns]
        
        if len(available_features) < len(self.selected_features_):
            missing = set(self.selected_features_) - set(available_features)
            print(f"Warning: {len(missing)} selected features missing: {list(missing)[:5]}...")
        
        return X[available_features]
    
    def fit_transform(
        self,
        X: pd.DataFrame,
        y: pd.DataFrame,
        extrema_labels: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """Fit and transform in one step.
        
        Args:
            X: Feature matrix
            y: Target values
            extrema_labels: Optional extrema labels
        
        Returns:
            DataFrame with selected features
        """
        self.fit(X, y, extrema_labels)
        return self.transform(X)
    
    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance scores.
        
        Returns:
            Dictionary mapping feature names to importance scores
        """
        if self.feature_scores_ is None:
            return {}
        return self.feature_scores_.copy()
    
    def get_selected_features(self) -> List[str]:
        """Get list of selected features.
        
        Returns:
            List of selected feature names
        """
        if self.selected_features_ is None:
            return []
        return self.selected_features_.copy()
