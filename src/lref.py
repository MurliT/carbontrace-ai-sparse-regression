"""
Latent Route-Embedding Matrix Factorization (LREF) Module.
Novelty 2: Low-rank latent route embedding for cold-start lanes with no historical
CO2 emission targets but available contextual/route characteristics.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler


class LatentRouteEmbeddingFactorizer(BaseEstimator, TransformerMixin):
    """
    Constructs Lane x Context Feature Matrix and extracts low-rank latent route embeddings
    using Truncated SVD / Matrix Factorization.
    Supports out-of-sample projection for cold-start lanes.
    """
    def __init__(self, n_components=4, random_state=42):
        self.n_components = n_components
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.svd = TruncatedSVD(n_components=n_components, random_state=random_state)
        self.context_feature_names_ = None
        self.lane_feature_matrix_ = None
        self.lane_embeddings_ = None
        self.lane_id_col_ = "lane_id"

    def fit(self, df_train, context_features, lane_id_col="lane_id"):
        """
        Builds Lane x Feature matrix from training lanes and fits low-rank factorization.
        """
        self.context_feature_names_ = list(context_features)
        self.lane_id_col_ = lane_id_col
        
        # Aggregate context features by lane (mean profile of each route corridor)
        lane_summary = (
            df_train.groupby(lane_id_col)[self.context_feature_names_]
            .mean()
            .fillna(0.0)
        )
        self.lane_feature_matrix_ = lane_summary
        
        # Fit scaler and SVD on training lane profiles
        scaled_lanes = self.scaler.fit_transform(lane_summary.values)
        self.svd.fit(scaled_lanes)
        
        # Store training lane embeddings
        embeddings = self.svd.transform(scaled_lanes)
        emb_cols = [f"LREF_dim_{i+1}" for i in range(self.n_components)]
        self.lane_embeddings_ = pd.DataFrame(
            embeddings, index=lane_summary.index, columns=emb_cols
        )
        
        return self

    def transform_shipments(self, df):
        """
        Appends latent route embeddings to shipment records.
        For cold-start lanes unseen in training, computes their latent embedding
        via out-of-sample projection of their route/context features.
        """
        df = df.copy()
        emb_cols = [f"LREF_dim_{i+1}" for i in range(self.n_components)]
        
        # Identify lanes in df
        unique_lanes_in_df = df[self.lane_id_col_].unique()
        known_lanes = set(self.lane_embeddings_.index)
        new_lanes = [l for l in unique_lanes_in_df if l not in known_lanes]
        
        embeddings_lookup = self.lane_embeddings_.copy()
        
        # Cold-start out-of-sample projection
        if len(new_lanes) > 0:
            cold_summary = (
                df[df[self.lane_id_col_].isin(new_lanes)]
                .groupby(self.lane_id_col_)[self.context_feature_names_]
                .mean()
                .fillna(0.0)
            )
            # Reindex to match training columns
            cold_summary = cold_summary.reindex(columns=self.context_feature_names_, fill_value=0.0)
            scaled_cold = self.scaler.transform(cold_summary.values)
            cold_embeddings = self.svd.transform(scaled_cold)
            cold_df = pd.DataFrame(cold_embeddings, index=cold_summary.index, columns=emb_cols)
            embeddings_lookup = pd.concat([embeddings_lookup, cold_df])
            
        # Merge embeddings with shipments
        merged = df.merge(embeddings_lookup, left_on=self.lane_id_col_, right_index=True, how="left")
        for col in emb_cols:
            merged[col] = merged[col].fillna(0.0)
            
        return merged, emb_cols
