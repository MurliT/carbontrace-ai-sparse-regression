"""
Data Processing, Cleaning, Clustering, and Sparse Matrix Construction Module.
"""

import os
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import MiniBatchKMeans
from sklearn.model_selection import train_test_split


def load_raw_dataset(filepath="data/raw/transportation_dataset.csv"):
    """Load the raw logistics transportation dataset."""
    search_paths = [
        filepath,
        os.path.join("..", filepath),
        "logistics_co2_dataset.csv",
        os.path.join("..", "logistics_co2_dataset.csv"),
        "data/raw/transportation_dataset.csv",
        os.path.join("..", "data/raw/transportation_dataset.csv")
    ]
    for path in search_paths:
        if os.path.exists(path):
            return pd.read_csv(path)
    raise FileNotFoundError(f"Dataset not found at any of {search_paths}")


def clean_and_augment_data(df, n_hubs=20, random_state=42):
    """
    Performs data cleaning, validation, and logistics corridor clustering.
    Creates origin/destination hubs and unique lane identifiers.
    """
    df = df.copy()
    
    # 1. Cluster origin and destination coordinates into logistics hubs
    orig_kmeans = MiniBatchKMeans(
        n_clusters=n_hubs, random_state=random_state, batch_size=4096
    ).fit(df[["origin_lat", "origin_lon"]])
    
    dest_kmeans = MiniBatchKMeans(
        n_clusters=n_hubs, random_state=random_state + 1, batch_size=4096
    ).fit(df[["dest_lat", "dest_lon"]])
    
    df["orig_hub"] = [f"OHub_{c:02d}" for c in orig_kmeans.labels_]
    df["dest_hub"] = [f"DHub_{c:02d}" for c in dest_kmeans.labels_]
    df["lane_id"] = df["orig_hub"] + "->" + df["dest_hub"]
    
    # Check for negative values in strictly non-negative features
    non_negative_cols = [
        "distance_km", "avg_speed", "traffic_index", "elevation_gain",
        "elevation_loss", "cargo_weight", "stops_count", "co2_emission", "travel_time"
    ]
    for col in non_negative_cols:
        if col in df.columns:
            df[col] = df[col].clip(lower=0.0)
            
    # Domain-specific physics and logistics feature engineering
    df = compute_physics_features(df)
            
    return df, orig_kmeans, dest_kmeans


def compute_physics_features(df):
    """Computes physics-based domain features for logistics emissions."""
    df = df.copy()
    # 1. Freight work done in Ton-Kilometers (mass x distance)
    df["ton_km"] = (df["cargo_weight"] * df["distance_km"]) / 1000.0
    # 2. Aerodynamic drag proxy: proportional to speed squared (v^2)
    df["aero_drag_proxy"] = df["avg_speed"] ** 2
    # 3. Climbing work / gravitational potential energy proxy (mass x elevation_gain)
    df["climbing_work"] = (df["cargo_weight"] * df["elevation_gain"]) / 1000.0
    # 4. Net elevation gradient
    df["net_elevation"] = df["elevation_gain"] - df["elevation_loss"]
    # 5. Stop-and-go congestion fuel waste proxy
    df["traffic_speed_drag"] = df["avg_speed"] * df["traffic_index"]
    # 6. Stop density per kilometer
    df["stop_density"] = df["stops_count"] / (df["distance_km"] + 1.0)
    # 7. Effective movement speed efficiency
    df["effective_speed"] = df["distance_km"] / (df["travel_time"] + 1e-3)
    return df



def get_feature_lists():
    """Returns categorized feature lists."""
    numerical_features = [
        "distance_km", "avg_speed", "traffic_index", "elevation_gain",
        "elevation_loss", "cargo_weight", "weather_temp", "stops_count",
        "time_of_day", "travel_time", "delay_risk",
        "ton_km", "aero_drag_proxy", "climbing_work", "net_elevation",
        "traffic_speed_drag", "stop_density", "effective_speed"
    ]
    categorical_features = ["vehicle_type", "road_type", "weather_rain"]
    spatial_features = ["origin_lat", "origin_lon", "dest_lat", "dest_lon"]
    context_features = numerical_features + categorical_features + spatial_features
    target = "co2_emission"
    return {
        "numerical": numerical_features,
        "categorical": categorical_features,
        "spatial": spatial_features,
        "all_predictors": context_features,
        "target": target
    }


def inject_controlled_sparsity(X, sparsity_rate=0.2, random_state=42, exclude_cols=None):
    """
    Injects controlled Missing Completely at Random (MCAR) sparsity into a feature matrix.
    Distinguishes genuine numerical zeros from missing values (represented as NaN).
    """
    if sparsity_rate <= 0.0:
        return X.copy(), np.zeros(X.shape, dtype=bool)
    
    rng = np.random.RandomState(random_state)
    X_sparse = X.copy()
    
    if isinstance(X_sparse, pd.DataFrame):
        cols_to_mask = [c for c in X_sparse.columns if exclude_cols is None or c not in exclude_cols]
        mask = rng.rand(len(X_sparse), len(cols_to_mask)) < sparsity_rate
        for idx, col in enumerate(cols_to_mask):
            X_sparse.loc[mask[:, idx], col] = np.nan
        full_mask = pd.DataFrame(False, index=X_sparse.index, columns=X_sparse.columns)
        full_mask[cols_to_mask] = mask
        return X_sparse, full_mask
    else:
        mask = rng.rand(*X_sparse.shape) < sparsity_rate
        X_sparse[mask] = np.nan
        return X_sparse, mask


def convert_to_sparse_cargo_matrix(X_df):
    """
    Converts a feature DataFrame into a SciPy CSR sparse matrix representation,
    preserving structural observation indicators and genuine zero values.
    Returns:
        csr_data: scipy.sparse.csr_matrix of values (NaNs stored as 0 or explicit indicator)
        csr_mask: scipy.sparse.csr_matrix boolean observation mask (1 if observed, 0 if missing)
    """
    mask = (~X_df.isna()).astype(float).values
    values = X_df.fillna(0.0).values
    
    csr_values = sparse.csr_matrix(values)
    csr_mask = sparse.csr_matrix(mask)
    return csr_values, csr_mask


def split_lane_cold_start(df, cold_start_lane_ratio=0.10, random_state=42):
    """
    Creates a strict cold-start split where held-out lanes have NEVER appeared
    in the training set target emission data.
    """
    unique_lanes = np.sort(df["lane_id"].unique())
    rng = np.random.RandomState(random_state)
    rng.shuffle(unique_lanes)
    
    n_cold = int(len(unique_lanes) * cold_start_lane_ratio)
    cold_lanes = set(unique_lanes[:n_cold])
    warm_lanes = set(unique_lanes[n_cold:])
    
    train_mask = df["lane_id"].isin(warm_lanes)
    cold_test_mask = df["lane_id"].isin(cold_lanes)
    
    df_train = df[train_mask].copy()
    df_cold_test = df[cold_test_mask].copy()
    
    return df_train, df_cold_test, cold_lanes
