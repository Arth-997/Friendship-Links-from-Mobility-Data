#!/usr/bin/env python3
"""
Gowalla Dataset Processor for Enhanced SRINet

This script processes the raw Gowalla check-in data and prepares it for training
the enhanced SRINet model with all advanced features enabled.
"""

import pandas as pd
import numpy as np
import os
import sys
import pickle
from datetime import datetime
from pathlib import Path

# Add the srinet directory to the path
sys.path.append('/Users/harsh/Desktop/CourseProjects/Friendship-Links-from-Mobility-Data/srinet')

from src.data_processing import DataProcessor
from src.utils import SRINetConfig


def load_gowalla_data(filepath):
    """Load and parse the Gowalla check-in data format
    
    Format: user_id timestamp latitude longitude location_id
    Tab-separated values
    """
    print(f"Loading Gowalla data from {filepath}...")
    
    # Column names for Gowalla format
    columns = ['user_id', 'timestamp', 'latitude', 'longitude', 'poi_id']
    
    # Read the data
    df = pd.read_csv(filepath, sep='\t', names=columns, header=None)
    
    print(f"Loaded {len(df):,} check-ins from {df['user_id'].nunique():,} users")
    print(f"POIs: {df['poi_id'].nunique():,}")
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    
    return df


def assign_poi_categories(df):
    """Assign POI categories using simple heuristics
    
    Since Gowalla doesn't have category information, we'll create categories
    based on POI frequency patterns and user behavior.
    """
    print("Assigning POI categories...")
    
    # Calculate POI statistics
    poi_stats = df.groupby('poi_id').agg({
        'user_id': 'nunique',  # Number of unique users
        'timestamp': 'count',  # Total check-ins
    }).rename(columns={'user_id': 'unique_users', 'timestamp': 'total_checkins'})
    
    poi_stats['avg_checkins_per_user'] = poi_stats['total_checkins'] / poi_stats['unique_users']
    
    # Define categories based on usage patterns
    def categorize_poi(row):
        unique_users = row['unique_users']
        avg_checkins = row['avg_checkins_per_user']
        
        if unique_users == 1 and avg_checkins > 10:
            return 'Home'  # Single user, many check-ins
        elif unique_users > 50 and avg_checkins < 2:
            return 'Transport'  # Many users, few check-ins each
        elif unique_users > 20 and avg_checkins >= 2 and avg_checkins < 5:
            return 'Shopping'  # Popular places with moderate revisits
        elif unique_users > 10 and avg_checkins >= 5:
            return 'Restaurant'  # Popular with high revisit rate
        elif unique_users >= 5 and unique_users <= 20 and avg_checkins >= 3:
            return 'Entertainment'  # Medium popularity, good revisit
        elif unique_users >= 5 and unique_users <= 15 and avg_checkins < 3:
            return 'Healthcare'  # Less frequent visits
        elif unique_users >= 3 and unique_users <= 10:
            return 'Office'  # Small group, regular visits
        elif unique_users >= 3 and avg_checkins > 8:
            return 'Sports'  # Regular activity locations
        elif unique_users >= 2 and avg_checkins >= 4:
            return 'Education'  # Study/work locations
        else:
            return 'Other'  # Everything else
    
    poi_stats['category'] = poi_stats.apply(categorize_poi, axis=1)
    
    # Map categories back to the original dataframe
    poi_category_map = poi_stats['category'].to_dict()
    df['category'] = df['poi_id'].map(poi_category_map)
    
    # Print category distribution
    print("Category distribution:")
    category_counts = df['category'].value_counts()
    for cat, count in category_counts.items():
        pct = (count / len(df)) * 100
        print(f"  {cat}: {count:,} ({pct:.1f}%)")
    
    return df


def create_full_dataset_config():
    """Create configuration for full Gowalla dataset with all enhanced features"""
    
    config = {
        # Enhanced model configuration
        "embedding_dim": 512,
        "hidden_dim": 256,
        "num_layers": 3,  # Increased for better representation
        "dropout": 0.1,
        "num_categories": 10,
        "layer_type": "gat",  # Use GAT instead of GCN
        "fusion_type": "attention",  # Use attention-based fusion
        
        # Temperature annealing
        "temperature_init": 1.0,
        "temperature_final": 0.01,
        
        # Mask parameters
        "gamma": -0.1,
        "eta": 1.1,
        
        # Training parameters
        "learning_rate": 0.0005,  # Slightly lower for stability
        "weight_decay": 0.0001,
        "omega": 0.005,  # Sparsity loss weight
        "batch_size": 2048,  # Larger batch for full dataset
        "num_epochs": 50,  # Fewer epochs needed with more data
        "patience": 15,
        
        # Data processing
        "time_window_hours": 2,
        "min_checkins_per_user": 10,  # Higher threshold for quality
        "min_meetings_per_category": 500,  # Higher for full dataset
        "test_ratio": 0.15,
        "val_ratio": 0.1,
        
        # Optimization
        "gradient_clip_norm": 1.0,
        "scheduler_factor": 0.7,
        "scheduler_patience": 8,
        "min_lr": 1e-7,
        
        # Enhanced features (ALL ENABLED)
        "pe_dim": 32,  # Spectral positional encoding dimension
        "contrastive_weight": 0.2,  # InfoNCE loss weight
        "contrastive_temperature": 0.07,
        "hard_negative_ratio": 0.4,
        "edge_dropout": 0.1,  # Graph augmentation
        "feature_noise": 0.05,
        "subgraph_ratio": 0.85,
        "use_adversarial": True,  # Adversarial training
        "use_mobility_features": True,  # Mobility pattern extraction
        "use_poi_features": True,  # POI characteristics
        "use_residual": True,  # Residual connections
        "label_smoothing": 0.1,  # Label smoothing
        "gradient_scale": 1.0,
        
        # Full dataset specific
        "dataset_name": "gowalla_full",
        "test_name": "enhanced_full_gowalla",
        "save_intermediate": True,
        "log_frequency": 100
    }
    
    return config


def main():
    """Main processing pipeline for Gowalla dataset"""
    
    # Paths
    data_path = "/Users/harsh/Desktop/CourseProjects/Friendship-Links-from-Mobility-Data/data/Gowalla_totalCheckins.txt"
    output_dir = "/Users/harsh/Desktop/CourseProjects/Friendship-Links-from-Mobility-Data/srinet/data/gowalla_full"
    config_path = "/Users/harsh/Desktop/CourseProjects/Friendship-Links-from-Mobility-Data/srinet/configs/srinet_full_gowalla_enhanced.json"
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    
    print("=" * 60)
    print("PROCESSING FULL GOWALLA DATASET FOR ENHANCED SRINET")
    print("=" * 60)
    
    # Step 1: Load and parse Gowalla data
    df = load_gowalla_data(data_path)
    
    # Step 2: Assign POI categories
    df = assign_poi_categories(df)
    
    # Step 3: Convert timestamp format
    print("Converting timestamps...")
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    # Step 4: Create configuration
    print("Creating enhanced configuration...")
    config_dict = create_full_dataset_config()
    
    # Save configuration
    import json
    with open(config_path, 'w') as f:
        json.dump(config_dict, f, indent=2)
    print(f"✓ Saved configuration to {config_path}")
    
    # Step 5: Process with SRINet data processor
    config = SRINetConfig()
    config.update(config_dict)
    processor = DataProcessor(config)
    
    print("Processing with SRINet pipeline...")
    processed_df, user_to_idx, poi_to_idx = processor.preprocess_checkins(df)
    
    # Step 6: Save processed data
    print("Saving processed data...")
    processor.save_processed_data(processed_df, user_to_idx, poi_to_idx, output_dir)
    
    # Step 7: Print summary
    print("\n" + "=" * 60)
    print("PROCESSING COMPLETE")
    print("=" * 60)
    print(f"✓ Original check-ins: {len(df):,}")
    print(f"✓ Processed check-ins: {len(processed_df):,}")
    print(f"✓ Users: {len(user_to_idx):,}")
    print(f"✓ POIs: {len(poi_to_idx):,}")
    print(f"✓ Categories: {processed_df['category'].nunique()}")
    print(f"✓ Data saved to: {output_dir}")
    print(f"✓ Config saved to: {config_path}")
    print("\nReady for enhanced SRINet training!")


if __name__ == "__main__":
    main()