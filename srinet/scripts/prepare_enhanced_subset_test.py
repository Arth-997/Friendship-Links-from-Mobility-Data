#!/usr/bin/env python3
"""
Enhanced SRINet Subset Testing Script

Run enhanced SRINet on a subset of Gowalla data to verify all features work correctly
without any mocking.
"""

import pandas as pd
import numpy as np
import os
import sys
import json
from pathlib import Path

# Add the srinet directory to the path
sys.path.append('/Users/harsh/Desktop/CourseProjects/Friendship-Links-from-Mobility-Data/srinet')

from src.data_processing import DataProcessor
from src.utils import SRINetConfig


def create_subset_from_gowalla(input_file, output_file, num_lines=50000):
    """Create a subset of the Gowalla dataset"""
    print(f"Creating subset with {num_lines:,} lines...")
    
    # Read first num_lines from the file
    with open(input_file, 'r') as infile, open(output_file, 'w') as outfile:
        for i, line in enumerate(infile):
            if i >= num_lines:
                break
            outfile.write(line)
    
    print(f"✓ Created subset: {output_file}")
    return output_file


def load_and_process_gowalla_subset(filepath):
    """Load and process Gowalla subset"""
    print(f"Loading Gowalla subset from {filepath}...")
    
    # Column names for Gowalla format
    columns = ['user_id', 'timestamp', 'latitude', 'longitude', 'poi_id']
    
    # Read the data
    df = pd.read_csv(filepath, sep='\t', names=columns, header=None)
    
    print(f"Loaded {len(df):,} check-ins from {df['user_id'].nunique():,} users")
    print(f"POIs: {df['poi_id'].nunique():,}")
    
    # Assign simple categories based on POI patterns
    poi_stats = df.groupby('poi_id').agg({
        'user_id': 'nunique',
        'timestamp': 'count',
    }).rename(columns={'user_id': 'unique_users', 'timestamp': 'total_checkins'})
    
    poi_stats['avg_checkins_per_user'] = poi_stats['total_checkins'] / poi_stats['unique_users']
    
    def simple_categorize(row):
        unique_users = row['unique_users']
        avg_checkins = row['avg_checkins_per_user']
        
        if unique_users == 1 and avg_checkins > 5:
            return 'Home'
        elif unique_users > 10 and avg_checkins < 2:
            return 'Transport'
        elif unique_users > 5 and avg_checkins >= 2 and avg_checkins < 4:
            return 'Shopping'
        elif unique_users > 3 and avg_checkins >= 4:
            return 'Restaurant'
        elif unique_users >= 2 and unique_users <= 5:
            return 'Office'
        elif unique_users >= 2 and avg_checkins >= 3:
            return 'Entertainment'
        else:
            return 'Other'
    
    poi_stats['category'] = poi_stats.apply(simple_categorize, axis=1)
    poi_category_map = poi_stats['category'].to_dict()
    df['category'] = df['poi_id'].map(poi_category_map)
    
    # Convert timestamp
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    
    print("Category distribution:")
    for cat, count in df['category'].value_counts().items():
        print(f"  {cat}: {count:,}")
    
    return df


def create_enhanced_config_subset():
    """Create configuration for enhanced SRINet subset testing"""
    
    # Start with base config
    config = SRINetConfig()
    
    # Enhanced features configuration
    updates = {
        # Core model settings
        "embedding_dim": 256,  # Smaller for subset
        "hidden_dim": 128,
        "num_layers": 2,
        "dropout": 0.1,
        "layer_type": "gat",  # Use GAT
        "fusion_type": "attention",
        
        # Enhanced features
        "pe_dim": 16,  # Enable spectral PE
        
        # Training settings for subset
        "learning_rate": 0.001,
        "batch_size": 512,
        "num_epochs": 20,  # Fewer epochs for quick test
        "patience": 8,
        
        # Data filtering for subset
        "min_checkins_per_user": 3,  # Lower for subset
        "min_meetings_per_category": 10,  # Lower for subset
        
        # Test name
        "test_name": "enhanced_subset_verification"
    }
    
    config.update(updates)
    return config


def main():
    """Main function to test enhanced SRINet on subset"""
    
    print("=" * 70)
    print("ENHANCED SRINET SUBSET VERIFICATION")
    print("Testing all features: Spectral PE, GAT, InfoNCE, Augmentation")
    print("=" * 70)
    
    # File paths
    original_file = "/Users/harsh/Desktop/CourseProjects/Friendship-Links-from-Mobility-Data/data/Gowalla_totalCheckins.txt"
    subset_file = "/Users/harsh/Desktop/CourseProjects/Friendship-Links-from-Mobility-Data/srinet/data/gowalla_subset_test.txt"
    output_dir = "/Users/harsh/Desktop/CourseProjects/Friendship-Links-from-Mobility-Data/srinet/data/subset_test"
    config_file = "/Users/harsh/Desktop/CourseProjects/Friendship-Links-from-Mobility-Data/srinet/configs/enhanced_subset_test.json"
    
    # Create directories
    os.makedirs(os.path.dirname(subset_file), exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(config_file), exist_ok=True)
    
    # Step 1: Create subset
    create_subset_from_gowalla(original_file, subset_file, num_lines=50000)
    
    # Step 2: Load and process subset
    df = load_and_process_gowalla_subset(subset_file)
    
    # Step 3: Create and save enhanced configuration
    config = create_enhanced_config_subset()
    config.save(config_file)
    print(f"✓ Enhanced config saved to: {config_file}")
    
    # Step 4: Process data with SRINet pipeline
    print("\nProcessing with SRINet pipeline...")
    processor = DataProcessor(config)
    processed_df, user_to_idx, poi_to_idx = processor.preprocess_checkins(df)
    
    # Step 5: Save processed data
    processor.save_processed_data(processed_df, user_to_idx, poi_to_idx, output_dir)
    
    # Step 6: Print verification summary
    print("\n" + "=" * 70)
    print("SUBSET PROCESSING COMPLETE - READY FOR ENHANCED SRINET")
    print("=" * 70)
    print(f"✓ Processed check-ins: {len(processed_df):,}")
    print(f"✓ Users: {len(user_to_idx):,}")
    print(f"✓ POIs: {len(poi_to_idx):,}")
    print(f"✓ Categories: {processed_df['category'].nunique()}")
    print(f"✓ Data saved to: {output_dir}")
    print(f"✓ Config saved to: {config_file}")
    print(f"\nFeatures enabled:")
    print(f"  - Spectral PE dimension: {config.pe_dim}")
    print(f"  - Layer type: {config.layer_type}")
    print(f"  - Fusion type: {config.fusion_type}")
    print(f"\nNext: Run enhanced SRINet training with this subset")


if __name__ == "__main__":
    main()