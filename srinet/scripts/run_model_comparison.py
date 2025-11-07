#!/usr/bin/env python3
"""
Comparison Script: Normal vs Enhanced SRINet on Small Subset

This script runs both the normal SRINet and Enhanced SRINet on a small subset
of the data to compare their performance and training characteristics.
"""

import os
import sys
import torch
import json
import time
import pandas as pd
import numpy as np
import pickle
from datetime import datetime

# Add src to path for imports
sys.path.append(os.path.dirname(__file__))

from src.models.srinet import SRINet
from enhanced_srinet import EnhancedSRINet, EnhancedSRINetConfig
from src.utils import SRINetConfig, set_random_seeds
from train import FriendshipDataset, SRINetTrainer



def load_existing_data():
    """Load existing preprocessed data"""
    print("Loading existing preprocessed data...")
    
    # Load adjacency matrices
    adjacency_matrices = torch.load("data/adjacency_matrices.pt")
    print(f"Loaded adjacency matrices for {len(adjacency_matrices)} categories")
    
    # Load mappings
    with open("data/user_mapping.pkl", "rb") as f:
        user_mapping = pickle.load(f)
    
    with open("data/poi_mapping.pkl", "rb") as f:
        poi_mapping = pickle.load(f)
    
    print(f"Dataset has {len(user_mapping)} users and {len(poi_mapping)} POIs")
    
    return adjacency_matrices, user_mapping, poi_mapping


def run_normal_srinet(adjacency_matrices, config, num_users):
    """Run the normal SRINet model"""
    print("\n" + "="*50)
    print("RUNNING NORMAL SRINET")
    print("="*50)
    
    set_random_seeds(42)
    
    # Create dataset
    dataset = FriendshipDataset(adjacency_matrices, num_users, 
                               test_ratio=config.test_ratio, 
                               val_ratio=config.val_ratio)
    
    # Initialize model
    model = SRINet(
        config=config,
        num_users=num_users,
        adjacency_matrices=adjacency_matrices,
        layer_type=config.layer_type
    )
    
    # Initialize trainer
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    save_dir = "temp_normal"
    trainer = SRINetTrainer(model, dataset, config, device, save_dir)
    
    # Train model
    start_time = time.time()
    results = trainer.train()
    training_time = time.time() - start_time
    
    # Extract final values from history
    final_test_roc = results['test_roc_auc'][-1] if results['test_roc_auc'] else 0.0
    final_test_pr = results['test_pr_auc'][-1] if results['test_pr_auc'] else 0.0
    
    print(f"Normal SRINet Results:")
    print(f"Training Time: {training_time:.2f}s")
    print(f"Final Test ROC-AUC: {final_test_roc:.4f}")
    print(f"Final Test PR-AUC: {final_test_pr:.4f}")
    
    return {
        'model_type': 'Normal SRINet',
        'training_time': training_time,
        'test_roc_auc': final_test_roc,
        'test_pr_auc': final_test_pr,
        'num_epochs': len(results['epoch'])
    }


def run_enhanced_srinet(adjacency_matrices, config, num_users):
    """Run the enhanced SRINet model"""
    print("\n" + "="*50)
    print("RUNNING ENHANCED SRINET")
    print("="*50)
    
    set_random_seeds(42)
    
    # Create enhanced config
    enhanced_config = EnhancedSRINetConfig()
    
    # Copy base parameters
    enhanced_config.embedding_dim = config.embedding_dim
    enhanced_config.hidden_dim = config.hidden_dim
    enhanced_config.num_layers = config.num_layers
    enhanced_config.dropout = config.dropout
    enhanced_config.learning_rate = config.learning_rate
    enhanced_config.weight_decay = config.weight_decay
    enhanced_config.batch_size = config.batch_size
    enhanced_config.num_epochs = config.num_epochs
    enhanced_config.patience = config.patience
    enhanced_config.test_ratio = config.test_ratio
    enhanced_config.val_ratio = config.val_ratio
    
    # Enable enhancements (scaled down for small data)
    enhanced_config.pe_dim = 8  # Smaller PE dimension for subset
    enhanced_config.layer_type = 'gat'
    enhanced_config.contrastive_weight = 0.05  # Lower weight for small data
    enhanced_config.edge_dropout = 0.05
    enhanced_config.use_residual = True
    enhanced_config.fusion_type = 'attention'
    
    # Create dataset
    dataset = FriendshipDataset(adjacency_matrices, num_users,
                               test_ratio=enhanced_config.test_ratio,
                               val_ratio=enhanced_config.val_ratio)
    
    # Initialize enhanced model
    model = EnhancedSRINet(
        config=enhanced_config,
        num_users=num_users,
        adjacency_matrices=adjacency_matrices,  # Needed for PE computation
        layer_type=enhanced_config.layer_type
    )
    
    # Initialize trainer
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    save_dir = "temp_enhanced"
    trainer = SRINetTrainer(model, dataset, enhanced_config, device, save_dir)
    
    # Train model
    start_time = time.time()
    results = trainer.train()
    training_time = time.time() - start_time
    
    # Extract final values from history
    final_test_roc = results['test_roc_auc'][-1] if results['test_roc_auc'] else 0.0
    final_test_pr = results['test_pr_auc'][-1] if results['test_pr_auc'] else 0.0
    
    print(f"Enhanced SRINet Results:")
    print(f"Training Time: {training_time:.2f}s")
    print(f"Final Test ROC-AUC: {final_test_roc:.4f}")
    print(f"Final Test PR-AUC: {final_test_pr:.4f}")
    
    return {
        'model_type': 'Enhanced SRINet',
        'training_time': training_time,
        'test_roc_auc': final_test_roc,
        'test_pr_auc': final_test_pr,
        'num_epochs': len(results['epoch'])
    }


def compare_results(normal_results, enhanced_results):
    """Compare and display results from both models"""
    print("\n" + "="*60)
    print("COMPARISON RESULTS")
    print("="*60)
    
    print(f"{'Metric':<20} {'Normal SRINet':<15} {'Enhanced SRINet':<15} {'Improvement':<15}")
    print("-" * 70)
    
    # ROC-AUC comparison
    roc_improvement = ((enhanced_results['test_roc_auc'] - normal_results['test_roc_auc']) / 
                      normal_results['test_roc_auc'] * 100)
    print(f"{'Test ROC-AUC':<20} {normal_results['test_roc_auc']:<15.4f} "
          f"{enhanced_results['test_roc_auc']:<15.4f} {roc_improvement:+6.2f}%")
    
    # PR-AUC comparison
    pr_improvement = ((enhanced_results['test_pr_auc'] - normal_results['test_pr_auc']) / 
                     normal_results['test_pr_auc'] * 100)
    print(f"{'Test PR-AUC':<20} {normal_results['test_pr_auc']:<15.4f} "
          f"{enhanced_results['test_pr_auc']:<15.4f} {pr_improvement:+6.2f}%")
    
    # Training time comparison
    time_ratio = enhanced_results['training_time'] / normal_results['training_time']
    print(f"{'Training Time':<20} {normal_results['training_time']:<15.1f}s "
          f"{enhanced_results['training_time']:<15.1f}s {time_ratio:.2f}x")
    
    # Epochs comparison
    print(f"{'Epochs Trained':<20} {normal_results['num_epochs']:<15d} "
          f"{enhanced_results['num_epochs']:<15d}")
    
    print("\nSummary:")
    if enhanced_results['test_pr_auc'] > normal_results['test_pr_auc']:
        print(f"✅ Enhanced SRINet outperformed Normal SRINet by {pr_improvement:.2f}% in PR-AUC")
    else:
        print(f"❌ Enhanced SRINet underperformed by {abs(pr_improvement):.2f}% in PR-AUC")
    
    if time_ratio < 1.5:
        print(f"✅ Enhanced SRINet training time is acceptable ({time_ratio:.2f}x)")
    else:
        print(f"⚠️  Enhanced SRINet is significantly slower ({time_ratio:.2f}x)")


def main():
    """Main comparison function"""
    print("SRINet Comparison on Small Subset")
    print("=" * 40)
    
    # Load configuration
    with open('config_subset.json', 'r') as f:
        config_dict = json.load(f)
    
    config = SRINetConfig()
    # Override default values with subset config
    for key, value in config_dict.items():
        if hasattr(config, key):
            setattr(config, key, value)
    
    # Load existing preprocessed data (much faster than reprocessing)
    adjacency_matrices, user_mapping, poi_mapping = load_existing_data()
    num_users = len(user_mapping)
    
    print(f"Dataset Statistics:")
    print(f"- Number of users: {num_users}")
    print(f"- Number of categories: {len(adjacency_matrices)}")
    for cat, data in adjacency_matrices.items():
        num_edges = data['edge_index'].shape[1]
        print(f"- {cat}: {num_edges} edges")
    
    # Run both models
    try:
        normal_results = run_normal_srinet(adjacency_matrices, config, num_users)
    except Exception as e:
        print(f"Error running normal SRINet: {e}")
        return
    
    try:
        enhanced_results = run_enhanced_srinet(adjacency_matrices, config, num_users)
    except Exception as e:
        print(f"Error running enhanced SRINet: {e}")
        return
    
    # Compare results
    compare_results(normal_results, enhanced_results)
    
    # Save results
    results_summary = {
        'timestamp': datetime.now().isoformat(),
        'dataset_size': config_dict.get('subset_size', 5000),
        'num_users': num_users,
        'normal_srinet': normal_results,
        'enhanced_srinet': enhanced_results
    }
    
    with open('comparison_results.json', 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    print(f"\nResults saved to comparison_results.json")


if __name__ == "__main__":
    main()