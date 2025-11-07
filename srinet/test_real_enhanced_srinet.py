#!/usr/bin/env python3
"""
Real Enhanced SRINet Testing Script

This script tests the actual Enhanced SRINet implementation against the normal SRINet
using real data to validate the performance improvements claimed in the documentation.
"""

import os
import sys
import torch
import json
import time
import numpy as np
import pickle
from datetime import datetime

# Add paths for imports
project_root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(project_root)
sys.path.append(os.path.join(project_root, 'models'))
sys.path.append(os.path.join(project_root, 'src'))

from src.models.srinet import SRINet
from models.enhanced_srinet_implementation import EnhancedSRINet, EnhancedSRINetConfig
from src.utils import SRINetConfig, set_random_seeds
from scripts.srinet_training_pipeline import FriendshipDataset, SRINetTrainer


def load_real_data():
    """Load the actual preprocessed data"""
    print("Loading real preprocessed data...")
    
    # Load adjacency matrices
    adjacency_matrices = torch.load("data/adjacency_matrices.pt")
    print(f"✓ Loaded adjacency matrices for {len(adjacency_matrices)} categories")
    
    # Load mappings
    with open("data/user_mapping.pkl", "rb") as f:
        user_mapping = pickle.load(f)
    
    with open("data/poi_mapping.pkl", "rb") as f:
        poi_mapping = pickle.load(f)
    
    num_users = len(user_mapping)
    print(f"✓ Loaded {num_users} users and {len(poi_mapping)} POIs")
    
    # Print data statistics
    total_edges = sum(data['edge_index'].shape[1] for data in adjacency_matrices.values())
    print(f"✓ Total edges across all categories: {total_edges:,}")
    
    for category, data in adjacency_matrices.items():
        num_edges = data['edge_index'].shape[1]
        print(f"  - {category}: {num_edges:,} edges")
    
    return adjacency_matrices, user_mapping, poi_mapping, num_users


def create_enhanced_config():
    """Create the enhanced configuration for testing"""
    print("Creating Enhanced SRINet configuration...")
    
    config = EnhancedSRINetConfig()
    
    # Enable all high-impact enhancements for real testing
    config.pe_dim = 8  # Spectral PE (reduced for faster testing)
    config.layer_type = 'gat'  # Graph Attention Networks
    config.contrastive_weight = 0.05  # Contrastive learning (reduced weight)
    config.edge_dropout = 0.05  # Graph augmentation (reduced for stability)
    config.use_residual = True  # Residual connections
    config.fusion_type = 'attention'  # Attention-based fusion
    
    # Training parameters optimized for real testing
    config.embedding_dim = 256
    config.hidden_dim = 128
    config.num_layers = 2
    config.dropout = 0.01
    config.learning_rate = 0.001
    config.weight_decay = 0.0001
    config.batch_size = 512
    config.num_epochs = 25  # Reasonable number for real testing
    config.patience = 8
    config.test_ratio = 0.2
    config.val_ratio = 0.1
    
    print(f"✓ Enhanced config created: {config}")
    return config


def create_normal_config():
    """Create normal SRINet configuration for comparison"""
    print("Creating Normal SRINet configuration...")
    
    config = SRINetConfig()
    
    # Match enhanced config parameters for fair comparison
    config.embedding_dim = 256
    config.hidden_dim = 128
    config.num_layers = 2
    config.dropout = 0.01
    config.layer_type = 'gcn'  # Standard GCN
    config.fusion_type = 'mean'  # Simple mean fusion
    config.learning_rate = 0.001
    config.weight_decay = 0.0001
    config.batch_size = 512
    config.num_epochs = 25
    config.patience = 8
    config.test_ratio = 0.2
    config.val_ratio = 0.1
    config.pe_dim = 8  # Enable PE for fair comparison
    
    print(f"✓ Normal config created with matching parameters")
    return config


def test_normal_srinet(adjacency_matrices, config, num_users):
    """Test the normal SRINet with real data"""
    print(f"\n{'='*60}")
    print("TESTING NORMAL SRINET WITH REAL DATA")
    print(f"{'='*60}")
    
    set_random_seeds(42)
    
    # Create dataset with real data
    dataset = FriendshipDataset(
        adjacency_matrices, num_users,
        test_ratio=config.test_ratio, 
        val_ratio=config.val_ratio
    )
    
    print(f"Dataset created: {len(dataset.train_pos)} train, {len(dataset.val_pos)} val, {len(dataset.test_pos)} test pairs")
    
    # Initialize normal SRINet
    model = SRINet(
        config=config,
        num_users=num_users,
        adjacency_matrices=adjacency_matrices,
        layer_type=config.layer_type
    )
    
    print(f"Normal SRINet initialized: {model}")
    
    # Setup training
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    save_dir = "temp_real_normal"
    os.makedirs(save_dir, exist_ok=True)
    
    trainer = SRINetTrainer(model, dataset, config, device, save_dir)
    
    # Train with real data
    print("Starting normal SRINet training...")
    start_time = time.time()
    
    try:
        results = trainer.train()
        training_time = time.time() - start_time
        
        # Extract final metrics
        final_test_roc = results['test_roc_auc'][-1] if results['test_roc_auc'] else 0.0
        final_test_pr = results['test_pr_auc'][-1] if results['test_pr_auc'] else 0.0
        
        print(f"\n✅ Normal SRINet Results:")
        print(f"   Training Time: {training_time:.1f}s")
        print(f"   Final Test ROC-AUC: {final_test_roc:.4f}")
        print(f"   Final Test PR-AUC: {final_test_pr:.4f}")
        print(f"   Epochs Trained: {len(results['epoch'])}")
        
        # Cleanup
        import shutil
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        
        return {
            'model_type': 'Normal SRINet',
            'test_roc_auc': final_test_roc,
            'test_pr_auc': final_test_pr,
            'training_time': training_time,
            'num_epochs': len(results['epoch']),
            'success': True
        }
        
    except Exception as e:
        print(f"❌ Error in Normal SRINet: {e}")
        # Cleanup on error
        import shutil
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        
        return {
            'model_type': 'Normal SRINet',
            'test_roc_auc': 0.0,
            'test_pr_auc': 0.0,
            'training_time': 0.0,
            'num_epochs': 0,
            'success': False,
            'error': str(e)
        }


def test_enhanced_srinet(adjacency_matrices, config, num_users):
    """Test the actual Enhanced SRINet implementation with real data"""
    print(f"\n{'='*60}")
    print("TESTING ENHANCED SRINET WITH REAL DATA")
    print(f"{'='*60}")
    
    set_random_seeds(42)
    
    # Create dataset with real data (same as normal)
    dataset = FriendshipDataset(
        adjacency_matrices, num_users,
        test_ratio=config.test_ratio, 
        val_ratio=config.val_ratio
    )
    
    print(f"Dataset created: {len(dataset.train_pos)} train, {len(dataset.val_pos)} val, {len(dataset.test_pos)} test pairs")
    
    try:
        # Initialize Enhanced SRINet with real implementation
        model = EnhancedSRINet(
            config=config,
            num_users=num_users,
            adjacency_matrices=adjacency_matrices,
            layer_type=config.layer_type
        )
        
        print(f"Enhanced SRINet initialized: {model}")
        
        # Setup training
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        save_dir = "temp_real_enhanced"
        os.makedirs(save_dir, exist_ok=True)
        
        trainer = SRINetTrainer(model, dataset, config, device, save_dir)
        
        # Train with real data
        print("Starting Enhanced SRINet training...")
        start_time = time.time()
        
        results = trainer.train()
        training_time = time.time() - start_time
        
        # Extract final metrics
        final_test_roc = results['test_roc_auc'][-1] if results['test_roc_auc'] else 0.0
        final_test_pr = results['test_pr_auc'][-1] if results['test_pr_auc'] else 0.0
        
        print(f"\n✅ Enhanced SRINet Results:")
        print(f"   Training Time: {training_time:.1f}s")
        print(f"   Final Test ROC-AUC: {final_test_roc:.4f}")
        print(f"   Final Test PR-AUC: {final_test_pr:.4f}")
        print(f"   Epochs Trained: {len(results['epoch'])}")
        
        # Get enhanced summary
        try:
            enhanced_summary = model.get_enhanced_summary()
            print(f"   Model Parameters: {enhanced_summary['model_complexity']['total_parameters']:,}")
        except:
            print(f"   Model Parameters: {model._count_parameters():,}")
        
        # Cleanup
        import shutil
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        
        return {
            'model_type': 'Enhanced SRINet',
            'test_roc_auc': final_test_roc,
            'test_pr_auc': final_test_pr,
            'training_time': training_time,
            'num_epochs': len(results['epoch']),
            'success': True
        }
        
    except Exception as e:
        print(f"❌ Error in Enhanced SRINet: {e}")
        import traceback
        print(f"Full traceback: {traceback.format_exc()}")
        
        # Cleanup on error
        import shutil
        save_dir = "temp_real_enhanced"
        if os.path.exists(save_dir):
            shutil.rmtree(save_dir)
        
        return {
            'model_type': 'Enhanced SRINet',
            'test_roc_auc': 0.0,
            'test_pr_auc': 0.0,
            'training_time': 0.0,
            'num_epochs': 0,
            'success': False,
            'error': str(e)
        }


def analyze_real_results(normal_results, enhanced_results):
    """Analyze the real test results"""
    print(f"\n{'='*70}")
    print("REAL DATA COMPARISON ANALYSIS")
    print(f"{'='*70}")
    
    if not normal_results['success']:
        print(f"❌ Normal SRINet failed: {normal_results.get('error', 'Unknown error')}")
    
    if not enhanced_results['success']:
        print(f"❌ Enhanced SRINet failed: {enhanced_results.get('error', 'Unknown error')}")
    
    if not (normal_results['success'] and enhanced_results['success']):
        print("⚠️  Cannot perform comparison - one or both models failed")
        return None
    
    # Calculate improvements
    pr_improvement = ((enhanced_results['test_pr_auc'] - normal_results['test_pr_auc']) / 
                     normal_results['test_pr_auc'] * 100) if normal_results['test_pr_auc'] > 0 else 0
    
    roc_improvement = ((enhanced_results['test_roc_auc'] - normal_results['test_roc_auc']) / 
                      normal_results['test_roc_auc'] * 100) if normal_results['test_roc_auc'] > 0 else 0
    
    time_ratio = enhanced_results['training_time'] / normal_results['training_time'] if normal_results['training_time'] > 0 else 0
    
    print(f"\n📊 Performance Comparison:")
    print(f"{'Metric':<20} {'Normal SRINet':<15} {'Enhanced SRINet':<15} {'Improvement':<15}")
    print("-" * 70)
    print(f"{'Test ROC-AUC':<20} {normal_results['test_roc_auc']:<15.4f} {enhanced_results['test_roc_auc']:<15.4f} {roc_improvement:+6.2f}%")
    print(f"{'Test PR-AUC':<20} {normal_results['test_pr_auc']:<15.4f} {enhanced_results['test_pr_auc']:<15.4f} {pr_improvement:+6.2f}%")
    print(f"{'Training Time':<20} {normal_results['training_time']:<15.1f}s {enhanced_results['training_time']:<15.1f}s {time_ratio:.2f}x")
    print(f"{'Epochs':<20} {normal_results['num_epochs']:<15d} {enhanced_results['num_epochs']:<15d} -")
    
    # Evaluation
    print(f"\n🎯 Real-World Performance Assessment:")
    
    if pr_improvement > 5:
        print(f"✅ EXCELLENT: Enhanced SRINet shows significant improvement (+{pr_improvement:.2f}% PR-AUC)")
    elif pr_improvement > 1:
        print(f"✅ GOOD: Enhanced SRINet shows meaningful improvement (+{pr_improvement:.2f}% PR-AUC)")
    elif pr_improvement > 0:
        print(f"⚠️  MARGINAL: Enhanced SRINet shows small improvement (+{pr_improvement:.2f}% PR-AUC)")
    else:
        print(f"❌ NO IMPROVEMENT: Enhanced SRINet did not outperform normal SRINet")
    
    if time_ratio < 2:
        print(f"✅ Training overhead is acceptable ({time_ratio:.2f}x)")
    elif time_ratio < 4:
        print(f"⚠️  Training overhead is moderate ({time_ratio:.2f}x)")
    else:
        print(f"❌ Training overhead is high ({time_ratio:.2f}x)")
    
    # Overall assessment
    if pr_improvement > 1 and enhanced_results['test_pr_auc'] > 0.85:
        print(f"\n🏆 VERDICT: Enhanced SRINet is validated for production use")
        print(f"   Real performance gain: {pr_improvement:.2f}%")
        print(f"   Absolute performance: {enhanced_results['test_pr_auc']:.1%}")
    else:
        print(f"\n⚠️  VERDICT: Enhanced SRINet needs further optimization")
        print(f"   Consider tuning hyperparameters or simplifying enhancements")
    
    return {
        'pr_improvement': pr_improvement,
        'roc_improvement': roc_improvement,
        'time_ratio': time_ratio,
        'enhanced_pr_auc': enhanced_results['test_pr_auc'],
        'normal_pr_auc': normal_results['test_pr_auc']
    }


def save_real_test_results(normal_results, enhanced_results, analysis):
    """Save the real test results"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    results_data = {
        'timestamp': datetime.now().isoformat(),
        'test_type': 'real_data_validation',
        'dataset_info': 'Real Gowalla mobility data',
        'normal_srinet': normal_results,
        'enhanced_srinet': enhanced_results,
        'analysis': analysis
    }
    
    # Ensure results directory exists
    os.makedirs("results", exist_ok=True)
    
    # Save detailed results
    results_file = f"results/real_test_results_{timestamp}.json"
    with open(results_file, 'w') as f:
        json.dump(results_data, f, indent=2)
    
    # Create summary report
    report_file = f"results/real_test_report_{timestamp}.md"
    create_real_test_report(normal_results, enhanced_results, analysis, report_file)
    
    print(f"\n💾 Real test results saved:")
    print(f"📊 Detailed data: {results_file}")
    print(f"📄 Summary report: {report_file}")
    
    return results_file


def create_real_test_report(normal_results, enhanced_results, analysis, report_file):
    """Create a markdown report of the real test results"""
    with open(report_file, 'w') as f:
        f.write("# Real Enhanced SRINet Validation Report\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("## Test Overview\n\n")
        f.write("This report validates the Enhanced SRINet implementation against Normal SRINet using real Gowalla mobility data.\n\n")
        
        f.write("## Results Summary\n\n")
        f.write("| Model | PR-AUC | ROC-AUC | Training Time | Status |\n")
        f.write("|-------|--------|---------|---------------|--------|\n")
        
        normal_status = "✅ Success" if normal_results['success'] else "❌ Failed"
        enhanced_status = "✅ Success" if enhanced_results['success'] else "❌ Failed"
        
        f.write(f"| Normal SRINet | {normal_results['test_pr_auc']:.4f} | {normal_results['test_roc_auc']:.4f} | {normal_results['training_time']:.1f}s | {normal_status} |\n")
        f.write(f"| Enhanced SRINet | {enhanced_results['test_pr_auc']:.4f} | {enhanced_results['test_roc_auc']:.4f} | {enhanced_results['training_time']:.1f}s | {enhanced_status} |\n")
        
        if analysis:
            f.write(f"\n## Performance Analysis\n\n")
            f.write(f"- **PR-AUC Improvement:** {analysis['pr_improvement']:+.2f}%\n")
            f.write(f"- **ROC-AUC Improvement:** {analysis['roc_improvement']:+.2f}%\n")
            f.write(f"- **Training Time Ratio:** {analysis['time_ratio']:.2f}x\n\n")
            
            if analysis['pr_improvement'] > 5:
                f.write("### ✅ Validation Successful\n\n")
                f.write("Enhanced SRINet demonstrates significant real-world performance improvements.\n\n")
            elif analysis['pr_improvement'] > 1:
                f.write("### ✅ Validation Positive\n\n")
                f.write("Enhanced SRINet shows meaningful improvements on real data.\n\n")
            else:
                f.write("### ⚠️ Validation Inconclusive\n\n")
                f.write("Enhanced SRINet did not show expected improvements. Further investigation needed.\n\n")
        
        if not normal_results['success']:
            f.write(f"### Normal SRINet Error\n\n```\n{normal_results.get('error', 'Unknown error')}\n```\n\n")
        
        if not enhanced_results['success']:
            f.write(f"### Enhanced SRINet Error\n\n```\n{enhanced_results.get('error', 'Unknown error')}\n```\n\n")


def main():
    """Main function to run real Enhanced SRINet testing"""
    print("🚀 Real Enhanced SRINet Validation Test")
    print("Testing actual implementation against real data")
    print("=" * 70)
    
    try:
        # Load real data
        adjacency_matrices, user_mapping, poi_mapping, num_users = load_real_data()
        
        # Create configurations
        normal_config = create_normal_config()
        enhanced_config = create_enhanced_config()
        
        # Test normal SRINet
        normal_results = test_normal_srinet(adjacency_matrices, normal_config, num_users)
        
        # Test enhanced SRINet
        enhanced_results = test_enhanced_srinet(adjacency_matrices, enhanced_config, num_users)
        
        # Analyze results
        analysis = analyze_real_results(normal_results, enhanced_results)
        
        # Save results
        save_real_test_results(normal_results, enhanced_results, analysis)
        
        print(f"\n🎉 Real validation test completed!")
        
    except Exception as e:
        print(f"❌ Critical error in main execution: {e}")
        import traceback
        print(f"Full traceback: {traceback.format_exc()}")


if __name__ == "__main__":
    main()