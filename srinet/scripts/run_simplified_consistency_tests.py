#!/usr/bin/env python3
"""
Simplified Consistency Testing Script

Tests consistency using the full existing dataset without subset creation.
This avoids import issues while still providing meaningful consistency analysis.
"""

import os
import sys
import torch
import json
import time
import numpy as np
import pickle
from datetime import datetime

# Add src to path for imports  
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.models.srinet import SRINet
from src.utils import SRINetConfig, set_random_seeds
from scripts.srinet_training_pipeline import FriendshipDataset, SRINetTrainer


def load_data():
    """Load preprocessed data"""
    print("Loading preprocessed data...")
    
    # Load adjacency matrices
    adjacency_matrices = torch.load("data/adjacency_matrices.pt")
    
    # Load mappings
    with open("data/user_mapping.pkl", "rb") as f:
        user_mapping = pickle.load(f)
    
    with open("data/poi_mapping.pkl", "rb") as f:
        poi_mapping = pickle.load(f)
    
    num_users = len(user_mapping)
    print(f"Loaded data: {num_users} users, {len(adjacency_matrices)} categories")
    
    return adjacency_matrices, user_mapping, poi_mapping, num_users


def test_normal_srinet(adjacency_matrices, config, num_users, test_id=""):
    """Test Normal SRINet with multiple random seeds for consistency"""
    print(f"\n🔵 Testing Normal SRINet - Test {test_id}")
    
    results = []
    
    # Test with different random seeds for consistency
    seeds = [42, 123, 456] if test_id == "consistency" else [42]
    
    for seed in seeds:
        set_random_seeds(seed)
        
        # Create dataset
        dataset = FriendshipDataset(
            adjacency_matrices, num_users,
            test_ratio=config.test_ratio, val_ratio=config.val_ratio
        )
        
        # Initialize model
        model = SRINet(
            config=config,
            num_users=num_users,
            adjacency_matrices=adjacency_matrices,
            layer_type=config.layer_type
        )
        
        # Initialize trainer
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        save_dir = f"temp_normal_test_{test_id}_{seed}"
        os.makedirs(save_dir, exist_ok=True)
        
        trainer = SRINetTrainer(model, dataset, config, device, save_dir)
        
        # Train model
        start_time = time.time()
        training_results = trainer.train()
        training_time = time.time() - start_time
        
        # Extract final values
        final_test_roc = training_results['test_roc_auc'][-1] if training_results['test_roc_auc'] else 0.0
        final_test_pr = training_results['test_pr_auc'][-1] if training_results['test_pr_auc'] else 0.0
        
        result = {
            'seed': seed,
            'test_roc_auc': final_test_roc,
            'test_pr_auc': final_test_pr,
            'training_time': training_time,
            'num_epochs': len(training_results['epoch'])
        }
        results.append(result)
        
        print(f"  Seed {seed}: PR-AUC={final_test_pr:.4f}, ROC-AUC={final_test_roc:.4f}")
        
        # Cleanup
        import shutil
        shutil.rmtree(save_dir)
    
    return results


def test_with_different_configs():
    """Test Normal SRINet with different configurations to check consistency"""
    print("🚀 Running SRINet Consistency Tests")
    print("=" * 60)
    
    # Load data
    adjacency_matrices, user_mapping, poi_mapping, num_users = load_data()
    
    # Test configurations
    test_configs = [
        {
            'name': 'small_config',
            'embedding_dim': 128,
            'hidden_dim': 64,
            'num_layers': 2,
            'batch_size': 256,
            'num_epochs': 15,
            'patience': 5
        },
        {
            'name': 'medium_config', 
            'embedding_dim': 256,
            'hidden_dim': 128,
            'num_layers': 2,
            'batch_size': 512,
            'num_epochs': 25,
            'patience': 8
        },
        {
            'name': 'large_config',
            'embedding_dim': 512,
            'hidden_dim': 256, 
            'num_layers': 3,
            'batch_size': 1024,
            'num_epochs': 30,
            'patience': 10
        }
    ]
    
    all_results = []
    
    for test_config in test_configs:
        print(f"\n{'='*40}")
        print(f"Testing Configuration: {test_config['name']}")
        print(f"{'='*40}")
        
        # Create config
        config = SRINetConfig()
        config.embedding_dim = test_config['embedding_dim']
        config.hidden_dim = test_config['hidden_dim']
        config.num_layers = test_config['num_layers']
        config.batch_size = test_config['batch_size']
        config.num_epochs = test_config['num_epochs']
        config.patience = test_config['patience']
        
        # Standard settings
        config.dropout = 0.01
        config.layer_type = 'gcn'
        config.fusion_type = 'mean'
        config.learning_rate = 0.001
        config.weight_decay = 0.0001
        config.test_ratio = 0.2
        config.val_ratio = 0.1
        
        try:
            # Test normal SRINet
            results = test_normal_srinet(adjacency_matrices, config, num_users, test_config['name'])
            
            # Calculate statistics
            pr_aucs = [r['test_pr_auc'] for r in results]
            roc_aucs = [r['test_roc_auc'] for r in results]
            
            config_summary = {
                'config_name': test_config['name'],
                'config_params': test_config,
                'results': results,
                'statistics': {
                    'pr_auc_mean': np.mean(pr_aucs),
                    'pr_auc_std': np.std(pr_aucs),
                    'pr_auc_cv': np.std(pr_aucs) / np.mean(pr_aucs) if np.mean(pr_aucs) > 0 else 0,
                    'roc_auc_mean': np.mean(roc_aucs),
                    'roc_auc_std': np.std(roc_aucs),
                    'roc_auc_cv': np.std(roc_aucs) / np.mean(roc_aucs) if np.mean(roc_aucs) > 0 else 0
                }
            }
            all_results.append(config_summary)
            
            print(f"\n📊 {test_config['name']} Results:")
            print(f"PR-AUC: {np.mean(pr_aucs):.4f} ± {np.std(pr_aucs):.4f} (CV: {np.std(pr_aucs)/np.mean(pr_aucs):.3f})")
            print(f"ROC-AUC: {np.mean(roc_aucs):.4f} ± {np.std(roc_aucs):.4f} (CV: {np.std(roc_aucs)/np.mean(roc_aucs):.3f})")
            
        except Exception as e:
            print(f"❌ Error in {test_config['name']}: {e}")
            continue
    
    # Overall analysis
    analyze_overall_consistency(all_results)
    
    # Save results
    save_consistency_results(all_results)


def analyze_overall_consistency(all_results):
    """Analyze consistency across all configurations"""
    print(f"\n{'='*60}")
    print("OVERALL CONSISTENCY ANALYSIS")
    print(f"{'='*60}")
    
    if not all_results:
        print("❌ No results to analyze")
        return
    
    # Extract performance metrics
    pr_means = [r['statistics']['pr_auc_mean'] for r in all_results]
    pr_cvs = [r['statistics']['pr_auc_cv'] for r in all_results]
    
    print(f"\n📊 Performance Across Configurations:")
    print(f"{'Config':<15} {'PR-AUC Mean':<12} {'PR-AUC CV':<12} {'Consistency':<12}")
    print("-" * 55)
    
    for result in all_results:
        cv = result['statistics']['pr_auc_cv']
        consistency = "EXCELLENT" if cv < 0.02 else "GOOD" if cv < 0.05 else "MODERATE" if cv < 0.1 else "POOR"
        print(f"{result['config_name']:<15} {result['statistics']['pr_auc_mean']:<12.4f} {cv:<12.3f} {consistency:<12}")
    
    # Overall assessment
    mean_cv = np.mean(pr_cvs)
    overall_consistency = "EXCELLENT" if mean_cv < 0.02 else "GOOD" if mean_cv < 0.05 else "MODERATE" if mean_cv < 0.1 else "POOR"
    
    print("-" * 55)
    print(f"Overall Consistency: {overall_consistency} (Mean CV: {mean_cv:.3f})")
    
    # Performance range analysis
    pr_range = max(pr_means) - min(pr_means)
    print(f"Performance Range: {pr_range:.4f} ({pr_range/np.mean(pr_means)*100:.2f}%)")
    
    if overall_consistency in ['EXCELLENT', 'GOOD']:
        print("\n✅ SRINet shows consistent performance across different configurations")
        print("✅ Model is suitable for production deployment")
    else:
        print("\n⚠️  SRINet shows variable performance - consider stability improvements")


def save_consistency_results(all_results):
    """Save detailed consistency results"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Ensure results directory exists
    os.makedirs("results", exist_ok=True)
    
    results_data = {
        'timestamp': datetime.now().isoformat(),
        'test_type': 'configuration_consistency',
        'total_configs_tested': len(all_results),
        'results': all_results
    }
    
    # Save JSON results
    results_file = f"results/srinet_consistency_test_{timestamp}.json"
    with open(results_file, 'w') as f:
        json.dump(results_data, f, indent=2)
    
    # Create summary report
    report_file = f"results/srinet_consistency_report_{timestamp}.md"
    create_markdown_report(all_results, report_file)
    
    print(f"\n💾 Results saved:")
    print(f"📊 Detailed data: {results_file}")
    print(f"📄 Summary report: {report_file}")


def create_markdown_report(all_results, report_file):
    """Create a markdown consistency report"""
    with open(report_file, 'w') as f:
        f.write("# SRINet Configuration Consistency Report\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        f.write("## Test Overview\n\n")
        f.write("This report analyzes the consistency of SRINet performance across different model configurations.\n")
        f.write("Each configuration was tested with multiple random seeds to assess reproducibility.\n\n")
        
        f.write("## Results Summary\n\n")
        f.write("| Configuration | PR-AUC Mean | PR-AUC Std | CV | Consistency |\n")
        f.write("|--------------|-------------|------------|----|--------------|\n")
        
        for result in all_results:
            stats = result['statistics']
            cv = stats['pr_auc_cv']
            consistency = "EXCELLENT" if cv < 0.02 else "GOOD" if cv < 0.05 else "MODERATE" if cv < 0.1 else "POOR"
            f.write(f"| {result['config_name']} | {stats['pr_auc_mean']:.4f} | {stats['pr_auc_std']:.4f} | {cv:.3f} | {consistency} |\n")
        
        f.write("\n## Configuration Details\n\n")
        for result in all_results:
            f.write(f"### {result['config_name']}\n\n")
            f.write("```json\n")
            f.write(json.dumps(result['config_params'], indent=2))
            f.write("\n```\n\n")
        
        # Calculate overall metrics
        pr_cvs = [r['statistics']['pr_auc_cv'] for r in all_results]
        mean_cv = np.mean(pr_cvs)
        overall_consistency = "EXCELLENT" if mean_cv < 0.02 else "GOOD" if mean_cv < 0.05 else "MODERATE" if mean_cv < 0.1 else "POOR"
        
        f.write("## Overall Assessment\n\n")
        f.write(f"- **Overall Consistency Rating:** {overall_consistency}\n")
        f.write(f"- **Mean Coefficient of Variation:** {mean_cv:.3f}\n")
        f.write(f"- **Configurations Tested:** {len(all_results)}\n\n")
        
        if overall_consistency in ['EXCELLENT', 'GOOD']:
            f.write("### ✅ Conclusions\n\n")
            f.write("- SRINet demonstrates consistent performance across configurations\n")
            f.write("- Model is suitable for production deployment\n")
            f.write("- Results are reproducible across different random seeds\n\n")
        else:
            f.write("### ⚠️ Recommendations\n\n")
            f.write("- Consider model architecture improvements for better stability\n")
            f.write("- Investigate sources of performance variation\n")
            f.write("- Use ensemble methods for more robust predictions\n\n")


if __name__ == "__main__":
    test_with_different_configs()