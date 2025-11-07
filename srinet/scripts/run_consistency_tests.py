#!/usr/bin/env python3
"""
Consistency Testing Script for SRINet Models

This script runs comparison tests on multiple dataset sizes to validate
the consistency and reliability of Normal vs Enhanced SRINet performance.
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
import matplotlib.pyplot as plt
import seaborn as sns

# Add paths for imports
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
sys.path.append(project_root)
sys.path.append(os.path.join(project_root, 'models'))

from src.models.srinet import SRINet
from enhanced_srinet_implementation import EnhancedSRINet, EnhancedSRINetConfig
from src.utils import SRINetConfig, set_random_seeds
from srinet_training_pipeline import FriendshipDataset, SRINetTrainer


class ConsistencyTester:
    """Test consistency of model performance across different data sizes"""
    
    def __init__(self):
        self.results = []
        self.test_configs = [
            'configs/srinet_subset_config.json',  # Original small test
            'configs/srinet_large_subset_50k.json',  # Medium test  
            'configs/srinet_large_subset_100k.json'  # Large test
        ]
    
    def load_data(self):
        """Load preprocessed data"""
        print("Loading preprocessed data...")
        
        # Load adjacency matrices
        self.adjacency_matrices = torch.load("data/adjacency_matrices.pt")
        
        # Load mappings
        with open("data/user_mapping.pkl", "rb") as f:
            self.user_mapping = pickle.load(f)
        
        with open("data/poi_mapping.pkl", "rb") as f:
            self.poi_mapping = pickle.load(f)
        
        self.num_users = len(self.user_mapping)
        print(f"Loaded data: {self.num_users} users, {len(self.adjacency_matrices)} categories")
    
    def run_single_comparison(self, config_path, test_name):
        """Run comparison for a single configuration"""
        print(f"\n{'='*80}")
        print(f"RUNNING CONSISTENCY TEST: {test_name}")
        print(f"Configuration: {config_path}")
        print(f"{'='*80}")
        
        # Load configuration
        with open(config_path, 'r') as f:
            config_dict = json.load(f)
        
        config = SRINetConfig()
        for key, value in config_dict.items():
            if hasattr(config, key):
                setattr(config, key, value)
        
        # Create dataset
        dataset = FriendshipDataset(
            self.adjacency_matrices, 
            self.num_users,
            test_ratio=config.test_ratio,
            val_ratio=config.val_ratio
        )
        
        # Test both models
        normal_results = self.test_normal_srinet(dataset, config, test_name)
        enhanced_results = self.test_enhanced_srinet(dataset, config, test_name)
        
        # Calculate improvement
        pr_improvement = ((enhanced_results['test_pr_auc'] - normal_results['test_pr_auc']) / 
                         normal_results['test_pr_auc'] * 100)
        roc_improvement = ((enhanced_results['test_roc_auc'] - normal_results['test_roc_auc']) / 
                          normal_results['test_roc_auc'] * 100)
        
        test_result = {
            'test_name': test_name,
            'config_path': config_path,
            'dataset_info': {
                'num_users': self.num_users,
                'num_categories': len(self.adjacency_matrices),
                'total_edges': sum(data['edge_index'].shape[1] for data in self.adjacency_matrices.values())
            },
            'normal_srinet': normal_results,
            'enhanced_srinet': enhanced_results,
            'improvements': {
                'pr_auc_improvement': pr_improvement,
                'roc_auc_improvement': roc_improvement,
                'training_time_ratio': enhanced_results['training_time'] / normal_results['training_time']
            }
        }
        
        self.results.append(test_result)
        return test_result
    
    def test_normal_srinet(self, dataset, config, test_name):
        """Test Normal SRINet"""
        print(f"\n🔵 Testing Normal SRINet - {test_name}")
        
        set_random_seeds(42)
        
        # Initialize model
        model = SRINet(
            config=config,
            num_users=self.num_users,
            adjacency_matrices=self.adjacency_matrices,
            layer_type=config.layer_type
        )
        
        # Initialize trainer
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        save_dir = f"temp_normal_{test_name}"
        os.makedirs(save_dir, exist_ok=True)
        
        trainer = SRINetTrainer(model, dataset, config, device, save_dir)
        
        # Train model
        start_time = time.time()
        results = trainer.train()
        training_time = time.time() - start_time
        
        # Extract final values
        final_test_roc = results['test_roc_auc'][-1] if results['test_roc_auc'] else 0.0
        final_test_pr = results['test_pr_auc'][-1] if results['test_pr_auc'] else 0.0
        
        print(f"✅ Normal SRINet - {test_name}: PR-AUC={final_test_pr:.4f}, Time={training_time:.1f}s")
        
        # Cleanup
        import shutil
        shutil.rmtree(save_dir)
        
        return {
            'test_roc_auc': final_test_roc,
            'test_pr_auc': final_test_pr,
            'training_time': training_time,
            'num_epochs': len(results['epoch'])
        }
    
    def test_enhanced_srinet(self, dataset, config, test_name):
        """Test Enhanced SRINet"""
        print(f"\n🟢 Testing Enhanced SRINet - {test_name}")
        
        set_random_seeds(42)
        
        # Create enhanced config
        enhanced_config = EnhancedSRINetConfig()
        
        # Copy base parameters
        for attr in ['embedding_dim', 'hidden_dim', 'num_layers', 'dropout', 
                    'learning_rate', 'weight_decay', 'batch_size', 'num_epochs', 
                    'patience', 'test_ratio', 'val_ratio']:
            if hasattr(config, attr):
                setattr(enhanced_config, attr, getattr(config, attr))
        
        # Enable scaled enhancements
        enhanced_config.pe_dim = 8  # Smaller for consistency across sizes
        enhanced_config.layer_type = 'gat'
        enhanced_config.contrastive_weight = 0.05
        enhanced_config.edge_dropout = 0.05
        enhanced_config.use_residual = True
        enhanced_config.fusion_type = 'attention'
        
        # Initialize model
        model = EnhancedSRINet(
            config=enhanced_config,
            num_users=self.num_users,
            adjacency_matrices=self.adjacency_matrices,
            layer_type=enhanced_config.layer_type
        )
        
        # Initialize trainer
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        save_dir = f"temp_enhanced_{test_name}"
        os.makedirs(save_dir, exist_ok=True)
        
        trainer = SRINetTrainer(model, dataset, enhanced_config, device, save_dir)
        
        # Train model
        start_time = time.time()
        results = trainer.train()
        training_time = time.time() - start_time
        
        # Extract final values
        final_test_roc = results['test_roc_auc'][-1] if results['test_roc_auc'] else 0.0
        final_test_pr = results['test_pr_auc'][-1] if results['test_pr_auc'] else 0.0
        
        print(f"✅ Enhanced SRINet - {test_name}: PR-AUC={final_test_pr:.4f}, Time={training_time:.1f}s")
        
        # Cleanup
        import shutil
        shutil.rmtree(save_dir)
        
        return {
            'test_roc_auc': final_test_roc,
            'test_pr_auc': final_test_pr,
            'training_time': training_time,
            'num_epochs': len(results['epoch'])
        }
    
    def analyze_consistency(self):
        """Analyze consistency across different test sizes"""
        print(f"\n{'='*80}")
        print("CONSISTENCY ANALYSIS")
        print(f"{'='*80}")
        
        # Extract metrics
        test_names = [r['test_name'] for r in self.results]
        normal_pr = [r['normal_srinet']['test_pr_auc'] for r in self.results]
        enhanced_pr = [r['enhanced_srinet']['test_pr_auc'] for r in self.results]
        improvements = [r['improvements']['pr_auc_improvement'] for r in self.results]
        
        # Statistical analysis
        improvement_mean = np.mean(improvements)
        improvement_std = np.std(improvements)
        improvement_cv = improvement_std / improvement_mean if improvement_mean != 0 else 0
        
        print(f"\n📊 Performance Consistency Analysis:")
        print(f"{'Test Name':<20} {'Normal PR-AUC':<15} {'Enhanced PR-AUC':<15} {'Improvement':<12}")
        print("-" * 70)
        
        for i, result in enumerate(self.results):
            print(f"{result['test_name']:<20} {normal_pr[i]:<15.4f} {enhanced_pr[i]:<15.4f} {improvements[i]:+6.2f}%")
        
        print("-" * 70)
        print(f"{'STATISTICS':<20}")
        print(f"Mean Improvement: {improvement_mean:+6.2f}%")
        print(f"Std Deviation: {improvement_std:6.2f}%")
        print(f"Coefficient of Variation: {improvement_cv:.3f}")
        
        # Consistency evaluation
        if improvement_cv < 0.1:
            consistency = "EXCELLENT"
        elif improvement_cv < 0.2:
            consistency = "GOOD"
        elif improvement_cv < 0.3:
            consistency = "MODERATE"
        else:
            consistency = "POOR"
        
        print(f"\n🎯 Consistency Rating: {consistency}")
        
        if all(imp > 5 for imp in improvements):
            print("✅ Enhanced SRINet consistently outperforms Normal SRINet")
        else:
            print("⚠️  Inconsistent performance across test sizes")
        
        return {
            'improvement_mean': improvement_mean,
            'improvement_std': improvement_std,
            'coefficient_of_variation': improvement_cv,
            'consistency_rating': consistency,
            'all_positive_improvements': all(imp > 0 for imp in improvements)
        }
    
    def save_detailed_results(self):
        """Save detailed results and create visualizations"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save raw results
        results_file = f"results/consistency_test_{timestamp}.json"
        os.makedirs("results", exist_ok=True)
        
        with open(results_file, 'w') as f:
            json.dump({
                'timestamp': datetime.now().isoformat(),
                'test_results': self.results,
                'consistency_analysis': self.analyze_consistency()
            }, f, indent=2)
        
        print(f"\n💾 Detailed results saved to: {results_file}")
        
        # Create summary report
        self.create_summary_report(timestamp)
        
        return results_file
    
    def create_summary_report(self, timestamp):
        """Create a markdown summary report"""
        report_file = f"results/consistency_report_{timestamp}.md"
        
        with open(report_file, 'w') as f:
            f.write(f"# SRINet Consistency Test Report\n\n")
            f.write(f"**Date:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
            f.write(f"## Test Overview\n\n")
            f.write(f"This report documents the consistency of Enhanced SRINet performance across different dataset sizes.\n\n")
            
            # Results table
            f.write(f"## Results Summary\n\n")
            f.write(f"| Test Configuration | Normal SRINet PR-AUC | Enhanced SRINet PR-AUC | Improvement |\n")
            f.write(f"|-------------------|---------------------|------------------------|-------------|\n")
            
            for result in self.results:
                normal_pr = result['normal_srinet']['test_pr_auc']
                enhanced_pr = result['enhanced_srinet']['test_pr_auc']
                improvement = result['improvements']['pr_auc_improvement']
                f.write(f"| {result['test_name']} | {normal_pr:.4f} | {enhanced_pr:.4f} | +{improvement:.2f}% |\n")
            
            # Analysis
            analysis = self.analyze_consistency()
            f.write(f"\n## Consistency Analysis\n\n")
            f.write(f"- **Mean Improvement:** {analysis['improvement_mean']:+.2f}%\n")
            f.write(f"- **Standard Deviation:** {analysis['improvement_std']:.2f}%\n")
            f.write(f"- **Coefficient of Variation:** {analysis['coefficient_of_variation']:.3f}\n")
            f.write(f"- **Consistency Rating:** {analysis['consistency_rating']}\n\n")
            
            if analysis['all_positive_improvements']:
                f.write(f"✅ **Conclusion:** Enhanced SRINet consistently outperforms Normal SRINet across all test sizes.\n\n")
            else:
                f.write(f"⚠️  **Conclusion:** Performance varies across test sizes - further investigation needed.\n\n")
            
            # Recommendations
            f.write(f"## Recommendations\n\n")
            if analysis['consistency_rating'] in ['EXCELLENT', 'GOOD']:
                f.write(f"1. **Deploy Enhanced SRINet** - Consistent performance improvement demonstrated\n")
                f.write(f"2. **Use production configuration** based on largest successful test\n")
            else:
                f.write(f"1. **Further testing recommended** - Investigate performance variations\n")
                f.write(f"2. **Consider model stability improvements**\n")
        
        print(f"📄 Summary report saved to: {report_file}")
    
    def run_all_tests(self):
        """Run all consistency tests"""
        print("🚀 Starting SRINet Consistency Testing Suite")
        print(f"Testing {len(self.test_configs)} different configurations")
        
        # Load data once
        self.load_data()
        
        # Run each test
        for config_path in self.test_configs:
            test_name = os.path.basename(config_path).replace('.json', '').replace('srinet_', '')
            try:
                self.run_single_comparison(config_path, test_name)
            except Exception as e:
                print(f"❌ Error in test {test_name}: {e}")
                continue
        
        # Analyze and save results
        if self.results:
            self.analyze_consistency()
            results_file = self.save_detailed_results()
            
            print(f"\n🎉 Consistency testing completed!")
            print(f"📊 {len(self.results)} tests completed successfully")
            print(f"📁 Results saved to: {results_file}")
        else:
            print("❌ No tests completed successfully")


def main():
    """Main function"""
    tester = ConsistencyTester()
    tester.run_all_tests()


if __name__ == "__main__":
    main()