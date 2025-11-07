#!/usr/bin/env python3
"""
Cleanup and Organization Script

This script cleans up temporary files and organizes the project structure
after successful comparison testing of Normal vs Enhanced SRINet.
"""

import os
import shutil
import json
from datetime import datetime

def create_directories():
    """Create organized directory structure"""
    directories = [
        "models/",
        "models/enhanced/",
        "models/normal/", 
        "configs/",
        "results/",
        "results/comparison_2025-11-08/",
        "scripts/",
        "archive/"
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✓ Created directory: {directory}")

def move_configuration_files():
    """Move and rename configuration files meaningfully"""
    config_moves = [
        ("config.json", "configs/srinet_default_config.json"),
        ("config_subset.json", "configs/srinet_subset_config.json"),
        ("config_quick_test.json", "configs/srinet_quick_test_config.json")
    ]
    
    for src, dst in config_moves:
        if os.path.exists(src):
            shutil.move(src, dst)
            print(f"✓ Moved {src} -> {dst}")

def move_model_files():
    """Move trained model files to organized structure"""
    # Move enhanced model
    if os.path.exists("temp_enhanced/best_model.pt"):
        shutil.move("temp_enhanced/best_model.pt", "models/enhanced/srinet_enhanced_best.pt")
        print("✓ Moved enhanced model to models/enhanced/srinet_enhanced_best.pt")
    
    # Move normal model  
    if os.path.exists("temp_normal/best_model.pt"):
        shutil.move("temp_normal/best_model.pt", "models/normal/srinet_normal_best.pt")
        print("✓ Moved normal model to models/normal/srinet_normal_best.pt")

def move_results():
    """Move results to organized structure"""
    result_moves = [
        ("comparison_results.json", "results/comparison_2025-11-08/srinet_comparison_results.json"),
        ("analyze_results.py", "results/comparison_2025-11-08/analyze_comparison_results.py")
    ]
    
    for src, dst in result_moves:
        if os.path.exists(src):
            shutil.move(src, dst)
            print(f"✓ Moved {src} -> {dst}")

def move_scripts():
    """Move scripts to organized structure"""
    script_moves = [
        ("run_comparison.py", "scripts/run_model_comparison.py"),
        ("run_enhanced_srinet.py", "scripts/run_enhanced_srinet.py")
    ]
    
    for src, dst in script_moves:
        if os.path.exists(src):
            shutil.move(src, dst)
            print(f"✓ Moved {src} -> {dst}")

def clean_temporary_files():
    """Remove temporary files and directories"""
    temp_items = [
        "temp_normal/",
        "temp_enhanced/", 
        "data/checkins_subset.csv",  # Temporary subset file
        "__pycache__/",
        ".pytest_cache/"
    ]
    
    for item in temp_items:
        if os.path.exists(item):
            if os.path.isdir(item):
                shutil.rmtree(item)
                print(f"✓ Removed directory: {item}")
            else:
                os.remove(item)
                print(f"✓ Removed file: {item}")

def rename_core_files():
    """Rename core files meaningfully"""
    renames = [
        ("enhanced_srinet.py", "models/enhanced_srinet_implementation.py"),
        ("train.py", "scripts/srinet_training_pipeline.py")
    ]
    
    for src, dst in renames:
        if os.path.exists(src):
            shutil.move(src, dst)
            print(f"✓ Renamed {src} -> {dst}")

def create_summary_report():
    """Create a summary report of the cleanup"""
    report = {
        "cleanup_timestamp": datetime.now().isoformat(),
        "project_structure": {
            "models/": {
                "enhanced/": "Enhanced SRINet model files",
                "normal/": "Normal SRINet model files",
                "enhanced_srinet_implementation.py": "Enhanced SRINet implementation"
            },
            "configs/": "All configuration files for different scenarios",
            "results/": "Training and comparison results",
            "scripts/": "Training and comparison scripts", 
            "data/": "Original preprocessed datasets (kept intact)",
            "src/": "Core source code (kept intact)",
            "notebooks/": "Jupyter notebooks (kept intact)"
        },
        "cleanup_actions": [
            "Removed temporary training directories",
            "Organized model files by type",
            "Moved configuration files to dedicated folder",
            "Archived comparison results with timestamp",
            "Renamed files for better clarity"
        ],
        "comparison_results_summary": {
            "normal_srinet_pr_auc": 0.8750,
            "enhanced_srinet_pr_auc": 0.9814,
            "improvement_percentage": 12.16,
            "recommendation": "Use Enhanced SRINet for production"
        }
    }
    
    with open("PROJECT_STRUCTURE.json", "w") as f:
        json.dump(report, f, indent=2)
    
    print("✓ Created PROJECT_STRUCTURE.json with organization summary")

def create_readme_update():
    """Create an updated README section"""
    readme_update = """
# Project Organization (Updated Nov 8, 2025)

## 📁 Directory Structure

```
srinet/
├── models/                          # Model implementations and saved models
│   ├── enhanced/                    # Enhanced SRINet model files
│   │   └── srinet_enhanced_best.pt  # Best enhanced model (PR-AUC: 98.14%)
│   ├── normal/                      # Normal SRINet model files  
│   │   └── srinet_normal_best.pt    # Best normal model (PR-AUC: 87.50%)
│   └── enhanced_srinet_implementation.py  # Enhanced SRINet code
├── configs/                         # Configuration files
│   ├── srinet_default_config.json  # Default configuration
│   ├── srinet_subset_config.json   # Subset testing configuration
│   └── srinet_quick_test_config.json  # Quick testing configuration
├── results/                         # Training and comparison results
│   └── comparison_2025-11-08/      # Latest comparison results
│       ├── srinet_comparison_results.json  # Detailed metrics
│       └── analyze_comparison_results.py   # Results analysis script
├── scripts/                         # Executable scripts
│   ├── run_model_comparison.py      # Compare Normal vs Enhanced SRINet
│   ├── run_enhanced_srinet.py       # Run Enhanced SRINet
│   └── srinet_training_pipeline.py # Core training pipeline
├── data/                           # Preprocessed datasets (unchanged)
├── src/                            # Core source code (unchanged)
└── notebooks/                      # Jupyter notebooks (unchanged)
```

## 🏆 Latest Results Summary

**Comparison Results (Nov 8, 2025)**
- **Enhanced SRINet**: 98.14% PR-AUC (+12.16% improvement)
- **Normal SRINet**: 87.50% PR-AUC
- **Dataset**: 1,535 real users, Gowalla mobility data
- **Recommendation**: Use Enhanced SRINet for production

## 🚀 Quick Start

```bash
# Run model comparison
python scripts/run_model_comparison.py

# Train enhanced model
python scripts/run_enhanced_srinet.py --config configs/srinet_default_config.json

# Quick test
python scripts/run_enhanced_srinet.py --config configs/srinet_quick_test_config.json
```
"""
    
    with open("ORGANIZATION_UPDATE.md", "w") as f:
        f.write(readme_update)
    
    print("✓ Created ORGANIZATION_UPDATE.md with updated project structure")

def main():
    """Main cleanup function"""
    print("🧹 Starting project cleanup and organization...")
    print("=" * 60)
    
    # Create organized directory structure
    create_directories()
    
    # Move and organize files
    move_configuration_files()
    move_model_files() 
    move_results()
    move_scripts()
    rename_core_files()
    
    # Clean up temporary files
    clean_temporary_files()
    
    # Create documentation
    create_summary_report()
    create_readme_update()
    
    print("=" * 60)
    print("✅ Project cleanup completed successfully!")
    print("\n📋 Summary:")
    print("• Organized models into enhanced/ and normal/ folders")
    print("• Moved configurations to configs/ folder") 
    print("• Archived results with timestamp")
    print("• Cleaned up temporary files")
    print("• Created PROJECT_STRUCTURE.json for reference")
    print("• Created ORGANIZATION_UPDATE.md for documentation")
    print("\n🎯 Next steps:")
    print("• Review PROJECT_STRUCTURE.json for complete organization")
    print("• Use configs/srinet_quick_test_config.json for fast experiments")
    print("• Enhanced SRINet model achieved 98.14% PR-AUC - ready for production!")

if __name__ == "__main__":
    main()