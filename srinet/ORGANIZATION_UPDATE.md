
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
