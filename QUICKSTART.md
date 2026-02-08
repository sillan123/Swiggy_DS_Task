# Quick Start Guide

## Setup (5 minutes)

```bash
# 1. Install dependencies
pip install torch pandas numpy scikit-learn tqdm matplotlib seaborn

# 2. Verify data files exist
ls "Swiggy Bangalore.csv"  # Should be present
```

## Generate Data & Train Model (2 minutes)

```bash
# Step 1: Generate training data (from real Swiggy restaurants)
python src/generate_data.py
# Output: 1,500 training examples in data/training_data.json

# Step 2: Build tokenizer
python src/tokenizer.py
# Output: Vocabulary of 596 tokens in data/tokenizer.json

# Step 3: Train model (~40 seconds on laptop CPU)
python src/train.py
# Output: Trained model in models/final_model.pth
```

## Test & Benchmark (1 minute)

```bash
# Run inference and latency benchmark
python src/inference.py
# Output:
# - Latency: ~12ms for 500 restaurants (P95)
# - 5 qualitative examples
```

## Use the Model

```python
from src.inference import RestaurantMatcher
from config import *

# Load model
matcher = RestaurantMatcher(
    model_path='models/final_model.pth',
    tokenizer_path='data/tokenizer.json',
    device='cpu'
)

# Your restaurants
restaurants = ["Punjabi Dhaba", "Chinese Wok", "Pizza Hut", ...]

# Pre-compute embeddings (one-time)
matcher.precompute_restaurant_embeddings(restaurants)

# Search!
results, timing = matcher.rank_restaurants(
    query="butter chicken near me",
    restaurants=restaurants,
    use_cache=True,
    top_k=5
)

# Results
for restaurant, score in results:
    print(f"{restaurant}: {score:.4f}")
```

## Key Files

- `README.md` - Full documentation and results
- `DATA.md` - Data generation details
- `config.py` - All hyperparameters
- `src/model.py` - BiLSTM bi-encoder architecture
- `src/train.py` - Training loop
- `src/inference.py` - Fast inference engine

## Performance Summary

✅ **1.87M parameters** (10M limit)  
✅ **7.15MB model** (20MB limit)  
✅ **12ms latency** for 500 items on CPU (100ms limit)  
✅ **8.3x faster** than requirement



---

**Total time to reproduce**: ~8 minutes  
**Hardware required**: Any laptop with Python
