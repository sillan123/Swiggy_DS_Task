"""
Configuration file for Task A: Query-Restaurant Matcher
"""
import os

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, 'data')
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')
SRC_DIR = os.path.join(PROJECT_ROOT, 'src')

# Data files
RAW_RESTAURANTS_PATH = os.path.join(PROJECT_ROOT, 'Swiggy Bangalore.csv')
TRAINING_DATA_PATH = os.path.join(DATA_DIR, 'training_data_llm.json')
VOCAB_PATH = os.path.join(DATA_DIR, 'vocab.json')
TOKENIZER_PATH = os.path.join(DATA_DIR, 'tokenizer.json')

# Model hyperparameters
MODEL_CONFIG = {
    'vocab_size': 10000,
    'embedding_dim': 128,
    'hidden_size': 128,
    'output_dim': 128,
    'dropout': 0.1,
    'max_seq_length': 32,
}

# Training hyperparameters
TRAINING_CONFIG = {
    'batch_size': 32,
    'learning_rate': 1e-3,
    'num_epochs': 20,
    'warmup_steps': 100,
    'weight_decay': 1e-4,
    'temperature': 0.07,  # for contrastive loss
    'num_negatives': 4,   # negatives per positive
}

# Evaluation config
EVAL_CONFIG = {
    'val_split': 0.15,
    'test_split': 0.15,
    'random_seed': 42,
}

# Constraints (from assignment)
CONSTRAINTS = {
    'max_params': 10_000_000,  # 10M parameters
    'max_model_size_mb': 20,    # 20MB
    'target_latency_ms_cpu': 100,  # for 500 items
    'target_latency_ms_gpu': 20,   # for 500 items
}

# Data generation config
DATA_GEN_CONFIG = {
    'num_queries': 100,  # base queries to generate
    'augmentation_factor': 5,  # expand to 500 total
    'categories': [
        'exact_dish',
        'misspelled_dish',
        'cuisine_type',
        'dietary_preference',
        'occasion_based',
        'attribute_based',
        'hinglish',
        'vague_exploratory'
    ]
}
