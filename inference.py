"""
Inference and Benchmarking Script for Query-Restaurant Matching
Tests latency on CPU for 500 restaurant scoring
"""
import torch
import time
import numpy as np
from pathlib import Path
import sys
import pandas as pd

sys.path.append(str(Path(__file__).parent.parent))
from config import *
from src.model import BiEncoderModel
from src.tokenizer import SimpleTokenizer


class RestaurantMatcher:
    """Fast inference engine for restaurant matching"""
    
    def __init__(self, model_path: str, tokenizer_path: str, device: str = 'cpu'):
        """Load model and tokenizer"""
        self.device = device
        
        # Load tokenizer
        self.tokenizer = SimpleTokenizer.load(tokenizer_path)
        
        # Load model
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        model_config = checkpoint['model_config']
        
        self.model = BiEncoderModel(
            vocab_size=model_config['vocab_size'],
            embedding_dim=model_config['embedding_dim'],
            hidden_size=model_config['hidden_size'],
            output_dim=model_config['output_dim'],
            dropout=0.0  # No dropout during inference
        ).to(device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()
        
        print(f"Loaded model from {model_path}")
        print(f"Using device: {device}")
        
        self.max_length = model_config['max_seq_length']
        
        # Pre-computed restaurant embeddings cache
        self.restaurant_cache = {}
        
    @torch.no_grad()
    def encode_query(self, query: str) -> np.ndarray:
        """Encode a single query to embedding vector"""
        query_ids = torch.tensor([self.tokenizer.encode(query, self.max_length)],
                                 dtype=torch.long, device=self.device)
        query_emb = self.model.encode_query(query_ids)
        return query_emb.cpu().numpy()[0]
    
    @torch.no_grad()
    def encode_restaurants(self, restaurants: list) -> np.ndarray:
        """Encode multiple restaurants to embedding matrix"""
        restaurant_ids = []
        for restaurant in restaurants:
            ids = self.tokenizer.encode(restaurant, self.max_length)
            restaurant_ids.append(ids)
        
        restaurant_ids = torch.tensor(restaurant_ids, dtype=torch.long, device=self.device)
        restaurant_embs = self.model.encode_item(restaurant_ids)
        return restaurant_embs.cpu().numpy()
    
    def precompute_restaurant_embeddings(self, restaurants: list):
        """Pre-compute and cache restaurant embeddings"""
        print(f"Pre-computing embeddings for {len(restaurants)} restaurants...")
        start = time.time()
        
        # Batch encode
        batch_size = 128
        all_embeddings = []
        
        for i in range(0, len(restaurants), batch_size):
            batch = restaurants[i:i+batch_size]
            embeddings = self.encode_restaurants(batch)
            all_embeddings.append(embeddings)
        
        all_embeddings = np.vstack(all_embeddings)
        
        # Cache
        for restaurant, embedding in zip(restaurants, all_embeddings):
            self.restaurant_cache[restaurant] = embedding
        
        elapsed = time.time() - start
        print(f"Pre-computed {len(restaurants)} embeddings in {elapsed:.2f}s "
              f"({elapsed/len(restaurants)*1000:.2f}ms per restaurant)")
        
        return all_embeddings
    
    def rank_restaurants(self, query: str, restaurants: list, 
                        use_cache: bool = True, top_k: int = 10) -> list:
        """
        Rank restaurants by relevance to query
        
        Args:
            query: search query
            restaurants: list of restaurant names
            use_cache: whether to use pre-computed embeddings
            top_k: return top K restaurants
        
        Returns:
            list of (restaurant_name, score) tuples
        """
        # Encode query
        start_time = time.time()
        query_emb = self.encode_query(query)
        query_time = time.time() - start_time
        
        # Get restaurant embeddings
        if use_cache:
            restaurant_embs = np.array([self.restaurant_cache[r] for r in restaurants])
            restaurant_time = 0
        else:
            start_time = time.time()
            restaurant_embs = self.encode_restaurants(restaurants)
            restaurant_time = time.time() - start_time
        
        # Compute similarities (dot product since embeddings are normalized)
        start_time = time.time()
        scores = np.dot(restaurant_embs, query_emb)
        similarity_time = time.time() - start_time
        
        # Get top-K
        top_indices = np.argsort(scores)[::-1][:top_k]
        
        total_time = query_time + restaurant_time + similarity_time
        
        results = [(restaurants[i], float(scores[i])) for i in top_indices]
        
        return results, {
            'query_time_ms': query_time * 1000,
            'restaurant_time_ms': restaurant_time * 1000,
            'similarity_time_ms': similarity_time * 1000,
            'total_time_ms': total_time * 1000
        }


def benchmark_latency(matcher: RestaurantMatcher, restaurants: list, 
                     num_runs: int = 100):
    """Benchmark latency for 500 restaurant scoring"""
    
    print(f"\n=== Benchmarking Latency (500 restaurants) ===\n")
    
    # Sample 500 restaurants
    if len(restaurants) > 500:
        test_restaurants = restaurants[:500]
    else:
        test_restaurants = restaurants * (500 // len(restaurants) + 1)
        test_restaurants = test_restaurants[:500]
    
    print(f"Testing with {len(test_restaurants)} restaurants")
    
    # Pre-compute embeddings
    matcher.precompute_restaurant_embeddings(test_restaurants)
    
    # Test queries
    test_queries = [
        "butter chicken near me",
        "biryani delivery",
        "veg thali",
        "chinese food",
        "pizza order",
        "south indian breakfast",
        "dessert",
        "healthy salad"
    ]
    
    # Warm-up
    for query in test_queries[:2]:
        _, _ = matcher.rank_restaurants(query, test_restaurants, use_cache=True)
    
    # Benchmark
    latencies = []
    
    print(f"\nRunning {num_runs} iterations...")
    for i in range(num_runs):
        query = test_queries[i % len(test_queries)]
        
        start = time.time()
        _, timing = matcher.rank_restaurants(query, test_restaurants, use_cache=True)
        latency = (time.time() - start) * 1000  # ms
        
        latencies.append(latency)
        
        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{num_runs} runs complete...")
    
    latencies = np.array(latencies)
    
    print(f"\n=== Latency Results (500 restaurants on CPU) ===")
    print(f"Mean:   {latencies.mean():.2f} ms")
    print(f"Median: {np.median(latencies):.2f} ms")
    print(f"P50:    {np.percentile(latencies, 50):.2f} ms")
    print(f"P95:    {np.percentile(latencies, 95):.2f} ms")
    print(f"P99:    {np.percentile(latencies, 99):.2f} ms")
    print(f"Min:    {latencies.min():.2f} ms")
    print(f"Max:    {latencies.max():.2f} ms")
    
    # Check constraint
    p95_latency = np.percentile(latencies, 95)
    target = CONSTRAINTS['target_latency_ms_cpu']
    
    print(f"\nConstraint Check:")
    print(f"  Target (P95): < {target}ms")
    print(f"  Actual (P95): {p95_latency:.2f}ms")
    if p95_latency < target:
        print(f"  ✅ PASSED ({target - p95_latency:.2f}ms headroom)")
    else:
        print(f"  ❌ FAILED ({p95_latency - target:.2f}ms over)")
    
    return latencies


def qualitative_examples(matcher: RestaurantMatcher, restaurants: list):
    """Generate 5 qualitative examples for README"""
    
    print("\n=== 5 Qualitative Examples ===\n")
    
    # Pre-compute embeddings for all restaurants
    matcher.precompute_restaurant_embeddings(restaurants)
    
    # Test cases
    test_cases = [
        {
            'query': 'butter chicken near me',
            'description': 'Exact dish name query (English)'
        },
        {
            'query': 'biryani chahiye jaldi',
            'description': 'Hinglish query (Hindi + English)'
        },
        {
            'query': 'veg only pure vegetarian',
            'description': 'Dietary preference query'
        },
        {
            'query': 'spicy chinese noodles',
            'description': 'Cuisine + attribute query'
        },
        {
            'query': 'south indian breakfast dosa idli',
            'description': 'Regional cuisine with dishes'
        }
    ]
    
    for i, test in enumerate(test_cases, 1):
        print(f"\nExample {i}: {test['description']}")
        print(f"Query: \"{test['query']}\"")
        print("-" * 60)
        
        results, timing = matcher.rank_restaurants(
            test['query'], restaurants, use_cache=True, top_k=5
        )
        
        print("Top 5 Results:")
        for rank, (restaurant, score) in enumerate(results, 1):
            print(f"  {rank}. {restaurant[:50]:<50} (score: {score:.4f})")
        
        print(f"\nInference Time: {timing['total_time_ms']:.2f}ms")


def main():
    """Main inference and benchmarking"""
    
    print("=== Query-Restaurant Matching Inference ===\n")
    
    # Load real restaurant data
    df = pd.read_csv(RAW_RESTAURANTS_PATH)
    if 'name' in df.columns:
        restaurants = df['name'].dropna().unique().tolist()
    elif 'restaurant' in df.columns:
        restaurants = df['restaurant'].dropna().unique().tolist()
    else:
        restaurants = df.iloc[:, 0].dropna().unique().tolist()
    
    print(f"Loaded {len(restaurants)} restaurants\n")
    
    # Initialize matcher
    model_path = os.path.join(MODEL_DIR, 'final_model.pth')
    matcher = RestaurantMatcher(model_path, TOKENIZER_PATH, device='cpu')
    
    # Benchmark latency
    latencies = benchmark_latency(matcher, restaurants, num_runs=100)
    
    # Qualitative examples
    qualitative_examples(matcher, restaurants[:200])  # Use subset for examples
    
    print("\n Inference and benchmarking complete!")


if __name__ == '__main__':
    main()
