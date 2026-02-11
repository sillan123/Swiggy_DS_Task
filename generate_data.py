"""
Generate synthetic training data for Task A: Query-Restaurant Matching
This script creates the training dataset using the existing Swiggy Bangalore data
and synthetic query generation.
"""
import json
import random
import pandas as pd
import numpy as np
from pathlib import Path
import sys
from typing import List, Dict, Tuple

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))
from config import *
from src.data_generation_prompts import HINGLISH_TERMS, DISH_CATEGORIES, RESTAURANT_TYPES

random.seed(EVAL_CONFIG['random_seed'])
np.random.seed(EVAL_CONFIG['random_seed'])


class DataGenerator:
    """Generate training data for query-restaurant matching"""
    
    def __init__(self, restaurants_csv_path: str):
        """Load existing restaurant data"""
        self.df = pd.read_csv(restaurants_csv_path)
        print(f"Loaded {len(self.df)} restaurants from {restaurants_csv_path}")
        
        # Clean and prepare restaurant names
        if 'name' in self.df.columns:
            self.restaurant_names = self.df['name'].dropna().unique().tolist()
        elif 'restaurant' in self.df.columns:
            self.restaurant_names = self.df['restaurant'].dropna().unique().tolist()
        else:
            # Use first column as restaurant names
            self.restaurant_names = self.df.iloc[:, 0].dropna().unique().tolist()
        
        print(f"Extracted {len(self.restaurant_names)} unique restaurant names")
        
    def generate_synthetic_queries(self) -> List[Dict]:
        """Generate synthetic query-restaurant pairs"""
        
        print("\n=== Generating Synthetic Training Data ===\n")
        
        data = []
        
        # Category 1: Exact dish names (12-13 examples)
        data.extend(self._generate_exact_dish_queries(13))
        
        # Category 2: Misspelled dishes (12-13 examples)
        data.extend(self._generate_misspelled_queries(13))
        
        # Category 3: Cuisine types (12-13 examples)
        data.extend(self._generate_cuisine_queries(13))
        
        # Category 4: Dietary preferences (12-13 examples)
        data.extend(self._generate_dietary_queries(13))
        
        # Category 5: Occasion-based (12-13 examples)
        data.extend(self._generate_occasion_queries(12))
        
        # Category 6: Attribute-based (12-13 examples)
        data.extend(self._generate_attribute_queries(12))
        
        # Category 7: Hinglish (12-13 examples)
        data.extend(self._generate_hinglish_queries(12))
        
        # Category 8: Vague/exploratory (12 examples)
        data.extend(self._generate_vague_queries(12))
        
        print(f"\nGenerated {len(data)} base query-restaurant scenarios")
        return data
    
    def _get_random_restaurants(self, n: int = 3) -> List[str]:
        """Get n random restaurant names"""
        return random.sample(self.restaurant_names, min(n, len(self.restaurant_names)))
    
    def _create_scenario(self, query: str, category: str, 
                        positive_restaurant: str, 
                        moderate_restaurants: List[str],
                        negative_restaurants: List[str]) -> Dict:
        """Create a query-restaurant scenario"""
        restaurants = []
        
        # Positive match
        restaurants.append({
            'name': positive_restaurant,
            'score': round(random.uniform(0.85, 1.0), 2),
            'reason': 'highly relevant'
        })
        
        # Moderate matches
        for rest in moderate_restaurants[:1]:  # Take 1
            restaurants.append({
                'name': rest,
                'score': round(random.uniform(0.3, 0.6), 2),
                'reason': 'somewhat relevant'
            })
        
        # Negative matches
        for rest in negative_restaurants[:1]:  # Take 1
            restaurants.append({
                'name': rest,
                'score': round(random.uniform(0.0, 0.2), 2),
                'reason': 'not relevant'
            })
        
        return {
            'query': query,
            'category': category,
            'restaurants': restaurants
        }
    
    def _generate_exact_dish_queries(self, n: int) -> List[Dict]:
        """Generate queries for exact dish names"""
        print(f"Generating {n} exact dish queries...")
        
        queries = [
            ('butter chicken', 'north indian'),
            ('chicken biryani', 'biryani'),
            ('masala dosa', 'south indian'),
            ('paneer tikka', 'north indian'),
            ('veg fried rice', 'chinese'),
            ('margherita pizza', 'pizza'),
            ('dal makhani', 'north indian'),
            ('idli sambhar', 'south indian'),
            ('chicken tikka', 'north indian'),
            ('veg biryani', 'biryani'),
            ('hakka noodles', 'chinese'),
            ('pav bhaji', 'street food'),
            ('gulab jamun', 'dessert'),
        ]
        
        scenarios = []
        for query, dish_type in queries[:n]:
            # Find restaurants with keywords
            positive_keywords = ['biryani', 'north indian', 'south indian', 'chinese', 
                               'pizza', 'dhaba', 'udupi', 'punjabi', 'kitchen']
            
            positive = random.choice([r for r in self.restaurant_names 
                                    if any(kw in r.lower() for kw in [dish_type])] 
                                   or self.restaurant_names[:5])
            
            moderate = self._get_random_restaurants(2)
            negative = self._get_random_restaurants(2)
            
            scenarios.append(self._create_scenario(
                query, 'exact_dish', positive, moderate, negative
            ))
        
        return scenarios
    
    def _generate_misspelled_queries(self, n: int) -> List[Dict]:
        """Generate queries with typos"""
        print(f"Generating {n} misspelled queries...")
        
        misspelled = [
            'chiken biryani', 'panir tikka', 'dosa masla', 'buttter chicken',
            'biriyani', 'panner butter masala', 'hakka noodels', 'idli sambar',
            'veg freid rice', 'margherita piza', 'dal makhni', 'chicken tikk',
            'gulaab jamun'
        ]
        
        scenarios = []
        for query in misspelled[:n]:
            positive = random.choice(self.restaurant_names[:20])
            moderate = self._get_random_restaurants(2)
            negative = self._get_random_restaurants(2)
            
            scenarios.append(self._create_scenario(
                query, 'misspelled_dish', positive, moderate, negative
            ))
        
        return scenarios
    
    def _generate_cuisine_queries(self, n: int) -> List[Dict]:
        """Generate cuisine-based queries"""
        print(f"Generating {n} cuisine queries...")
        
        cuisines = [
            'north indian food', 'south indian restaurant', 'chinese food',
            'italian', 'fast food', 'biryani place', 'pure veg restaurant',
            'non veg', 'punjabi dhaba', 'udupi restaurant', 'continental food',
            'bakery', 'dessert shop'
        ]
        
        scenarios = []
        for query in cuisines[:n]:
            # Try to match restaurants with cuisine keywords
            matching = [r for r in self.restaurant_names 
                       if any(word in r.lower() for word in query.split())]
            
            positive = matching[0] if matching else random.choice(self.restaurant_names)
            moderate = self._get_random_restaurants(2)
            negative = self._get_random_restaurants(2)
            
            scenarios.append(self._create_scenario(
                query, 'cuisine_type', positive, moderate, negative
            ))
        
        return scenarios
    
    def _generate_dietary_queries(self, n: int) -> List[Dict]:
        """Generate dietary preference queries"""
        print(f"Generating {n} dietary queries...")
        
        dietary = [
            'veg only', 'pure veg', 'non veg', 'jain food', 'vegan options',
            'keto friendly', 'healthy food', 'low calorie', 'gluten free',
            'sugar free dessert', 'veg biryani', 'chicken dishes', 'egg dishes'
        ]
        
        scenarios = []
        for query in dietary[:n]:
            # Find veg/non-veg restaurants
            if 'veg' in query.lower():
                matching = [r for r in self.restaurant_names if 'veg' in r.lower()]
                positive = matching[0] if matching else random.choice(self.restaurant_names)
            else:
                positive = random.choice(self.restaurant_names)
            
            moderate = self._get_random_restaurants(2)
            negative = self._get_random_restaurants(2)
            
            scenarios.append(self._create_scenario(
                query, 'dietary_preference', positive, moderate, negative
            ))
        
        return scenarios
    
    def _generate_occasion_queries(self, n: int) -> List[Dict]:
        """Generate occasion-based queries"""
        print(f"Generating {n} occasion queries...")
        
        occasions = [
            'quick lunch', 'breakfast delivery', 'dinner tonight', 'party order',
            'birthday cake', 'late night food', 'office lunch', 'family dinner',
            'weekend brunch', 'midnight snacks', 'bulk order', 'catering'
        ]
        
        scenarios = []
        for query in occasions[:n]:
            positive = random.choice(self.restaurant_names)
            moderate = self._get_random_restaurants(2)
            negative = self._get_random_restaurants(2)
            
            scenarios.append(self._create_scenario(
                query, 'occasion_based', positive, moderate, negative
            ))
        
        return scenarios
    
    def _generate_attribute_queries(self, n: int) -> List[Dict]:
        """Generate attribute-based queries"""
        print(f"Generating {n} attribute queries...")
        
        attributes = [
            'spicy food', 'less oily', 'extra spicy biryani', 'mild curry',
            'budget friendly', 'premium restaurant', 'best rated', 'fastest delivery',
            'fresh food', 'homemade taste', 'authentic north indian', 'street style'
        ]
        
        scenarios = []
        for query in attributes[:n]:
            positive = random.choice(self.restaurant_names)
            moderate = self._get_random_restaurants(2)
            negative = self._get_random_restaurants(2)
            
            scenarios.append(self._create_scenario(
                query, 'attribute_based', positive, moderate, negative
            ))
        
        return scenarios
    
    def _generate_hinglish_queries(self, n: int) -> List[Dict]:
        """Generate Hinglish queries"""
        print(f"Generating {n} Hinglish queries...")
        
        hinglish = [
            'kuch acha khana', 'biryani chahiye', 'teekha khana', 'jaldi delivery',
            'aaj kya khaye', 'kuch chatpata', 'meetha chahiye', 'ghar jaisa khana',
            'masaledar chicken', 'accha restaurant', 'sasta aur accha', 'best biryani'
        ]
        
        scenarios = []
        for query in hinglish[:n]:
            positive = random.choice(self.restaurant_names)
            moderate = self._get_random_restaurants(2)
            negative = self._get_random_restaurants(2)
            
            scenarios.append(self._create_scenario(
                query, 'hinglish', positive, moderate, negative
            ))
        
        return scenarios
    
    def _generate_vague_queries(self, n: int) -> List[Dict]:
        """Generate vague/exploratory queries"""
        print(f"Generating {n} vague queries...")
        
        vague = [
            'something light', 'heavy meal', 'good food', 'best restaurant',
            'tasty food', 'new place', 'popular restaurant', 'trending',
            'recommended', 'nearby restaurant', 'open now', 'top rated'
        ]
        
        scenarios = []
        for query in vague[:n]:
            positive = random.choice(self.restaurant_names)
            moderate = self._get_random_restaurants(2)
            negative = self._get_random_restaurants(2)
            
            scenarios.append(self._create_scenario(
                query, 'vague_exploratory', positive, moderate, negative
            ))
        
        return scenarios
    
    def expand_data(self, base_data: List[Dict], target_size: int = 500) -> List[Dict]:
        """Expand base data with augmentations to reach target size"""
        print(f"\n=== Expanding data from {len(base_data)} to {target_size} ===\n")
        
        expanded = []
        
        for item in base_data:
            # Add original
            expanded.append(item)
            
            # Generate variations
            num_variations = (target_size // len(base_data)) - 1
            
            for _ in range(num_variations):
                varied_query = self._augment_query(item['query'])
                
                varied_item = item.copy()
                varied_item['query'] = varied_query
                expanded.append(varied_item)
        
        # Shuffle and trim to exact size
        random.shuffle(expanded)
        return expanded[:target_size]
    
    def _augment_query(self, query: str) -> str:
        """Create variations of a query"""
        variations = []
        
        # Add "near me"
        if 'near me' not in query:
            variations.append(f"{query} near me")
        
        # Add "delivery"
        variations.append(f"{query} delivery")
        variations.append(f"order {query}")
        
        # Add time-based
        variations.append(f"{query} today")
        variations.append(f"{query} now")
        
        # Just the query
        variations.append(query)
        
        return random.choice(variations)
    
    def flatten_to_training_format(self, data: List[Dict]) -> List[Dict]:
        """Convert scenarios to training examples (query, item, label)"""
        print("\n=== Converting to training format ===\n")
        
        training_examples = []
        
        for scenario in data:
            query = scenario['query']
            category = scenario['category']
            
            for restaurant in scenario['restaurants']:
                training_examples.append({
                    'query': query,
                    'item': restaurant['name'],
                    'score': restaurant['score'],
                    'category': category,
                    'item_type': 'restaurant'
                })
        
        print(f"Created {len(training_examples)} training examples")
        return training_examples


def main():
    """Generate and save training data"""
    
    # Initialize generator
    generator = DataGenerator(RAW_RESTAURANTS_PATH)
    
    # Generate base scenarios (100)
    base_scenarios = generator.generate_synthetic_queries()
    
    # Expand to 500
    expanded_scenarios = generator.expand_data(base_scenarios, target_size=500)
    
    # Flatten to training format
    training_data = generator.flatten_to_training_format(expanded_scenarios)
    
    # Save data
    os.makedirs(DATA_DIR, exist_ok=True)
    
    output_path = TRAINING_DATA_PATH
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(training_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n Saved {len(training_data)} training examples to {output_path}")
    
    # Statistics
    print("\n=== Dataset Statistics ===")
    df = pd.DataFrame(training_data)
    print(f"Total examples: {len(df)}")
    print(f"\nBy category:")
    print(df['category'].value_counts())
    print(f"\nScore distribution:")
    print(df['score'].describe())
    print(f"\nUnique queries: {df['query'].nunique()}")
    print(f"Unique restaurants: {df['item'].nunique()}")


if __name__ == '__main__':
    main()
