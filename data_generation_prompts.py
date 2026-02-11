"""
Data generation prompts for Task A: Query-Restaurant Matcher
This file contains LLM prompts used to generate synthetic training data.
"""

QUERY_RESTAURANT_GENERATION_PROMPT = """
Generate 100 realistic food delivery search scenarios for Indian users searching on Swiggy/Zomato. 

For each scenario, provide:
1. A search query that users would type
2. 3 restaurant names with relevance scores:
   - 1 highly relevant restaurant (score 0.85-1.0)
   - 1 moderately relevant restaurant (score 0.3-0.6)
   - 1 irrelevant restaurant (score 0.0-0.2)

Categories to cover equally (12-13 examples each):
- exact_dish: User searches for specific dish name
- misspelled_dish: Common typos and spelling variations
- cuisine_type: User searches by cuisine (Chinese, South Indian, etc.)
- dietary_preference: veg, non-veg, keto, jain, vegan
- occasion_based: party order, quick lunch, breakfast, late night
- attribute_based: spicy, less oily, healthy, budget-friendly
- hinglish: Mix of Hindi and English (romanized Hindi only)
- vague_exploratory: "something light", "kuch acha", etc.

Requirements:
- Use realistic Indian restaurant names as they appear on Swiggy/Zomato
- Include variety: North Indian, South Indian, Chinese, Continental, Fast Food, Bakery, etc.
- Mix English, Hindi (romanized), and Hinglish naturally
- Include typos and informal language
- Queries should be 2-10 words
- Restaurant names should include descriptive suffixes (e.g., "- HSR Layout", "- Pure Veg")

Format as JSON array:
[
  {
    "query": "butter chicken near me",
    "category": "exact_dish",
    "restaurants": [
      {
        "name": "Punjabi Dhaba - Authentic North Indian",
        "score": 0.95,
        "reason": "specializes in North Indian, has butter chicken"
      },
      {
        "name": "Food Court - Multi Cuisine",
        "score": 0.5,
        "reason": "has the dish but not a specialty"
      },
      {
        "name": "Chinese Wok - Oriental Cuisine",
        "score": 0.05,
        "reason": "different cuisine entirely"
      }
    ]
  },
  ... (99 more examples)
]

Make it diverse and realistic. Think like an Indian food delivery customer.
"""

AUGMENTATION_PROMPT = """
Given this search query: "{query}"
Category: {category}

Generate 4 variations of this query that mean the same thing but use different words/phrasing:
- Include typos
- Add/remove filler words (near me, delivery, order, etc.)
- Mix Hindi/English differently
- Use synonyms

Return as JSON array of strings:
["variation 1", "variation 2", "variation 3", "variation 4"]
"""

# Hinglish common terms for data generation
HINGLISH_TERMS = {
    'food': ['khana', 'khane', 'khaana'],
    'good': ['acha', 'badhiya', 'mast'],
    'spicy': ['teekha', 'chatpata', 'masaledar'],
    'sweet': ['meetha', 'mithai'],
    'quick': ['jaldi', 'fast'],
    'today': ['aaj', 'aaj ka'],
    'what': ['kya', 'kya hai'],
    'something': ['kuch', 'koi'],
    'want': ['chahiye', 'do'],
    'delivery': ['ghar pe', 'deliver karo'],
}

# Common Indian dish categories
DISH_CATEGORIES = {
    'north_indian': ['butter chicken', 'dal makhani', 'paneer tikka', 'naan', 'tandoori', 'biryani'],
    'south_indian': ['dosa', 'idli', 'vada', 'sambhar', 'uttapam', 'pongal'],
    'chinese': ['fried rice', 'noodles', 'manchurian', 'chowmein', 'spring rolls'],
    'fast_food': ['burger', 'pizza', 'sandwich', 'fries', 'pasta'],
    'street_food': ['pav bhaji', 'vada pav', 'pani puri', 'chaat', 'samosa'],
    'desserts': ['gulab jamun', 'ice cream', 'cake', 'brownie', 'kulfi'],
}

# Common restaurant types
RESTAURANT_TYPES = [
    'Punjabi Dhaba',
    'Udupi Restaurant',
    'Chinese Corner',
    'Biryani House',
    'Pizza Corner',
    'Cafe',
    'Bakery',
    'Multi Cuisine',
    'Pure Veg',
    'Fast Food',
    'Family Restaurant',
    'Cloud Kitchen',
]
