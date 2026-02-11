"""
Custom tokenizer for Hinglish/Hindi/English text
Builds vocabulary from training data without using pre-trained tokenizers
"""
import json
import re
from collections import Counter
from typing import List, Dict
import pickle
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))
from config import *


class SimpleTokenizer:
    """Simple character and word-level tokenizer for Hinglish text"""
    
    # Special tokens
    PAD_TOKEN = '[PAD]'
    UNK_TOKEN = '[UNK]'
    CLS_TOKEN = '[CLS]'
    SEP_TOKEN = '[SEP]'
    
    def __init__(self, vocab_size: int = 10000):
        self.vocab_size = vocab_size
        self.word_to_id = {}
        self.id_to_word = {}
        self.word_freq = Counter()
        
    def build_vocab(self, texts: List[str]):
        """Build vocabulary from list of texts"""
        print(f"Building vocabulary from {len(texts)} texts...")
        
        # Tokenize all texts and count words
        all_tokens = []
        for text in texts:
            tokens = self._tokenize_text(text)
            all_tokens.extend(tokens)
            self.word_freq.update(tokens)
        
        print(f"Total tokens: {len(all_tokens)}")
        print(f"Unique tokens: {len(self.word_freq)}")
        
        # Add special tokens
        special_tokens = [self.PAD_TOKEN, self.UNK_TOKEN, self.CLS_TOKEN, self.SEP_TOKEN]
        vocab_list = special_tokens.copy()
        
        # Add most common words (excluding special tokens)
        most_common = self.word_freq.most_common(self.vocab_size - len(special_tokens))
        vocab_list.extend([word for word, freq in most_common])
        
        # Create mappings
        self.word_to_id = {word: idx for idx, word in enumerate(vocab_list)}
        self.id_to_word = {idx: word for word, idx in self.word_to_id.items()}
        
        print(f"Vocabulary size: {len(self.word_to_id)}")
        print(f"Sample words: {list(self.word_to_id.keys())[:20]}")
        
    def _tokenize_text(self, text: str) -> List[str]:
        """Tokenize text into words"""
        # Lowercase
        text = text.lower()
        
        # Keep alphanumeric, spaces, and common punctuation
        text = re.sub(r'[^a-z0-9\s\-]', ' ', text)
        
        # Split on whitespace
        tokens = text.split()
        
        # Further split on hyphens
        expanded_tokens = []
        for token in tokens:
            if '-' in token:
                # Split but keep parts
                parts = token.split('-')
                expanded_tokens.extend([p for p in parts if p])
            else:
                expanded_tokens.append(token)
        
        return [t for t in expanded_tokens if t]  # Remove empty strings
    
    def encode(self, text: str, max_length: int = 32) -> List[int]:
        """Convert text to token IDs"""
        tokens = self._tokenize_text(text)
        
        # Convert to IDs
        token_ids = []
        for token in tokens[:max_length]:
            token_id = self.word_to_id.get(token, self.word_to_id[self.UNK_TOKEN])
            token_ids.append(token_id)
        
        # Pad to max_length
        while len(token_ids) < max_length:
            token_ids.append(self.word_to_id[self.PAD_TOKEN])
        
        return token_ids
    
    def decode(self, token_ids: List[int]) -> str:
        """Convert token IDs back to text"""
        tokens = []
        for token_id in token_ids:
            if token_id == self.word_to_id[self.PAD_TOKEN]:
                break
            token = self.id_to_word.get(token_id, self.UNK_TOKEN)
            tokens.append(token)
        
        return ' '.join(tokens)
    
    def save(self, path: str):
        """Save tokenizer to file"""
        data = {
            'vocab_size': self.vocab_size,
            'word_to_id': self.word_to_id,
            'id_to_word': self.id_to_word,
            'word_freq': dict(self.word_freq)
        }
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f" Saved tokenizer to {path}")
    
    @classmethod
    def load(cls, path: str):
        """Load tokenizer from file"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        tokenizer = cls(vocab_size=data['vocab_size'])
        tokenizer.word_to_id = data['word_to_id']
        tokenizer.id_to_word = {int(k): v for k, v in data['id_to_word'].items()}
        tokenizer.word_freq = Counter(data['word_freq'])
        
        print(f" Loaded tokenizer from {path}")
        print(f"Vocabulary size: {len(tokenizer.word_to_id)}")
        
        return tokenizer


def main():
    """Build tokenizer from training data"""
    
    # Load training data
    print("Loading training data...")
    with open(TRAINING_DATA_PATH, 'r', encoding='utf-8') as f:
        training_data = json.load(f)
    
    # Extract all texts (queries + items)
    texts = []
    for item in training_data:
        texts.append(item['query'])
        texts.append(item['item'])
    
    print(f"Loaded {len(texts)} texts")
    
    # Build tokenizer
    tokenizer = SimpleTokenizer(vocab_size=MODEL_CONFIG['vocab_size'])
    tokenizer.build_vocab(texts)
    
    # Save tokenizer
    tokenizer.save(TOKENIZER_PATH)
    
    # Test tokenizer
    print("\n=== Testing Tokenizer ===")
    test_texts = [
        "butter chicken near me",
        "biryani chahiye jaldi",
        "spicy paneer tikka",
        "kuch chatpata khana"
    ]
    
    for text in test_texts:
        encoded = tokenizer.encode(text, max_length=16)
        decoded = tokenizer.decode(encoded)
        print(f"\nOriginal: {text}")
        print(f"Encoded:  {encoded[:10]}...")
        print(f"Decoded:  {decoded}")


if __name__ == '__main__':
    main()
