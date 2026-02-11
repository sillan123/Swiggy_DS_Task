"""
BiLSTM Bi-Encoder Model for Query-Restaurant Matching
Built from scratch without pre-trained weights
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class BiLSTMEncoder(nn.Module):
    """Bidirectional LSTM Encoder"""
    
    def __init__(self, vocab_size: int, embedding_dim: int, 
                 hidden_size: int, output_dim: int, dropout: float = 0.1):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.hidden_size = hidden_size
        self.output_dim = output_dim
        
        # Shared embedding layer
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # BiLSTM layer
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_size,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
            dropout=0 if dropout == 0 else dropout
        )
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Projection head (BiLSTM output is 2*hidden_size due to bidirectional)
        self.projection = nn.Linear(hidden_size * 2, output_dim)
        
    def forward(self, input_ids: torch.Tensor, return_pooled: bool = True) -> torch.Tensor:
        """
        Args:
            input_ids: [batch_size, seq_len] tensor of token IDs
            return_pooled: if True, return pooled representation, else return all hidden states
        
        Returns:
            if return_pooled: [batch_size, output_dim] L2-normalized embeddings
            else: [batch_size, seq_len, hidden_size*2] hidden states
        """
        # Embedding: [batch, seq_len] -> [batch, seq_len, embed_dim]
        embedded = self.embedding(input_ids)
        embedded = self.dropout(embedded)
        
        # BiLSTM: [batch, seq_len, embed_dim] -> [batch, seq_len, hidden_size*2]
        lstm_out, (h_n, c_n) = self.lstm(embedded)
        
        if not return_pooled:
            return lstm_out
        
        # Mean pooling over sequence: [batch, seq_len, hidden*2] -> [batch, hidden*2]
        # Create mask for padding (assuming padding_idx=0)
        mask = (input_ids != 0).unsqueeze(-1).float()  # [batch, seq_len, 1]
        masked_output = lstm_out * mask
        sum_output = masked_output.sum(dim=1)  # [batch, hidden*2]
        seq_lengths = mask.sum(dim=1).clamp(min=1)  # [batch, 1]
        pooled = sum_output / seq_lengths  # [batch, hidden*2]
        
        # Projection: [batch, hidden*2] -> [batch, output_dim]
        projected = self.projection(pooled)
        
        # L2 normalization for cosine similarity
        normalized = F.normalize(projected, p=2, dim=-1)
        
        return normalized


class BiEncoderModel(nn.Module):
    """Bi-Encoder model with separate encoders for query and item"""
    
    def __init__(self, vocab_size: int, embedding_dim: int = 128,
                 hidden_size: int = 128, output_dim: int = 128, dropout: float = 0.1):
        super().__init__()
        
        # Query encoder
        self.query_encoder = BiLSTMEncoder(
            vocab_size, embedding_dim, hidden_size, output_dim, dropout
        )
        
        # Item encoder (separate parameters)
        self.item_encoder = BiLSTMEncoder(
            vocab_size, embedding_dim, hidden_size, output_dim, dropout
        )
        
        # Share embedding weights
        self.item_encoder.embedding = self.query_encoder.embedding
        
    def encode_query(self, query_ids: torch.Tensor) -> torch.Tensor:
        """Encode query to embedding vector"""
        return self.query_encoder(query_ids)
    
    def encode_item(self, item_ids: torch.Tensor) -> torch.Tensor:
        """Encode item to embedding vector"""
        return self.item_encoder(item_ids)
    
    def forward(self, query_ids: torch.Tensor, item_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode both query and item
        
        Args:
            query_ids: [batch_size, seq_len] query token IDs
            item_ids: [batch_size, seq_len] item token IDs
        
        Returns:
            query_embeddings: [batch_size, output_dim]
            item_embeddings: [batch_size, output_dim]
        """
        query_emb = self.encode_query(query_ids)
        item_emb = self.encode_item(item_ids)
        return query_emb, item_emb
    
    def compute_similarity(self, query_emb: torch.Tensor, item_emb: torch.Tensor) -> torch.Tensor:
        """
        Compute cosine similarity between query and item embeddings
        
        Args:
            query_emb: [batch_size, output_dim] or [1, output_dim]
            item_emb: [num_items, output_dim]
        
        Returns:
            similarity_scores: [batch_size, num_items] or [num_items]
        """
        # Since embeddings are L2-normalized, cosine similarity = dot product
        scores = torch.matmul(query_emb, item_emb.T)
        return scores
    
    def count_parameters(self) -> dict:
        """Count model parameters"""
        query_params = sum(p.numel() for p in self.query_encoder.parameters() if p.requires_grad)
        item_params = sum(p.numel() for p in self.item_encoder.parameters() if p.requires_grad)
        
        # Subtract shared embedding (counted twice)
        embedding_params = sum(p.numel() for p in self.query_encoder.embedding.parameters())
        total_params = query_params + item_params - embedding_params
        
        return {
            'total': total_params,
            'query_encoder': query_params,
            'item_encoder': item_params,
            'shared_embedding': embedding_params,
        }


def test_model():
    """Test model architecture"""
    print("=== Testing BiLSTM Bi-Encoder Model ===\n")
    
    # Model config
    vocab_size = 10000
    embedding_dim = 128
    hidden_size = 128
    output_dim = 128
    
    # Create model
    model = BiEncoderModel(vocab_size, embedding_dim, hidden_size, output_dim)
    
    # Count parameters
    param_counts = model.count_parameters()
    print("Parameter counts:")
    for name, count in param_counts.items():
        print(f"  {name}: {count:,}")
    
    print(f"\nModel size: {param_counts['total'] / 1e6:.2f}M parameters")
    print(f"Model size on disk (FP32): {param_counts['total'] * 4 / 1024 / 1024:.2f}MB")
    print(f"Model size on disk (FP16): {param_counts['total'] * 2 / 1024 / 1024:.2f}MB")
    
    # Test forward pass
    batch_size = 8
    seq_len = 32
    
    query_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    item_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
    
    print(f"\n=== Testing Forward Pass ===")
    print(f"Input shapes: query_ids={query_ids.shape}, item_ids={item_ids.shape}")
    
    query_emb, item_emb = model(query_ids, item_ids)
    print(f"Output shapes: query_emb={query_emb.shape}, item_emb={item_emb.shape}")
    
    # Test similarity
    similarities = model.compute_similarity(query_emb[:1], item_emb)
    print(f"Similarity shape: {similarities.shape}")
    print(f"Similarity scores: {similarities[0][:5].tolist()}")
    
    # Verify L2 normalization
    query_norms = torch.norm(query_emb, p=2, dim=-1)
    print(f"\nQuery embedding norms (should be ~1.0): {query_norms[:3].tolist()}")
    
    print("\n Model architecture test passed!")


if __name__ == '__main__':
    test_model()
