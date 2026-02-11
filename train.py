"""
Training script for Task A: Query-Restaurant Matching
Implements contrastive learning with in-batch negatives
"""
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import sys
from tqdm import tqdm
import os

sys.path.append(str(Path(__file__).parent.parent))
from config import *
from src.model import BiEncoderModel
from src.tokenizer import SimpleTokenizer


class QueryItemDataset(Dataset):
    """Dataset for query-item pairs"""
    
    def __init__(self, data: list, tokenizer: SimpleTokenizer, max_length: int = 32):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # Encode query and item
        query_ids = self.tokenizer.encode(item['query'], self.max_length)
        item_ids = self.tokenizer.encode(item['item'], self.max_length)
        score = float(item['score'])
        
        return {
            'query_ids': torch.tensor(query_ids, dtype=torch.long),
            'item_ids': torch.tensor(item_ids, dtype=torch.long),
            'score': torch.tensor(score, dtype=torch.float)
        }


class InfoNCELoss(nn.Module):
    """InfoNCE (Contrastive) Loss for bi-encoder training"""
    
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature
        
    def forward(self, query_embeddings: torch.Tensor, 
                item_embeddings: torch.Tensor,
                labels: torch.Tensor = None) -> torch.Tensor:
        """
        Compute InfoNCE loss with in-batch negatives
        
        Args:
            query_embeddings: [batch_size, embed_dim]
            item_embeddings: [batch_size, embed_dim]
            labels: [batch_size] optional relevance scores
        
        Returns:
            loss: scalar tensor
        """
        batch_size = query_embeddings.shape[0]
        
        # Compute similarity matrix: [batch_size, batch_size]
        # Each query against all items in the batch
        similarities = torch.matmul(query_embeddings, item_embeddings.T) / self.temperature
        
        # Labels: diagonal elements are positive pairs
        if labels is None:
            labels = torch.arange(batch_size, device=query_embeddings.device)
        else:
            # Use actual labels if provided (for regression-style loss)
            # For now, we'll use cross-entropy with diagonal as targets
            labels = torch.arange(batch_size, device=query_embeddings.device)
        
        # Cross-entropy loss
        loss = nn.functional.cross_entropy(similarities, labels)
        
        return loss


class MSEWithContrastiveLoss(nn.Module):
    """Combined MSE and Contrastive Loss"""
    
    def __init__(self, temperature: float = 0.07, mse_weight: float = 0.5):
        super().__init__()
        self.temperature = temperature
        self.mse_weight = mse_weight
        self.contrastive_loss = InfoNCELoss(temperature)
        self.mse_loss = nn.MSELoss()
        
    def forward(self, query_embeddings: torch.Tensor,
                item_embeddings: torch.Tensor,
                scores: torch.Tensor) -> dict:
        """
        Compute combined loss
        
        Args:
            query_embeddings: [batch_size, embed_dim]
            item_embeddings: [batch_size, embed_dim]
            scores: [batch_size] true relevance scores
        
        Returns:
            dict with 'total_loss', 'contrastive_loss', 'mse_loss'
        """
        # Contrastive loss (ranking)
        contrastive = self.contrastive_loss(query_embeddings, item_embeddings)
        
        # MSE loss (score prediction)
        predicted_scores = torch.sum(query_embeddings * item_embeddings, dim=-1)
        # Scale from [-1, 1] to [0, 1]
        predicted_scores = (predicted_scores + 1) / 2
        mse = self.mse_loss(predicted_scores, scores)
        
        # Combined loss
        total_loss = (1 - self.mse_weight) * contrastive + self.mse_weight * mse
        
        return {
            'total_loss': total_loss,
            'contrastive_loss': contrastive.item(),
            'mse_loss': mse.item(),
            'predicted_scores': predicted_scores
        }


def train_one_epoch(model: BiEncoderModel, dataloader: DataLoader,
                    optimizer: optim.Optimizer, criterion: nn.Module,
                    device: str) -> dict:
    """Train for one epoch"""
    model.train()
    
    total_loss = 0
    total_contrastive = 0
    total_mse = 0
    num_batches = 0
    
    pbar = tqdm(dataloader, desc='Training')
    for batch in pbar:
        query_ids = batch['query_ids'].to(device)
        item_ids = batch['item_ids'].to(device)
        scores = batch['score'].to(device)
        
        # Forward pass
        query_emb, item_emb = model(query_ids, item_ids)
        
        # Compute loss
        loss_dict = criterion(query_emb, item_emb, scores)
        loss = loss_dict['total_loss']
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        # Track metrics
        total_loss += loss.item()
        total_contrastive += loss_dict['contrastive_loss']
        total_mse += loss_dict['mse_loss']
        num_batches += 1
        
        # Update progress bar
        pbar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'cont': f"{loss_dict['contrastive_loss']:.4f}",
            'mse': f"{loss_dict['mse_loss']:.4f}"
        })
    
    return {
        'loss': total_loss / num_batches,
        'contrastive_loss': total_contrastive / num_batches,
        'mse_loss': total_mse / num_batches
    }


def evaluate(model: BiEncoderModel, dataloader: DataLoader,
             criterion: nn.Module, device: str) -> dict:
    """Evaluate model"""
    model.eval()
    
    total_loss = 0
    total_contrastive = 0
    total_mse = 0
    num_batches = 0
    
    all_predictions = []
    all_scores = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc='Evaluating'):
            query_ids = batch['query_ids'].to(device)
            item_ids = batch['item_ids'].to(device)
            scores = batch['score'].to(device)
            
            # Forward pass
            query_emb, item_emb = model(query_ids, item_ids)
            
            # Compute loss
            loss_dict = criterion(query_emb, item_emb, scores)
            
            total_loss += loss_dict['total_loss'].item()
            total_contrastive += loss_dict['contrastive_loss']
            total_mse += loss_dict['mse_loss']
            num_batches += 1
            
            # Collect predictions
            all_predictions.extend(loss_dict['predicted_scores'].cpu().numpy())
            all_scores.extend(scores.cpu().numpy())
    
    # Compute metrics
    predictions = np.array(all_predictions)
    targets = np.array(all_scores)
    
    # MSE and MAE
    mse = np.mean((predictions - targets) ** 2)
    mae = np.mean(np.abs(predictions - targets))
    
    # Correlation
    correlation = np.corrcoef(predictions, targets)[0, 1]
    
    return {
        'loss': total_loss / num_batches,
        'contrastive_loss': total_contrastive / num_batches,
        'mse_loss': total_mse / num_batches,
        'mse': mse,
        'mae': mae,
        'correlation': correlation
    }


def main():
    """Main training function"""
    
    print("=== Training Query-Restaurant Bi-Encoder ===\n")
    
    # Set device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}\n")
    
    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = SimpleTokenizer.load(TOKENIZER_PATH)
    
    # Load training data
    print("Loading training data...")
    with open(TRAINING_DATA_PATH, 'r', encoding='utf-8') as f:
        all_data = json.load(f)
    
    print(f"Total examples: {len(all_data)}")
    
    # Split data
    np.random.seed(EVAL_CONFIG['random_seed'])
    np.random.shuffle(all_data)
    
    val_size = int(len(all_data) * EVAL_CONFIG['val_split'])
    test_size = int(len(all_data) * EVAL_CONFIG['test_split'])
    
    train_data = all_data[:(len(all_data) - val_size - test_size)]
    val_data = all_data[(len(all_data) - val_size - test_size):(len(all_data) - test_size)]
    test_data = all_data[(len(all_data) - test_size):]
    
    print(f"Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}\n")
    
    # Create datasets and dataloaders
    train_dataset = QueryItemDataset(train_data, tokenizer, MODEL_CONFIG['max_seq_length'])
    val_dataset = QueryItemDataset(val_data, tokenizer, MODEL_CONFIG['max_seq_length'])
    test_dataset = QueryItemDataset(test_data, tokenizer, MODEL_CONFIG['max_seq_length'])
    
    train_loader = DataLoader(train_dataset, batch_size=TRAINING_CONFIG['batch_size'],
                              shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=TRAINING_CONFIG['batch_size'],
                           shuffle=False, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=TRAINING_CONFIG['batch_size'],
                            shuffle=False, num_workers=0)
    
    # Create model
    print("Creating model...")
    model = BiEncoderModel(
        vocab_size=MODEL_CONFIG['vocab_size'],
        embedding_dim=MODEL_CONFIG['embedding_dim'],
        hidden_size=MODEL_CONFIG['hidden_size'],
        output_dim=MODEL_CONFIG['output_dim'],
        dropout=MODEL_CONFIG['dropout']
    ).to(device)
    
    param_counts = model.count_parameters()
    print(f"Model parameters: {param_counts['total']:,}")
    print(f"Model size: {param_counts['total'] / 1e6:.2f}M\n")
    
    # Create optimizer and loss
    optimizer = optim.AdamW(model.parameters(), 
                           lr=TRAINING_CONFIG['learning_rate'],
                           weight_decay=TRAINING_CONFIG['weight_decay'])
    
    criterion = MSEWithContrastiveLoss(
        temperature=TRAINING_CONFIG['temperature'],
        mse_weight=0.3  # 70% contrastive, 30% MSE
    )
    
    # Learning rate scheduler
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=TRAINING_CONFIG['num_epochs']
    )
    
    # Training loop
    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0
    
    print("Starting training...\n")
    
    for epoch in range(TRAINING_CONFIG['num_epochs']):
        print(f"\n=== Epoch {epoch + 1}/{TRAINING_CONFIG['num_epochs']} ===")
        
        # Train
        train_metrics = train_one_epoch(model, train_loader, optimizer, criterion, device)
        print(f"Train Loss: {train_metrics['loss']:.4f}, "
              f"Contrastive: {train_metrics['contrastive_loss']:.4f}, "
              f"MSE: {train_metrics['mse_loss']:.4f}")
        
        # Validate
        val_metrics = evaluate(model, val_loader, criterion, device)
        print(f"Val Loss: {val_metrics['loss']:.4f}, "
              f"MAE: {val_metrics['mae']:.4f}, "
              f"Corr: {val_metrics['correlation']:.4f}")
        
        # Learning rate step
        scheduler.step()
        print(f"LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # Save best model
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            patience_counter = 0
            
            # Save model
            os.makedirs(MODEL_DIR, exist_ok=True)
            model_path = os.path.join(MODEL_DIR, 'best_model.pth')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_metrics['loss'],
                'model_config': MODEL_CONFIG,
            }, model_path)
            print(f"Saved best model (val_loss: {val_metrics['loss']:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\nEarly stopping triggered (patience={patience})")
                break
    
    # Evaluate on test set
    print("\n=== Final Evaluation on Test Set ===")
    model.load_state_dict(torch.load(os.path.join(MODEL_DIR, 'best_model.pth'))['model_state_dict'])
    test_metrics = evaluate(model, test_loader, criterion, device)
    
    print(f"\nTest Results:")
    print(f"  Loss: {test_metrics['loss']:.4f}")
    print(f"  MSE: {test_metrics['mse']:.4f}")
    print(f"  MAE: {test_metrics['mae']:.4f}")
    print(f"  Correlation: {test_metrics['correlation']:.4f}")
    
    # Save final model
    final_model_path = os.path.join(MODEL_DIR, 'final_model.pth')
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': MODEL_CONFIG,
        'test_metrics': test_metrics,
    }, final_model_path)
    
    print(f"\n Training complete! Model saved to {MODEL_DIR}")


if __name__ == '__main__':
    main()
