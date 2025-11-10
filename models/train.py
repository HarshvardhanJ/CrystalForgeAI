import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
import json
import time
from pathlib import Path
from models.dataset import *
from models.model import *
 

class Trainer:
    def __init__(self, model, train_loader, val_loader, device, save_dir='checkpoints'):
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        
        self.optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
        self.scheduler = ReduceLROnPlateau(self.optimizer, mode='min', factor=0.5, patience=10)
        self.criterion = nn.L1Loss()  # MAE loss
        
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_mae': [],
            'learning_rates': []
        }
        
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.early_stop_patience = 30
    
    def train_epoch(self):
        self.model.train()
        total_loss = 0
        
        for batch in self.train_loader:
            batch = batch.to(self.device)
            
            self.optimizer.zero_grad()
            out = self.model(batch).squeeze()  # Remove extra dimension
            loss = self.criterion(out, batch.y.squeeze())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item() * batch.num_graphs
        
        return total_loss / len(self.train_loader.dataset)
    
    def validate(self):
        self.model.eval()
        total_loss = 0
        predictions = []
        targets = []
        
        with torch.no_grad():
            for batch in self.val_loader:
                batch = batch.to(self.device)
                out = self.model(batch).squeeze()  # Remove extra dimension
                loss = self.criterion(out, batch.y.squeeze())
                
                total_loss += loss.item() * batch.num_graphs
                predictions.extend(out.cpu().numpy())
                targets.extend(batch.y.squeeze().cpu().numpy())
        
        val_loss = total_loss / len(self.val_loader.dataset)
        mae = np.mean(np.abs(np.array(predictions) - np.array(targets)))
        
        return val_loss, mae, predictions, targets
    
    def save_checkpoint(self, epoch, is_best=False):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'history': self.history,
            'best_val_loss': self.best_val_loss
        }
        
        # Save latest checkpoint
        torch.save(checkpoint, self.save_dir / 'latest_checkpoint.pth')
        
        # Save best model
        if is_best:
            torch.save(checkpoint, self.save_dir / 'best_model.pth')
            print(f"  → Saved best model (val_loss: {self.best_val_loss:.4f})")
    
    def load_checkpoint(self, checkpoint_path):
        checkpoint = torch.load(checkpoint_path)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.history = checkpoint['history']
        self.best_val_loss = checkpoint['best_val_loss']
        return checkpoint['epoch']
    
    def train(self, num_epochs, resume_from=None):
        start_epoch = 0
        
        if resume_from and Path(resume_from).exists():
            start_epoch = self.load_checkpoint(resume_from) + 1
            print(f"Resumed from epoch {start_epoch}")
        
        print(f"\nTraining for {num_epochs} epochs...")
        print(f"Model parameters: {count_parameters(self.model):,}")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}\n")
        
        for epoch in range(start_epoch, num_epochs):
            epoch_start = time.time()
            
            # Train
            train_loss = self.train_epoch()
            
            # Validate
            val_loss, val_mae, predictions, targets = self.validate()
            
            # Update scheduler
            self.scheduler.step(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # Record history - convert numpy types to Python types
            self.history['train_loss'].append(float(train_loss))
            self.history['val_loss'].append(float(val_loss))
            self.history['val_mae'].append(float(val_mae))
            self.history['learning_rates'].append(float(current_lr))
            
            # Check for improvement
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # Save checkpoint
            self.save_checkpoint(epoch, is_best)
            
            # Print progress
            epoch_time = time.time() - epoch_start
            print(f"Epoch {epoch+1}/{num_epochs} ({epoch_time:.1f}s) - "
                  f"Train Loss: {train_loss:.4f} | "
                  f"Val Loss: {val_loss:.4f} | "
                  f"Val MAE: {val_mae:.4f} | "
                  f"LR: {current_lr:.6f}")
            
            # Early stopping
            if self.patience_counter >= self.early_stop_patience:
                print(f"\nEarly stopping triggered after {epoch+1} epochs")
                break
        
        # Save final history
        with open(self.save_dir / 'training_history.json', 'w') as f:
            json.dump(self.history, f, indent=2)
        
        print(f"\nTraining complete! Best validation MAE: {self.best_val_loss:.4f}")
        return self.history

def main():
    # Configuration
    CONFIG = {
        'structures_path': '/kaggle/input/dft-dataset-1/structures.json',
        'targets_path': '/kaggle/input/dft-dataset-1/targets.csv',
        'target_property': 'energy_per_atom',
        'batch_size': 32,
        'num_epochs': 100,
        'train_split': 0.8,
        'hidden_dim': 256,
        'num_layers': 4,
        'seed': 42
    }
    
    # Set random seed
    torch.manual_seed(CONFIG['seed'])
    np.random.seed(CONFIG['seed'])
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load dataset
    print("\nLoading dataset...")
    dataset = CrystalGraphDataset(
        CONFIG['structures_path'],
        CONFIG['targets_path'],
        CONFIG['target_property']
    )
    
    # Train/val split
    train_size = int(CONFIG['train_split'] * len(dataset))
    val_size = len(dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(CONFIG['seed'])
    )
    
    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=CONFIG['batch_size'], shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=CONFIG['batch_size'], shuffle=False)
    
    # Get feature dimensions
    feature_dims = get_feature_dims(dataset)
    print(f"Feature dimensions: {feature_dims}")
    
    # Create model
    print("\nInitializing model...")
    model = CrystalGNN(
        node_dim=feature_dims['node_dim'],
        edge_dim=feature_dims['edge_dim'],
        lattice_dim=feature_dims['lattice_dim'],
        hidden_dim=CONFIG['hidden_dim'],
        num_layers=CONFIG['num_layers']
    )
    
    # Create trainer
    trainer = Trainer(model, train_loader, val_loader, device)
    
    # Train
    history = trainer.train(
        num_epochs=CONFIG['num_epochs'],
        resume_from='checkpoints/latest_checkpoint.pth'  # Auto-resume if exists
    )
    
    print("\n✓ Training complete!")
    print(f"✓ Best model saved to: checkpoints/best_model.pth")
    print(f"✓ Training history saved to: checkpoints/training_history.json")

if __name__ == '__main__':
    main()
