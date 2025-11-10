import torch
import torch.nn as nn
from torch_geometric.nn import GCNConv, global_mean_pool

class CrystalGNN(nn.Module):
    def __init__(self, node_dim, edge_dim, lattice_dim, hidden_dim=128, num_layers=3):
        """
        Graph Neural Network for crystal property prediction
        
        Args:
            node_dim: Input node feature dimension
            edge_dim: Input edge feature dimension
            lattice_dim: Lattice parameter dimension
            hidden_dim: Hidden layer size
            num_layers: Number of GCN layers
        """
        super().__init__()
        
        self.node_dim = node_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        self.node_embedding = nn.Linear(node_dim, hidden_dim)
        
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for i in range(num_layers):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))
        
        self.lattice_embedding = nn.Sequential(
            nn.Linear(lattice_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim // 2, 1)
        )
    
    def forward(self, batch):
        x, edge_index, batch_idx = batch.x, batch.edge_index, batch.batch
        
        if batch.lattice_params.dim() == 3:
            lattice_params = batch.lattice_params.squeeze(1)
        else:
            lattice_params = batch.lattice_params 
        
        x = self.node_embedding(x)
        x = torch.relu(x)
        
        for i, (conv, bn) in enumerate(zip(self.convs, self.batch_norms)):
            x_residual = x
            x = conv(x, edge_index)
            x = bn(x)
            x = torch.relu(x)
            x = x + x_residual  
        
        x = global_mean_pool(x, batch_idx)
        
        lattice_features = self.lattice_embedding(lattice_params)
        
        combined = torch.cat([x, lattice_features], dim=1)
        
        out = self.predictor(combined)
        
        return out

def count_parameters(model):
    """Count trainable parameters"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

