import json
import pandas as pd
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
import numpy as np


class CrystalGraphDataset(Dataset):
    def __init__(self, structures_path, targets_path, target_property='energy_per_atom', normalize=True):
        """
        Args:
            structures_path: Path to structures.json
            targets_path: Path to targets.csv
            target_property: Which property to predict
            normalize: Whether to normalize features and targets
        """
        with open(structures_path, 'r') as f:
            self.structures = json.load(f)
        
        self.targets_df = pd.read_csv(targets_path)
        self.target_property = target_property
        self.normalize = normalize
        
        valid_indices = self.targets_df[target_property].notna()
        self.structures = [s for i, s in enumerate(self.structures) if valid_indices.iloc[i]]
        self.targets_df = self.targets_df[valid_indices].reset_index(drop=True)
        
        print(f"Loaded {len(self.structures)} structures with valid {target_property}")
        
        if self.normalize:
            self._compute_normalization_stats()
            print(f"Computed normalization statistics")
    
    def _compute_normalization_stats(self):
        """Compute mean/std for all features"""
        self.target_mean = self.targets_df[self.target_property].mean()
        self.target_std = self.targets_df[self.target_property].std()
        
        print(f"\nTarget ({self.target_property}) stats:")
        print(f"  Mean: {self.target_mean:.4f}")
        print(f"  Std:  {self.target_std:.4f}")
        print(f"  Range: [{self.targets_df[self.target_property].min():.4f}, {self.targets_df[self.target_property].max():.4f}]")
        
        all_atomic_nums = []
        all_frac_coords = []
        all_edge_features = []
        all_lattice_params = []
        
        for structure in self.structures:
            for node in structure['structure']['node_features']:
                all_atomic_nums.append(node['atomic_number'])
                all_frac_coords.extend(node['frac_coords'])
            
            if len(structure['structure']['edge_features']) > 0:
                all_edge_features.extend(structure['structure']['edge_features'])
            
            lattice = structure['lattice']
            all_lattice_params.append([
                lattice['a'], lattice['b'], lattice['c'],
                lattice['alpha'], lattice['beta'], lattice['gamma'],
                lattice['volume']
            ])
        
        self.atomic_num_mean = np.mean(all_atomic_nums)
        self.atomic_num_std = np.std(all_atomic_nums)
        
        self.frac_coords_mean = np.mean(all_frac_coords)
        self.frac_coords_std = np.std(all_frac_coords)
        
        if len(all_edge_features) > 0:
            self.edge_mean = np.mean(all_edge_features)
            self.edge_std = np.std(all_edge_features)
        else:
            self.edge_mean = 0.0
            self.edge_std = 1.0
        
        self.lattice_mean = np.mean(all_lattice_params, axis=0)
        self.lattice_std = np.std(all_lattice_params, axis=0)
        
        print(f"\nFeature normalization stats computed:")
        print(f"  Atomic numbers: mean={self.atomic_num_mean:.2f}, std={self.atomic_num_std:.2f}")
        print(f"  Frac coords: mean={self.frac_coords_mean:.4f}, std={self.frac_coords_std:.4f}")
        print(f"  Edge distances: mean={self.edge_mean:.4f}, std={self.edge_std:.4f}")
    
    def __len__(self):
        return len(self.structures)
    
    def __getitem__(self, idx):
        structure = self.structures[idx]
        target_row = self.targets_df.iloc[idx]
        
        node_features = []
        for node in structure['structure']['node_features']:
            atomic_num = node['atomic_number']
            frac_coords = node['frac_coords']
            
            if self.normalize:
                atomic_num = (atomic_num - self.atomic_num_mean) / (self.atomic_num_std + 1e-8)
                frac_coords = [(c - self.frac_coords_mean) / (self.frac_coords_std + 1e-8) for c in frac_coords]
            
            features = [atomic_num] + frac_coords
            node_features.append(features)
        
        x = torch.tensor(node_features, dtype=torch.float)
        
        edges = structure['structure']['edges']
        if len(edges) == 0:
            edge_index = torch.tensor([[0], [0]], dtype=torch.long)
            edge_attr = torch.tensor([[0.0]], dtype=torch.float)
        else:
            edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
            edge_features = structure['structure']['edge_features']
            
            if self.normalize:
                edge_features = [(e - self.edge_mean) / (self.edge_std + 1e-8) for e in edge_features]
            
            edge_attr = torch.tensor(edge_features, dtype=torch.float).unsqueeze(1)
        
        lattice = structure['lattice']
        lattice_params = [
            lattice['a'], lattice['b'], lattice['c'],
            lattice['alpha'], lattice['beta'], lattice['gamma'],
            lattice['volume']
        ]
        
        if self.normalize:
            lattice_params = [(lp - lm) / (ls + 1e-8) 
                            for lp, lm, ls in zip(lattice_params, self.lattice_mean, self.lattice_std)]
        
        lattice_params = torch.tensor(lattice_params, dtype=torch.float).unsqueeze(0)
        
        target_val = target_row[self.target_property]
        if self.normalize:
            target_val = (target_val - self.target_mean) / (self.target_std + 1e-8)
        
        y = torch.tensor([target_val], dtype=torch.float)
        
        data = Data(
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=y,
            material_id=structure['material_id']
        )
        
        data.lattice_params = lattice_params
        
        return data
    
    def denormalize_target(self, normalized_value):
        """Convert normalized prediction back to original scale"""
        if self.normalize:
            return normalized_value * self.target_std + self.target_mean
        return normalized_value

def get_feature_dims(dataset):
    """Helper to get input dimensions for model"""
    sample = dataset[0]
    return {
        'node_dim': sample.x.shape[1],
        'edge_dim': sample.edge_attr.shape[1],
        'lattice_dim': sample.lattice_params.shape[1]
    }