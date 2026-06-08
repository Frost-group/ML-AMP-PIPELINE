# #!/usr/bin/env python3

# train_mic.py - Train MLP/BiLSTM models to predict peptide MIC from ESM (+ QSAR) features.
# Evaluation includes drug-discovery-relevant metrics: Enrichment Factor, Spearman ρ, BEDROC.


import argparse
from datetime import datetime

import numpy as np
import pandas as pd
import h5py
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torch.utils.data import Dataset, DataLoader, random_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
from scipy.stats import spearmanr
import os 

import copy 

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator

# ============================================================================
# CONFIGURATION & ARGUMENT PARSING
# ============================================================================

def get_args():
    parser = argparse.ArgumentParser(
        description="Train MLP for MIC prediction",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Data
    parser.add_argument('--h5_file', type=str, default='ecoli_featurised.h5',
                        help="Input HDF5 file with features")
    parser.add_argument('--feature_type', type=str, default='both',
                        choices=['esm', 'qsar', 'both'],
                        help="Which features to use: 'esm', 'qsar', or 'both'")
    
    # Model type
    parser.add_argument('--model', type=str, default='mlp',
                        choices=['mlp', 'bilstm', 'attn', 'bilstm_seq', 'bilstm_seq_esm'],
                        help="Model type: 'mlp' (mean-pooled ESM), 'bilstm' (full ESM sequence),"
                        "'attn' (attention over full ESM sequence),"
                        "'bilstm_seq' (embedded sequence), 'bilstm_seq_esm' (sequence --> esm)" )
    
    # Architecture (MLP)
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[128, 64],
                        help="Hidden layer dimensions (e.g., --hidden_dims 256 128 64)")
    parser.add_argument('--dropout', type=float, default=0.5,
                        help="Dropout probability")
    parser.add_argument('--activation', type=str, default='gelu',
                        choices=['relu', 'gelu', 'silu', 'tanh'],
                        help="Activation function")
    
    # Architecture (BiLSTM)
    parser.add_argument('--lstm_hidden', type=int, default=128,
                        help="BiLSTM hidden dimension")
    parser.add_argument('--lstm_layers', type=int, default=1,
                        help="Number of BiLSTM layers")
    parser.add_argument('--mlp_hidden', type=int, nargs='+', default=[128, 64],
                        help="Readout MLP head hidden dimensions for BiLSTM model, 128 64")
    parser.add_argument('--pure_bilstm', action='store_true',
                        help="Pure BiLSTM without QSAR features into MLP (ESM sequence only into BiLSTM, MLP readout on BiLSTM features only))")
    parser.add_argument('--embed_dim', type=int, default=64, 
                        help="Sequence embedding dimension for BILSTM_seq")
    
    # Training
    parser.add_argument('--epochs', type=int, default=40,
                        help="Training epochs")
    parser.add_argument('--batch_size', type=int, default=64,
                        help="Batch size")
    parser.add_argument('--lr', type=float, default=1e-3,
                        help="Learning rate")
    parser.add_argument('--weight_decay', type=float, default=1e-4,
                        help="L2 regularisation (weight decay)")
    parser.add_argument('--scheduler', type=str, default='none',
                        choices=['none', 'plateau', 'cosine'],
                        help="LR scheduler: 'none', 'plateau' (ReduceLROnPlateau), or 'cosine'")
    
    #Early Stopping 
    parser.add_argument('--early_stop', action='store_true',
                    help="Enable early stopping")
    parser.add_argument('--patience', type=int, default=5,
                        help="Early stopping patience (epochs)")
    parser.add_argument('--delta', type=float, default=0.0,
                        help="Minimum improvement in val loss to reset patience")

    
    # Data splits
    parser.add_argument('--val_frac', type=float, default=0.15,
                        help="Validation set fraction")
    parser.add_argument('--test_frac', type=float, default=0.15,
                        help="Test set fraction")
    
    # Misc
    parser.add_argument('--seed', type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument('--save_model', type=str, default='model.pt',
                        help="Path to save model (e.g., 'model.pt')")
    parser.add_argument('--no_plot', action='store_true',
                        help="Disable plotting")
    parser.add_argument('--plot_path', type=str, default='train_mlp_plots.png',
                        help="Path to save training data")
    parser.add_argument('--save_data', action='store_true', help="Save train/val/test set data")
    
    return parser.parse_args()

def create_aa_vocab(): 
    """Create AA→index mapping"""   
    aa_chars = 'ACDEFGHIKLMNPQRSTVWY'
    vocab = {'<PAD>': 0, '<UNK>': 1}
    for i, aa in enumerate(aa_chars, start=2):
        vocab[aa] = i
    return vocab 

def encode_seq(sequences, vocab, max_len=None): 
    """Convert sequence to numbers"""
    if max_len is None:
        max_len = max(len(seq) for seq in sequences)
    encoded = np.zeros((len(sequences), max_len), dtype=np.int64)
    for i, seq in enumerate(sequences):
        for j, aa in enumerate(seq[:max_len]):
            encoded[i, j] = vocab.get(aa, vocab['<UNK>'])
    return encoded

# ============================================================================
# DATASET
# ============================================================================

class PeptideDataset(Dataset):
    """PyTorch Dataset for peptide features."""
    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


class PeptideDatasetFull(Dataset):
    """Dataset for BiLSTM: full ESM embeddings + QSAR features + lengths."""
    def __init__(self, esm_full: np.ndarray, qsar: np.ndarray, lengths: np.ndarray, y: np.ndarray):
        self.esm_full = torch.tensor(esm_full, dtype=torch.float32)
        self.qsar = torch.tensor(qsar, dtype=torch.float32)
        self.lengths = torch.tensor(lengths, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.esm_full[idx], self.qsar[idx], self.lengths[idx], self.y[idx]

class PeptideDatasetSequence(Dataset):
    """Dataset for BiLSTM with AA sequence (+ QSAR features) as an input"""
    def __init__(self, sequences: np.ndarray, qsar: np.ndarray, lengths: np.ndarray, y: np.ndarray):
        self.sequences = torch.tensor(sequences, dtype=torch.long)
        self.qsar = torch.tensor(qsar, dtype=torch.float32)
        self.lengths = torch.tensor(lengths, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx): 
        return self.sequences[idx], self.qsar[idx], self.lengths[idx], self.y[idx]
    
class PeptideDatasetSequenceESM(Dataset):
    """Dataset for BiLSTM with AA sequence + pooled ESM (+ QSAR features) as input."""
    def __init__(self, sequences: np.ndarray, X: np.ndarray, lengths: np.ndarray, y: np.ndarray):
        self.sequences = torch.tensor(sequences, dtype=torch.long)
        self.X = torch.tensor(X, dtype=torch.float32)
        self.lengths = torch.tensor(lengths, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx): 
        return self.sequences[idx], self.X[idx], self.lengths[idx], self.y[idx]
# ============================================================================
# MODEL
# ============================================================================

def get_activation(name: str) -> nn.Module:
    return {'relu': nn.ReLU(), 'gelu': nn.GELU(), 'silu': nn.SiLU(), 'tanh': nn.Tanh()}[name]

class MLP(nn.Module):
    """Multi-Layer Perceptron for regression."""
    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float = 0.2, 
                 activation: str = 'relu'):
        super().__init__()
        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([nn.Linear(prev_dim, h_dim), get_activation(activation), nn.Dropout(dropout)])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.net = nn.Sequential(*layers)
        
    def forward(self, x):
        return self.net(x)


class BiLSTM_QSAR(nn.Module):
    """
    BiLSTM over full ESM embeddings, optionally combined with QSAR features.
    
    Architecture:
        ESM [Batch, SeqLen, ESM_dim] -> BiLSTM -> [Batch, 2*lstm_hidden]
        (Optional) Concatenate with QSAR [Batch, qsar_dim]
        -> MLP head -> MIC prediction
    """
    def __init__(self, esm_dim: int, qsar_dim: int = 0, lstm_hidden: int = 128, 
                 lstm_layers: int = 1, mlp_hidden: list[int] = [64, 32],
                 dropout: float = 0.3, activation: str = 'gelu'):
        super().__init__()
        self.use_qsar = qsar_dim > 0
        
        self.lstm = nn.LSTM(
            input_size=esm_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0
        )
        
        # BiLSTM output (2*hidden for bidirectional) + optional QSAR features
        combined_dim = 2 * lstm_hidden + (qsar_dim if self.use_qsar else 0)
        
        # MLP head
        layers = []
        prev_dim = combined_dim
        for h_dim in mlp_hidden:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                get_activation(activation),
                nn.Dropout(dropout)
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.mlp = nn.Sequential(*layers)
        
    def forward(self, esm_embeddings, qsar_features, lengths):
        """
        Args:
            esm_embeddings: [Batch, SeqLen, ESM_dim] - full ESM embeddings
            qsar_features: [Batch, QSAR_dim] - QSAR feature vectors (ignored if use_qsar=False)
            lengths: [Batch] - actual sequence lengths for packing
        """
        # Pack sequences for efficient LSTM processing (ignores padding)
        packed = pack_padded_sequence(
            esm_embeddings, lengths.cpu(),
            batch_first=True, enforce_sorted=False
        )
        
        # BiLSTM forward pass
        _, (h_n, _) = self.lstm(packed)
        # h_n: [num_layers * 2, Batch, hidden] for bidirectional
        
        # Concatenate final forward and backward hidden states
        h_forward = h_n[-2]   # [Batch, hidden]
        h_backward = h_n[-1]  # [Batch, hidden]
        lstm_out = torch.cat([h_forward, h_backward], dim=-1)  # [Batch, 2*hidden]
        
        # Combine with QSAR features if enabled
        if self.use_qsar:
            combined = torch.cat([lstm_out, qsar_features], dim=-1)
        else:
            combined = lstm_out
        
        return self.mlp(combined)

class BiLSTM_SEQ(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, qsar_dim: int = 0, lstm_hidden: int = 128, 
                 lstm_layers: int = 1, mlp_hidden: list[int] = [64, 32],
                 dropout: float = 0.3, activation: str = 'gelu'):
        super().__init__()
        self.use_qsar = qsar_dim > 0
        
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size, 
            embedding_dim=embed_dim, 
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0
        )
        
        # BiLSTM output (2*hidden for bidirectional) + optional QSAR features
        combined_dim = 2 * lstm_hidden + (qsar_dim if self.use_qsar else 0)
        
        # MLP head
        layers = []
        prev_dim = combined_dim
        for h_dim in mlp_hidden:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                get_activation(activation),
                nn.Dropout(dropout)
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.mlp = nn.Sequential(*layers)
        
    def forward(self, sequences, qsar_features, lengths):
        """
        Args:
            sequences: [Batch, SeqLen] integers --> embedded = [Batch, Seqlen, embed_dim]
            qsar_features: [Batch, QSAR_dim] - QSAR feature vectors (ignored if use_qsar=False)
            lengths: [Batch] - actual sequence lengths for packing
        """
        embedded = self.embedding(sequences)
        # Pack sequences for efficient LSTM processing (ignores padding)
        packed = pack_padded_sequence(
            embedded, lengths.cpu(),
            batch_first=True, enforce_sorted=False
        )
        
        # BiLSTM forward pass
        _, (h_n, _) = self.lstm(packed)
        # h_n: [num_layers * 2, Batch, hidden] for bidirectional
        
        # Concatenate final forward and backward hidden states
        h_forward = h_n[-2]   # [Batch, hidden]
        h_backward = h_n[-1]  # [Batch, hidden]
        lstm_out = torch.cat([h_forward, h_backward], dim=-1)  # [Batch, 2*hidden]
        
        # Combine with QSAR features if enabled
        if self.use_qsar:
            combined = torch.cat([lstm_out, qsar_features], dim=-1)
        else:
            combined = lstm_out
        
        return self.mlp(combined)

class BiLSTM_SEQ_ESM(nn.Module):
    """
    BiLSTM over learned AA embeddings, with pooled ESM (±QSAR) features
    concatenated to the LSTM output before the MLP head.

    Architecture:
      sequences [Batch, SeqLen] -> Embedding -> [Batch, SeqLen, embed_dim]
                                -> BiLSTM    -> [Batch, 2*lstm_hidden]
      Concatenate with X [Batch, input_dim]  (pooled ESM, or ESM+QSAR)
      -> MLP head -> MIC prediction
    """
    def __init__(self, vocab_size: int, embed_dim: int, input_dim: int,  lstm_hidden: int = 128, 
                 lstm_layers: int = 1, mlp_hidden: list[int] = [64, 32],
                 dropout: float = 0.3, activation: str = 'gelu'):
        super().__init__()
        
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size, 
            embedding_dim=embed_dim, 
            padding_idx=0
        )

        self.lstm = nn.LSTM(
            input_size=embed_dim,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0
        )
        
        # BiLSTM output (2*hidden for bidirectional) + optional QSAR features
        combined_dim = 2 * lstm_hidden + input_dim
        
        # MLP head
        layers = []
        prev_dim = combined_dim
        for h_dim in mlp_hidden:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                get_activation(activation),
                nn.Dropout(dropout)
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.mlp = nn.Sequential(*layers)
        
    def forward(self, sequences, x_features, lengths):
        """
        Args:
            sequences:   [Batch, SeqLen] integer-encoded amino acids
            x_features:  [Batch, input_dim] pooled ESM (±QSAR) features
            lengths:     [Batch] actual sequence lengths
        """
        embedded = self.embedding(sequences)
        # Pack sequences for efficient LSTM processing (ignores padding)
        packed = pack_padded_sequence(
            embedded, lengths.cpu(),
            batch_first=True, enforce_sorted=False
        )
        
        # BiLSTM forward pass
        _, (h_n, _) = self.lstm(packed)
        # h_n: [num_layers * 2, Batch, hidden] for bidirectional
        
        # Concatenate final forward and backward hidden states
        h_forward = h_n[-2]   # [Batch, hidden]
        h_backward = h_n[-1]  # [Batch, hidden]
        lstm_out = torch.cat([h_forward, h_backward], dim=-1)  # [Batch, 2*hidden]
        
        # Combine with QSAR features if enabled
        combined = torch.cat([lstm_out, x_features], dim=-1)
        
        return self.mlp(combined)


class AttentionPool(nn.Module):
    """Attention pooling over sequence dimension."""
    def __init__(self, dim: int):
        super().__init__()
        self.attn = nn.Linear(dim, 1)

    def forward(self, x, lengths):
        """
        Args:
            x: [Batch, SeqLen, Dim]
            lengths: [Batch]
        """
        B, T, _ = x.size()
        device = x.device
        lengths = lengths.to(device)
        scores = self.attn(x).squeeze(-1)  # [B, T]
        mask = torch.arange(T, device=device).unsqueeze(0) >= lengths.unsqueeze(1)
        scores = scores.masked_fill(mask, -1e9)
        weights = torch.softmax(scores, dim=-1)  # [B, T]
        pooled = torch.bmm(weights.unsqueeze(1), x).squeeze(1)  # [B, Dim]
        return pooled

class AttnPool_QSAR(nn.Module):
    """
    Attention pooling over full ESM embeddings, optionally combined with QSAR features.
    """
    def __init__(self, esm_dim: int, qsar_dim: int = 0,
                 mlp_hidden: list[int] = [64, 32],
                 dropout: float = 0.3, activation: str = 'gelu'):
        super().__init__()
        self.use_qsar = qsar_dim > 0

        self.attn_pool = AttentionPool(esm_dim)

        combined_dim = esm_dim + (qsar_dim if self.use_qsar else 0)

        layers = []
        prev_dim = combined_dim
        for h_dim in mlp_hidden:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                get_activation(activation),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, esm_embeddings, qsar_features, lengths):
        """
        Args:
            esm_embeddings: [Batch, SeqLen, ESM_dim]
            qsar_features: [Batch, QSAR_dim]
            lengths: [Batch]
        """
        pooled = self.attn_pool(esm_embeddings, lengths)
        if self.use_qsar:
            combined = torch.cat([pooled, qsar_features], dim=-1)
        else:
            combined = pooled
        return self.mlp(combined)

# ============================================================================
# EVALUATION METRICS
# ============================================================================

def calc_bedroc(y_true: np.ndarray, y_pred: np.ndarray, alpha: float = 20.0) -> float:
    """
    BEDROC (Boltzmann-Enhanced Discrimination of ROC).
    Reference: Truchon & Bayly, J. Chem. Inf. Model. 2007, 47, 488-508.
    """
    n = len(y_true)
    threshold = np.percentile(y_true, 10)
    is_active = y_true <= threshold
    n_actives = is_active.sum()
    
    if n_actives == 0 or n_actives == n:
        return 0.0
    
    order = np.argsort(y_pred)
    is_active_sorted = is_active[order]
    active_ranks = np.where(is_active_sorted)[0] + 1
    
    ra = n_actives / n
    s = np.sum(np.exp(-alpha * active_ranks / n))
    r_random = ra * (1 - np.exp(-alpha)) / (np.exp(alpha / n) - 1)
    r_perfect = (1 - np.exp(-alpha * ra)) / (1 - np.exp(-alpha / n))
    bedroc = (s - r_random) / (r_perfect - r_random)
    
    return max(0.0, min(1.0, bedroc))


def calc_enrichment_factor(y_true: np.ndarray, y_pred: np.ndarray, top_frac: float) -> dict:
    """Calculate enrichment factor at a given threshold."""
    n = len(y_true)
    k = max(1, int(n * top_frac))
    potent_threshold = np.percentile(y_true, 10)
    is_potent = y_true <= potent_threshold
    n_potent = is_potent.sum()
    
    if n_potent == 0:
        return {'ef': 0.0, 'hits': 0, 'precision': 0.0, 'recall': 0.0}
    
    top_k_idx = np.argsort(y_pred)[:k]
    hits = is_potent[top_k_idx].sum()
    
    return {
        'ef': (hits / k) / (n_potent / n),
        'hits': hits,
        'precision': hits / k,
        'recall': hits / n_potent
    }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Compute regression and drug-discovery metrics."""
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(((y_true - y_pred) ** 2).mean())
    spearman_rho, _ = spearmanr(y_true, y_pred)
    bedroc = calc_bedroc(y_true, y_pred, alpha=20.0)
    
    ef_results = {f: calc_enrichment_factor(y_true, y_pred, f) for f in [0.01, 0.05, 0.10, 0.20]}
    
    potent_threshold = np.percentile(y_true, 10)
    n_potent = (y_true <= potent_threshold).sum()
    
    return {
        'R²': r2, 'RMSE': rmse, 'MAE': mae, 'Spearman ρ': spearman_rho, 'BEDROC': bedroc,
        'EF@1%': ef_results[0.01]['ef'], 'EF@5%': ef_results[0.05]['ef'],
        'EF@10%': ef_results[0.10]['ef'], 'EF@20%': ef_results[0.20]['ef'],
        'Precision@10%': ef_results[0.10]['precision'], 'Recall@10%': ef_results[0.10]['recall'],
        'hits@10%': ef_results[0.10]['hits'], 'n_potent': n_potent,
    }
# ============================================================================
# EARLY STOPPING
# ============================================================================
class EarlyStopping:
    def __init__(self, patience=5, delta=0, verbose=False):
        self.patience = patience
        self.delta = delta
        self.verbose = verbose
        self.best_loss = None 
        self.no_improvement_count = 0
        self.stop_training = False
    
    def check_early_stop(self, val_loss):
        if self.best_loss is None or val_loss < self.best_loss - self.delta:
            self.best_loss = val_loss
            self.no_improvement_count = 0
            return True
        else:
            self.no_improvement_count += 1
            if self.no_improvement_count >= self.patience:
                self.stop_training = True
                if self.verbose:
                    print(f"No improvement for {self.no_improvement_count} / {self.patience} epochs")
            return False

# ============================================================================
# TRAINING
# ============================================================================

def train_epoch(model, loader, criterion, optimizer, device):
    """Single training epoch."""
    model.train()
    total_loss = 0.0
    for X_batch, y_batch in loader:
        X_batch, y_batch = X_batch.to(device), y_batch.to(device)
        optimizer.zero_grad()
        loss = criterion(model(X_batch), y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, device):
    """Evaluate model. Returns predictions and targets."""
    model.eval()
    all_preds, all_targets = [], []
    for X_batch, y_batch in loader:
        all_preds.append(model(X_batch.to(device)).cpu().numpy())
        all_targets.append(y_batch.numpy())
    return np.vstack(all_preds).flatten(), np.vstack(all_targets).flatten()


def train_epoch_bilstm(model, loader, criterion, optimizer, device):
    """Single training epoch for BiLSTM model."""
    model.train()
    total_loss = 0.0
    for esm_batch, qsar_batch, len_batch, y_batch in loader:
        esm_batch = esm_batch.to(device)
        qsar_batch = qsar_batch.to(device)
        y_batch = y_batch.to(device)
        
        optimizer.zero_grad()
        pred = model(esm_batch, qsar_batch, len_batch)
        loss = criterion(pred, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate_bilstm(model, loader, device):
    """Evaluate BiLSTM model. Returns predictions and targets."""
    model.eval()
    all_preds, all_targets = [], []
    for esm_batch, qsar_batch, len_batch, y_batch in loader:
        esm_batch = esm_batch.to(device)
        qsar_batch = qsar_batch.to(device)
        pred = model(esm_batch, qsar_batch, len_batch)
        all_preds.append(pred.cpu().numpy())
        all_targets.append(y_batch.numpy())
    return np.vstack(all_preds).flatten(), np.vstack(all_targets).flatten()

def train_epoch_bilstm_seq(model, loader, criterion, optimizer, device):
    """Single training epoch for BiLSTM model."""
    model.train()
    total_loss = 0.0
    for seq_batch, qsar_batch, len_batch, y_batch in loader:
        seq_batch = seq_batch.to(device)
        qsar_batch = qsar_batch.to(device)
        y_batch = y_batch.to(device)
        
        optimizer.zero_grad()
        pred = model(seq_batch, qsar_batch, len_batch)
        loss = criterion(pred, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
    return total_loss / len(loader.dataset)

@torch.no_grad()
def evaluate_bilstm_seq(model, loader, device):
    """Evaluate BiLSTM model. Returns predictions and targets."""
    model.eval()
    all_preds, all_targets = [], []
    for seq_batch, qsar_batch, len_batch, y_batch in loader:
        seq_batch = seq_batch.to(device)
        qsar_batch = qsar_batch.to(device)
        pred = model(seq_batch, qsar_batch, len_batch)
        all_preds.append(pred.cpu().numpy())
        all_targets.append(y_batch.numpy())
    return np.vstack(all_preds).flatten(), np.vstack(all_targets).flatten()

def train_epoch_bilstm_seq_esm(model, loader, criterion, optimizer, device):
    """Single training epoch for BiLSTM model."""
    model.train()
    total_loss = 0.0
    for seq_batch, X_batch_batch, len_batch, y_batch in loader:
        seq_batch = seq_batch.to(device)
        X_batch_batch = X_batch_batch.to(device)
        y_batch = y_batch.to(device)
        
        optimizer.zero_grad()
        pred = model(seq_batch, X_batch_batch, len_batch)
        loss = criterion(pred, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
    return total_loss / len(loader.dataset)

@torch.no_grad()
def evaluate_bilstm_seq_esm(model, loader, device):
    """Evaluate BiLSTM model. Returns predictions and targets."""
    model.eval()
    all_preds, all_targets = [], []
    for seq_batch, X_batch, len_batch, y_batch in loader:
        seq_batch = seq_batch.to(device)
        X_batch = X_batch.to(device)
        pred = model(seq_batch, X_batch, len_batch)
        all_preds.append(pred.cpu().numpy())
        all_targets.append(y_batch.numpy())
    return np.vstack(all_preds).flatten(), np.vstack(all_targets).flatten()

def train_epoch_attn(model, loader, criterion, optimizer, device):
    """Single training epoch for attention pooling model."""
    model.train()
    total_loss = 0.0
    for esm_batch, qsar_batch, len_batch, y_batch in loader:
        esm_batch = esm_batch.to(device)
        qsar_batch = qsar_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        pred = model(esm_batch, qsar_batch, len_batch)
        loss = criterion(pred, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(y_batch)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate_attn(model, loader, device):
    """Evaluate attention pooling model. Returns predictions and targets."""
    model.eval()
    all_preds, all_targets = [], []
    for esm_batch, qsar_batch, len_batch, y_batch in loader:
        esm_batch = esm_batch.to(device)
        qsar_batch = qsar_batch.to(device)
        pred = model(esm_batch, qsar_batch, len_batch)
        all_preds.append(pred.cpu().numpy())
        all_targets.append(y_batch.numpy())
    return np.vstack(all_preds).flatten(), np.vstack(all_targets).flatten()
# ============================================================================
# VISUALIZATION
# ============================================================================

def plot_results(args, y, metrics, train_losses, val_losses, val_spearman,
                 train_preds, train_targets, test_preds, test_targets):
    """Generate and save training plots."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Loss curves
    ax1 = axes[0]
    ax1.plot(train_losses, 'b-', alpha=0.8, label='Train')
    ax1.plot(val_losses, 'r-', alpha=0.8, label='Val')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('MSE Loss')
    ax1.set_yscale('log')
    ax1.yaxis.set_major_locator(LogLocator(base=10.0))
    ax1.legend(loc='upper right')
    ax1b = ax1.twinx()
    ax1b.plot(val_spearman, 'green', alpha=0.6, label='Val ρ')
    ax1b.set_ylabel('Spearman ρ', color='green')
    ax1b.tick_params(axis='y', labelcolor='green')
    ax1b.set_ylim(0, 1)
    ax1.set_title('Training Progress')
    
    # Scatter plot (train / test)
    ax2 = axes[1]
    ax2.scatter(train_targets, train_preds, 
                alpha=0.25, edgecolors='none', s=5, c='blue', label='Train', marker='x')
    ax2.scatter(test_targets, test_preds, 
                alpha=0.7, edgecolors='none', s=10, c='orange', label='Test', marker='o')
    pad = 0.1 * (y.max() - y.min())
    lims = [y.min() - pad, y.max() + pad]
    ax2.plot(lims, lims, 'k--', alpha=0.6, linewidth=1, label='Ideal')
    ax2.set_xlim(lims)
    ax2.set_ylim(lims)
    ax2.set_xlabel('Actual log₁₀(MIC)')
    ax2.set_ylabel('Predicted log₁₀(MIC)')
    ax2.set_title(f'Test: R² = {metrics["R²"]:.3f}, ρ = {metrics["Spearman ρ"]:.3f}')
    ax2.legend(loc='upper left', fontsize=8, framealpha=0.9)
    ax2.set_aspect('equal', 'box')
    
    # Enrichment curve
    ax3 = axes[2]
    potent_thresh = np.percentile(test_targets, 10)
    is_potent = test_targets <= potent_thresh
    n_potent = is_potent.sum()
    n = len(test_preds)
    sort_idx = np.argsort(test_preds)
    cumulative_potent = np.cumsum(is_potent[sort_idx])
    x_pct = np.arange(1, n + 1) / n * 100
    
    ax3.plot(x_pct, cumulative_potent, 'b-', linewidth=2, label='Model')
    ax3.plot(x_pct, np.minimum(np.arange(1, n + 1), n_potent), 'g--', linewidth=1.5, alpha=0.7, label='Perfect')
    ax3.plot(x_pct, np.arange(1, n + 1) * (n_potent / n), 'k:', alpha=0.5, label='Random')
    
    for thresh, color in [(1, 'purple'), (5, 'red'), (10, 'orange'), (20, 'brown')]:
        k = max(1, int(n * thresh / 100))
        hits = cumulative_potent[k - 1]
        ef_val = metrics[f'EF@{thresh}%']
        ax3.scatter([thresh], [hits], color=color, s=60, zorder=5, edgecolors='white', linewidths=1.5)
        ax3.annotate(f'EF@{thresh}%={ef_val:.1f}x', xy=(thresh, hits), xytext=(thresh + 2, hits + 1),
                    fontsize=8, color=color)
    
    ax3.set_xlabel('% of Peptides Screened')
    ax3.set_ylabel('Cumulative Potent Peptides Found')
    ax3.set_title(f'Enrichment Curve (BEDROC={metrics["BEDROC"]:.3f})')
    ax3.legend(loc='lower right', fontsize=9)
    ax3.set_xlim(0, 100)
    ax3.set_ylim(0, n_potent * 1.1)
    
    plt.tight_layout()
    
    # Compact run info footer
    if args.model == 'mlp':
        model_info = f"MLP {args.hidden_dims}"
    elif args.model == 'bilstm':
        model_info = f"BiLSTM h={args.lstm_hidden}×{args.lstm_layers}" + (" +QSAR" if not args.pure_bilstm else "")
    elif args.model == 'bilstm_seq':
        model_info = f"BiLSTM Seq h={args.lstm_hidden}×{args.lstm_layers}" + (" +QSAR" if not args.pure_bilstm else "")
    elif args.model == 'bilstm_seq_esm':
        model_info = f"BiLSTM Seq e_dim:{args.embed_dim} + ESM h={args.lstm_hidden}×{args.lstm_layers}" + (" +QSAR" if not args.pure_bilstm else "")
    else:
        model_info = f"AttnPool {args.mlp_hidden}"
    info_str = (f"{datetime.now():%Y-%m-%d %H:%M} | {args.h5_file} | {model_info} | "
                f"lr={args.lr} drop={args.dropout} | N={len(y)}") 
    fig.text(0.5, 0.01, info_str, ha='center', fontsize=7, color='gray', family='monospace')

    
    plt.subplots_adjust(bottom=0.12)
    plt.savefig(args.plot_path, dpi=150)
    print(f"\n    Plot saved to: {args.plot_path}")
    plt.show()

# ============================================================================
# MAIN
# ============================================================================

def main():
    args = get_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    if args.model == 'bilstm' and args.pure_bilstm:
        model_desc = "BILSTM (pure, no QSAR)"
    elif args.model == 'bilstm':
        model_desc = "BILSTM + QSAR"
    elif args.model == 'attn':
        model_desc = "ATTNPOOL + QSAR"
    elif args.model == 'bilstm_seq' and args.pure_bilstm:
        model_desc = 'BiLSTM (seq, no QSAR)'
    elif args.model == 'bilstm_seq':
        model_desc = "BiLSTM (seq + QSAR)"
    elif args.model == 'bilstm_seq_esm' and args.pure_bilstm:
        model_desc = "BiLSTM (seq + ESM)"
    elif args.model == 'bilstm_seq_esm':
        model_desc = "BiLSTM (seq + ESM + QSAR)"
    else:
        model_desc = "MLP"
    print(f"Model type: {model_desc}")
    
    # 1. Load data
    print(f"\n[1] Loading data from: {args.h5_file}")
    with h5py.File(args.h5_file, 'r') as hf:
        esm_embeddings = hf['esm_embeddings'][:]
        qsar_features = hf['qsar_features'][:]
        log_mic = hf['log_mic'][:]
        sequences = hf["sequences"][:].astype(str)
        print(f"    ESM (pooled): {esm_embeddings.shape}, QSAR: {qsar_features.shape}, Targets: {log_mic.shape}")
        
        # Load full embeddings for sequence models
        if args.model in ('bilstm', 'attn'):
            esm_full = hf['esm_full'][:]
            seq_lengths = hf['seq_lengths'][:]
            print(f"    ESM (full): {esm_full.shape}, Lengths: {seq_lengths.shape}")

        if args.model in ('bilstm_seq', 'bilstm_seq_esm'):
            sequences = hf['sequences'][:].astype(str)
            seq_lengths = hf['seq_lengths'][:]
            print(f"    Sequences: {sequences.shape}, Lengths: {seq_lengths.shape}")
    y = log_mic

    aa_vocab = create_aa_vocab()
    vocab_size = len(aa_vocab)

    if args.model in ('bilstm_seq', 'bilstm_seq_esm'): 
        print(f"\n     Encoding sequences ...")
        encoded_sequences = encode_seq(sequences, aa_vocab)
        print(f"    Shape: {encoded_sequences.shape}, Vocab: {vocab_size}")
    
    # 2. Train/Val/Test split
    print(f"\n[2] Splitting data")
    n_total = len(y)
    n_test = int(n_total * args.test_frac)
    n_val = int(n_total * args.val_frac)
    n_train = n_total - n_val - n_test
    print(f"    Train: {n_train}, Val: {n_val}, Test: {n_test}")
    
    # Use torch-based splitting for reproducibility (matches original random_split behavior)
    torch_gen = torch.Generator().manual_seed(args.seed)
    all_indices = torch.randperm(n_total, generator=torch_gen).numpy()
            #all_indices = shuffled indices randomly generated --> array([3, 7, 1, 9, 0, 5, 2, 8, 6, 4])
    
    train_idx = all_indices[:n_train]
            # first n_train indices in all_indices --> array([3, 7, 1, 9, 0)
    val_idx = all_indices[n_train:n_train + n_val]
    test_idx = all_indices[n_train + n_val:]

    # 3. Normalise QSAR features
    print("\n[3] Normalising features")
    qsar_scaler = StandardScaler()
    qsar_scaler.fit(qsar_features[train_idx])
    qsar_normed = qsar_scaler.transform(qsar_features)

    esm_scaler = None
    esm_normed = None

    if args.model == 'mlp':
        # MLP mode: concatenate pooled ESM + QSAR
        esm_scaler = StandardScaler()
        esm_scaler.fit(esm_embeddings[train_idx])
        esm_normed = esm_scaler.transform(esm_embeddings)
        
        if args.feature_type == 'esm':
            X = esm_normed
        elif args.feature_type == 'qsar':
            X = qsar_normed
        else:
            X = np.hstack([esm_normed, qsar_normed])
        
        print(f"    Using: {args.feature_type} -> {X.shape[1]} features")
    
    if args.model == 'bilstm_seq_esm': 
        # BiLSTM_seq with esm: concatenate pooled ESM + QSAR
        esm_scaler = StandardScaler()
        esm_scaler.fit(esm_embeddings[train_idx])
        esm_normed = esm_scaler.transform(esm_embeddings)

        if args.pure_bilstm: 
            X = esm_normed
        else: 
            X = np.hstack([esm_normed, qsar_normed])
        
        print(f"    Using: {args.feature_type} -> {X.shape[1]} features")

    if args.model == 'mlp':
        # MLP datasets
        train_ds = PeptideDataset(X[train_idx], y[train_idx])
        val_ds = PeptideDataset(X[val_idx], y[val_idx])
        test_ds = PeptideDataset(X[test_idx], y[test_idx])
        
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    elif args.model == 'bilstm_seq':
        # BiLSTM (Sequence as input)
        train_ds = PeptideDatasetSequence(encoded_sequences[train_idx], qsar_normed[train_idx], 
                                       seq_lengths[train_idx], y[train_idx])
        val_ds = PeptideDatasetSequence(encoded_sequences[val_idx], qsar_normed[val_idx],
                                     seq_lengths[val_idx], y[val_idx])
        test_ds = PeptideDatasetSequence(encoded_sequences[test_idx], qsar_normed[test_idx],
                                      seq_lengths[test_idx], y[test_idx])
        
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size)
    
    elif args.model == 'bilstm_seq_esm':
        # BiLSTM (Sequence as input)
        train_ds = PeptideDatasetSequenceESM(encoded_sequences[train_idx], X[train_idx], 
                                       seq_lengths[train_idx], y[train_idx])
        val_ds = PeptideDatasetSequenceESM(encoded_sequences[val_idx], X[val_idx],
                                     seq_lengths[val_idx], y[val_idx])
        test_ds = PeptideDatasetSequenceESM(encoded_sequences[test_idx], X[test_idx],
                                      seq_lengths[test_idx], y[test_idx])
        
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    else:
        # Sequence models (BiLSTM / Attention)
        train_ds = PeptideDatasetFull(esm_full[train_idx], qsar_normed[train_idx], 
                                       seq_lengths[train_idx], y[train_idx])
        val_ds = PeptideDatasetFull(esm_full[val_idx], qsar_normed[val_idx],
                                     seq_lengths[val_idx], y[val_idx])
        test_ds = PeptideDatasetFull(esm_full[test_idx], qsar_normed[test_idx],
                                      seq_lengths[test_idx], y[test_idx])
        
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size)
        test_loader = DataLoader(test_ds, batch_size=args.batch_size)
    
    # 4. Build model
    if args.model == 'mlp':
        print(f"\n[4] Building MLP: {X.shape[1]} -> {args.hidden_dims} -> 1")
        model = MLP(X.shape[1], args.hidden_dims, args.dropout, args.activation).to(device)
    
    elif args.model == 'bilstm':
        esm_dim = esm_full.shape[2]
        qsar_dim = 0 if args.pure_bilstm else qsar_normed.shape[1]
        model_name = "BiLSTM (pure)" if args.pure_bilstm else "BiLSTM_QSAR"
        print(f"\n[4] Building {model_name}:")
        print(f"    ESM dim: {esm_dim}" + (f", QSAR dim: {qsar_dim}" if not args.pure_bilstm else ""))
        print(f"    LSTM: {args.lstm_hidden} hidden x {args.lstm_layers} layers (bidirectional)")
        print(f"    MLP head: {args.mlp_hidden} -> 1")
        model = BiLSTM_QSAR(
            esm_dim=esm_dim,
            qsar_dim=qsar_dim,
            lstm_hidden=args.lstm_hidden,
            lstm_layers=args.lstm_layers,
            mlp_hidden=args.mlp_hidden,
            dropout=args.dropout,
            activation=args.activation
        ).to(device)

    elif args.model == 'bilstm_seq': 
        qsar_dim = 0 if args.pure_bilstm else qsar_normed.shape[1]
        model_name = "BiLSTM (sequence only)" if args.pure_bilstm else "BiLSTM_SEQ_QSAR"
        print(f"\n[4] Building {model_name}:")
        print(f"    Vocab: {vocab_size}, Embed: {args.embed_dim}" + (f", QSAR dim: {qsar_dim}" if not args.pure_bilstm else ""))
        print(f"    LSTM: {args.lstm_hidden} hidden x {args.lstm_layers} layers (bidirectional)")
        print(f"    MLP head: {args.mlp_hidden} -> 1")
        print()
        model = BiLSTM_SEQ(
        vocab_size=vocab_size,
        embed_dim=args.embed_dim,
        qsar_dim=qsar_dim,
        lstm_hidden=args.lstm_hidden,
        lstm_layers=args.lstm_layers,
        mlp_hidden=args.mlp_hidden,
        dropout=args.dropout,
        activation=args.activation
    ).to(device)

    elif args.model == 'bilstm_seq_esm': 
            input_dim = X.shape[1]
            model_name = "BiLSTM (sequence only + ESM)" if args.pure_bilstm else "BiLSTM_seq (ESM+QSAR)"
            print(f"\n[4] Building {model_name}:")
            print(f"    Vocab: {vocab_size}, Embed: {args.embed_dim}")
            print(f"    Input dims: {input_dim}")
            print(f"    LSTM: {args.lstm_hidden} hidden x {args.lstm_layers} layers (bidirectional)")
            print(f"    MLP head: {args.mlp_hidden} -> 1")
            print()
            model = BiLSTM_SEQ_ESM(
            vocab_size=vocab_size,
            embed_dim=args.embed_dim,
            input_dim=input_dim,
            lstm_hidden=args.lstm_hidden,
            lstm_layers=args.lstm_layers,
            mlp_hidden=args.mlp_hidden,
            dropout=args.dropout,
            activation=args.activation
        ).to(device)

    else:
        esm_dim = esm_full.shape[2]
        qsar_dim = qsar_normed.shape[1]
        print(f"\n[4] Building AttnPool_QSAR:")
        print(f"    ESM dim: {esm_dim}, QSAR dim: {qsar_dim}")
        print(f"    MLP head: {args.mlp_hidden} -> 1")
        model = AttnPool_QSAR(
            esm_dim=esm_dim,
            qsar_dim=qsar_dim,
            mlp_hidden=args.mlp_hidden,
            dropout=args.dropout,
            activation=args.activation,
        ).to(device)
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"    Parameters: {n_params:,}")
    
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    
    # LR scheduler
    scheduler = None
    if args.scheduler == 'plateau':
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    elif args.scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    #Early Stopping
    early_stopping = None
    if args.early_stop:
        early_stopping = EarlyStopping(patience=args.patience, delta=args.delta, verbose=True)
        

    if args.save_model:
        os.makedirs(os.path.dirname(args.save_model) or ".", exist_ok=True)

    # 5. Training loop
    print(f"\n[5] Training for {args.epochs} epochs")
    train_losses, val_losses, val_spearman = [], [], []

    best_val = float('inf')
    best_epoch = 0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        if args.model == 'mlp':
            train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
            val_preds, val_targets = evaluate(model, val_loader, device)
        elif args.model == 'bilstm':
            train_loss = train_epoch_bilstm(model, train_loader, criterion, optimizer, device)
            val_preds, val_targets = evaluate_bilstm(model, val_loader, device)
        elif args.model == 'bilstm_seq': 
            train_loss = train_epoch_bilstm_seq(model, train_loader, criterion, optimizer, device)
            val_preds, val_targets = evaluate_bilstm_seq(model, val_loader, device)
        elif args.model == 'bilstm_seq_esm':
            train_loss = train_epoch_bilstm_seq_esm(model, train_loader, criterion, optimizer, device)
            val_preds, val_targets = evaluate_bilstm_seq_esm(model, val_loader, device)
        else:
            train_loss = train_epoch_attn(model, train_loader, criterion, optimizer, device)
            val_preds, val_targets = evaluate_attn(model, val_loader, device)
        
        train_losses.append(train_loss)
        val_loss = ((val_preds - val_targets) ** 2).mean()
        val_losses.append(val_loss)
        rho, _ = spearmanr(val_targets, val_preds)
        val_spearman.append(rho)
        
        # Step scheduler
        if scheduler:
            if args.scheduler == 'plateau':
                scheduler.step(val_loss)
            else:
                scheduler.step()
        
        val_mae = np.abs(val_preds - val_targets).mean()
        lr = optimizer.param_groups[0]['lr']


        is_best = val_loss < best_val - 1e-12
        if is_best:
            best_val = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        
        print(f"    Epoch {epoch:3d}: train={train_loss:.4f}, val={val_loss:.4f}, ρ={rho:.3f}, MAE={val_mae:.3f}, lr={lr:.2e}")
        
        if early_stopping is not None:
            early_stopping.check_early_stop(val_loss)
            if early_stopping.stop_training:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, best val {best_val:.6f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    
    # 6. Save model
        if args.save_model:
            if best_state is None:
                best_state = copy.deepcopy(model.state_dict())
                best_epoch = args.epochs
                best_val = float(val_losses[-1]) if len(val_losses) else float('inf')
                
            save_dict = {
            'model_state_dict': best_state,
            'qsar_scaler_mean': qsar_scaler.mean_,
            'qsar_scaler_scale': qsar_scaler.scale_,
            'args': vars(args),
            'best_epoch': best_epoch,
            'best_val_loss': float(best_val)
        }
                
            if args.model == 'mlp' and args.feature_type != 'qsar':
                save_dict['esm_scaler_mean'] = esm_scaler.mean_
                save_dict['esm_scaler_scale'] = esm_scaler.scale_
            
            if args.model == 'bilstm_seq_esm':
                save_dict['esm_scaler_mean'] = esm_scaler.mean_
                save_dict['esm_scaler_scale'] = esm_scaler.scale_
            
            if args.model in ['bilstm_seq', 'bilstm_seq_esm']:
                save_dict['aa_vocab'] = aa_vocab

            torch.save(save_dict, args.save_model)
            print(f"Saved best checkpoint to: {args.save_model}")

    # 7. Final evaluation
    print(f"\n[6] Final Evaluation on Test Set")
    if args.model == 'mlp':
        train_preds, train_targets = evaluate(model, train_loader, device)
        val_preds, val_targets = evaluate(model, val_loader, device)
        test_preds, test_targets = evaluate(model, test_loader, device)

    elif args.model == 'bilstm':
        train_preds, train_targets = evaluate_bilstm(model, train_loader, device)
        val_preds, val_targets = evaluate_bilstm(model, val_loader, device)
        test_preds, test_targets = evaluate_bilstm(model, test_loader, device)

    elif args.model == 'bilstm_seq':
        train_preds, train_targets = evaluate_bilstm_seq(model, train_loader, device)
        val_preds, val_targets = evaluate_bilstm_seq(model, val_loader, device)
        test_preds, test_targets = evaluate_bilstm_seq(model, test_loader, device)
   
    elif args.model == 'bilstm_seq_esm':
        train_preds, train_targets = evaluate_bilstm_seq_esm(model, train_loader, device)
        val_preds, val_targets = evaluate_bilstm_seq_esm(model, val_loader, device)
        test_preds, test_targets = evaluate_bilstm_seq_esm(model, test_loader, device)
   
    else:
        train_preds, train_targets = evaluate_attn(model, train_loader, device)
        val_preds, val_targets = evaluate_attn(model, val_loader, device)
        test_preds, test_targets = evaluate_attn(model, test_loader, device)
    metrics = compute_metrics(test_targets, test_preds)
    
    print(f"\n    --- Regression Metrics ---")
    print(f"    R²: {metrics['R²']:.4f}, RMSE: {metrics['RMSE']:.4f}, MAE: {metrics['MAE']:.4f}")
    print(f"    Spearman ρ: {metrics['Spearman ρ']:.4f}")
    
    print(f"\n    --- Drug Discovery Metrics ---")
    print(f"    BEDROC (α=20): {metrics['BEDROC']:.4f}")
    print(f"        EF@1%: {metrics['EF@1%']:.2f} x")
    print(f"        EF@5%: {metrics['EF@5%']:.2f} x")
    print(f"        EF@10%: {metrics['EF@10%']:.2f} x")
    print(f"        EF@20%: {metrics['EF@20%']:.2f} x")
    print(f"    Precision@10%: {metrics['Precision@10%']:.2%}")
    print(f"    Recall@10%: {metrics['Recall@10%']:.2%}")
    print(f"    (Found {metrics['hits@10%']:.0f} of {metrics['n_potent']:.0f} potent peptides in top 10%)")


    # 8. Visualisation
    if not args.no_plot:
        plot_results(args, y, metrics, train_losses, val_losses, val_spearman,
                     train_preds, train_targets, test_preds, test_targets)
    
    # 9. Save input sequences | predictions | true values
    if args.save_data: 
        os.makedirs("model_comparisons/ecoli_test_pred123", exist_ok=True)

        # train_seqs = sequences[train_idx]
        val_seqs = sequences[val_idx]
        test_seqs = sequences[test_idx]

        
        # df_train = pd.DataFrame({
        #     "Sequence":train_seqs,
        #     "log_mic_pred": train_preds,
        #     "log_mic": train_targets
        # })

        df_val = pd.DataFrame({
            "Sequence":val_seqs,
            "log_mic_pred": val_preds,
            "log_mic": val_targets
        })

        df_test = pd.DataFrame({
            "Sequence":test_seqs,
            "log_mic_pred": test_preds,
            "log_mic": test_targets
        })
        if args.model == 'mlp':
            if args.feature_type == 'both': 
                model_suffix = f"{args.model}_both"
            elif args.feature_type == 'esm': 
                model_suffix = f"{args.model}_esm"
            elif args.feature_type == 'qsar': 
                model_suffix = f"{args.model}_qsar"
            
        elif args.pure_bilstm:
            model_suffix = args.model
        else: 
            model_suffix = f"{args.model}_qsar"
        
        df_test.to_csv(f"model_comparisons/ecoli_test_pred123/{model_suffix}_test.csv", index=False)
        df_val.to_csv(f"model_comparisons/ecoli_test_pred123/{model_suffix}_val.csv", index=False)
        
        print(f"\nSaved --> test to model_comparisons/ecoli_test_pred123/{model_suffix}_test.csv")
        print(f"\nSaved --> val to model_comparisons/ecoli_test_pred123/{model_suffix}_val.csv")


        
    print("\nDone!")

if __name__ == "__main__":
    main()

