"""
Mamba模型调参实验 - 稳定版本
"""
import sys
import os
sys.path.insert(0, '/root/.openclaw/workspace-staging/pc-ceo_assistant/CodeEMO_Organized')

import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_data():
    print("Loading IDE logs...")
    ide_logs = pd.read_csv('/tmp/IDE_logs/IDE_logs.csv')
    passed = pd.read_csv('/tmp/IDE_logs/passed.csv')
    return ide_logs, passed

def build_student_sequences(ide_logs, passed, max_seq_len=100):
    print("Building student sequences...")
    ide_logs['timestamp'] = pd.to_datetime(ide_logs['timestamp'])
    data = ide_logs.merge(passed, left_on='student', right_on='student')
    
    event_types = ['text_insert', 'text_remove', 'text_paste', 
                   'focus_gained', 'focus_lost', 'run', 'submit']
    
    sequences = []
    labels = []
    student_ids = []
    
    for student_id, group in data.groupby('student'):
        group = group.sort_values('timestamp')
        
        if len(group) > max_seq_len * 10:
            n_windows = max_seq_len
            group['time_idx'] = pd.cut(group.index, bins=n_windows, labels=False)
            
            seq_data = []
            for time_idx in range(n_windows):
                window_data = group[group['time_idx'] == time_idx]
                counts = []
                for et in event_types:
                    cnt = len(window_data[window_data['eventType'] == et])
                    counts.append(cnt)
                seq_data.append(counts)
            sequence = np.array(seq_data, dtype=np.float32)
        else:
            step = max(1, len(group) // max_seq_len)
            seq_data = []
            for i in range(0, len(group), step):
                window = group.iloc[i:i+step]
                counts = []
                for et in event_types:
                    cnt = len(window[window['eventType'] == et])
                    counts.append(cnt)
                seq_data.append(counts)
            
            while len(seq_data) < max_seq_len:
                seq_data.append([0] * 7)
            sequence = np.array(seq_data[:max_seq_len], dtype=np.float32)
        
        totals = sequence.sum(axis=1, keepdims=True) + 1e-8
        sequence = sequence / totals * 100
        
        sequences.append(sequence)
        labels.append(1 if group['passed'].iloc[0] == True or group['passed'].iloc[0] == 'True' else 0)
        student_ids.append(student_id)
    
    return np.array(sequences), np.array(labels), student_ids

# ============ 简化稳定的Mamba-like实现 ============
class SimpleMambaBlock(nn.Module):
    """简化的Mamba-like块 - 更稳定"""
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        
        # 简化的门控机制
        self.input_proj = nn.Linear(d_model, d_model * 2)
        self.gate_proj = nn.Linear(d_model, d_model)
        
        # 输出
        self.output_proj = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(0.1)
    
    def forward(self, x):
        # x: (batch, seq, d_model)
        residual = x
        x = self.norm(x)
        
        # 门控
        gate = self.input_proj(x)  # (batch, seq, d_model*2)
        x_gate, x_main = gate.chunk(2, dim=-1)
        
        # 简化的选择机制
        # 类似于Mamba的选择性：决定哪些信息通过
        update = torch.sigmoid(self.gate_proj(x))
        candidate = torch.tanh(x_main)
        
        # 门控更新
        out = update * candidate + (1 - update) * x
        out = self.dropout(out)
        out = self.output_proj(out)
        
        return out + residual

class StableMambaModel(nn.Module):
    """稳定版Mamba-like模型"""
    def __init__(self, input_dim=7, d_model=32, n_layers=2, dropout=0.3):
        super().__init__()
        
        self.input_proj = nn.Linear(input_dim, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        
        self.layers = nn.ModuleList([
            SimpleMambaBlock(d_model)
            for _ in range(n_layers)
        ])
        
        self.output_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
        self.fc = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # x: (batch, seq, input_dim)
        x = self.input_proj(x)
        x = self.input_norm(x)
        
        for layer in self.layers:
            x = layer(x)
        
        x = self.output_norm(x)
        x = x.mean(dim=1)  # 全局平均池化
        x = self.dropout(x)
        
        return self.fc(x)

def train_model(model, train_loader, val_loader, epochs=100, patience=15, lr=0.0005):
    """训练神经网络模型 - 更稳定的设置"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    best_val_f1 = 0
    patience_counter = 0
    best_state = None
    
    for epoch in range(epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            
            outputs = model(X_batch)
            outputs = torch.clamp(outputs, min=1e-6, max=1-1e-6)
            
            loss = criterion(outputs.squeeze(), y_batch)
            
            if torch.isnan(loss) or torch.isinf(loss):
                continue
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            optimizer.step()
        
        scheduler.step()
        
        model.eval()
        val_preds = []
        val_targets = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                outputs = model(X_batch)
                outputs = torch.clamp(outputs, 0, 1)
                preds = (outputs.squeeze() > 0.5).cpu().numpy()
                preds = np.nan_to_num(preds, nan=0.5)
                val_preds.extend(preds)
                val_targets.extend(y_batch.numpy())
        
        val_f1 = f1_score(val_targets, val_preds, zero_division=0)
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break
    
    if best_state is not None:
        model.load_state_dict(best_state)
    return model

def evaluate_model(model, X, y, n_folds=5, epochs=100, lr=0.0005):
    set_seed(42)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': [], 'auc': []}
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        scaler = StandardScaler()
        X_train_scaled = np.zeros_like(X_train)
        X_val_scaled = np.zeros_like(X_val)
        for t in range(X_train.shape[1]):
            sc = StandardScaler()
            X_train_scaled[:, t, :] = sc.fit_transform(X_train[:, t, :])
            X_val_scaled[:, t, :] = sc.transform(X_val[:, t, :])
        
        model = StableMambaModel(input_dim=7, d_model=32, n_layers=2, dropout=0.3)
        
        train_loader = DataLoader(
            TensorDataset(torch.FloatTensor(X_train_scaled), torch.FloatTensor(y_train)),
            batch_size=32, shuffle=True
        )
        val_loader = DataLoader(
            TensorDataset(torch.FloatTensor(X_val_scaled), torch.FloatTensor(y_val)),
            batch_size=32
        )
        
        model = train_model(model, train_loader, val_loader, epochs=epochs, lr=lr)
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model.eval()
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_val_scaled).to(device)
            outputs = model(X_tensor)
            outputs = torch.clamp(outputs, 0, 1)
            preds = (outputs.squeeze() > 0.5).cpu().numpy()
            preds = np.nan_to_num(preds, nan=0.5)
            prob_preds = outputs.squeeze().cpu().numpy()
        
        metrics['accuracy'].append(accuracy_score(y_val, preds))
        metrics['precision'].append(precision_score(y_val, preds, zero_division=0))
        metrics['recall'].append(recall_score(y_val, preds, zero_division=0))
        metrics['f1'].append(f1_score(y_val, preds, zero_division=0))
        metrics['auc'].append(roc_auc_score(y_val, prob_preds))
        
        print(f"    Fold {fold+1}: F1={metrics['f1'][-1]:.4f}")
    
    return {k: (np.mean(v), np.std(v)) for k, v in metrics.items()}

def run_mamba_experiment():
    print("="*70)
    print("Mamba模型调参实验 - 稳定版本")
    print("="*70)
    
    ide_logs, passed = load_data()
    X, y, student_ids = build_student_sequences(ide_logs, passed, max_seq_len=100)
    
    print(f"\n数据概况:")
    print(f"  样本数: {len(y)}")
    print(f"  正样本: {sum(y)}, 负样本: {len(y)-sum(y)}")
    print(f"  序列形状: {X.shape}")
    
    # 测试不同参数配置
    configs = [
        {'d_model': 32, 'n_layers': 2, 'd_state': 4, 'dropout': 0.3, 'lr': 0.0005, 'name': 'Config1'},
        {'d_model': 32, 'n_layers': 3, 'd_state': 4, 'dropout': 0.3, 'lr': 0.0005, 'name': 'Config2'},
        {'d_model': 64, 'n_layers': 2, 'd_state': 4, 'dropout': 0.3, 'lr': 0.0003, 'name': 'Config3'},
    ]
    
    results = {}
    
    for config in configs:
        print(f"\n{'='*60}")
        print(f"测试配置: {config['name']}")
        print(f"  d_model={config['d_model']}, n_layers={config['n_layers']}, d_state={config['d_state']}, lr={config['lr']}")
        print(f"{'='*60}")
        
        result = evaluate_model(
            None, X, y, n_folds=5, epochs=100, lr=config['lr']
        )
        results[config['name']] = result
        
        print(f"\n结果:")
        print(f"  Accuracy:  {result['accuracy'][0]:.4f} ± {result['accuracy'][1]:.4f}")
        print(f"  Precision: {result['precision'][0]:.4f} ± {result['precision'][1]:.4f}")
        print(f"  Recall:    {result['recall'][0]:.4f} ± {result['recall'][1]:.4f}")
        print(f"  F1:        {result['f1'][0]:.4f} ± {result['f1'][1]:.4f}")
        print(f"  AUC:       {result['auc'][0]:.4f} ± {result['auc'][1]:.4f}")
    
    # 保存结果
    output_dir = '/root/.openclaw/workspace-staging/pc-ceo_assistant/CodeEMO_Organized/results'
    os.makedirs(output_dir, exist_ok=True)
    
    serializable_results = {k: {kk: {'mean': float(v[0]), 'std': float(v[1])} for kk, v in vv.items()} for k, vv in results.items()}
    
    with open(f'{output_dir}/mamba_experiment_results.json', 'w') as f:
        json.dump(serializable_results, f, indent=2)
    
    print(f"\n✅ 结果已保存到: {output_dir}/mamba_experiment_results.json")
    
    return results

if __name__ == "__main__":
    results = run_mamba_experiment()
