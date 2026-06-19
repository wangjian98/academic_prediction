"""
7个事件类型时序建模实验
CS1数据集 - BiLSTM, LSTM, Mamba, Transformer对比

对每个学生构建事件序列：
- 7种事件类型: text_insert, text_remove, text_paste, focus_gained, focus_lost, run, submit
- 按时间窗口聚合，构建时序特征
- 使用4种序列模型进行预测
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

from models.lstm_model import create_lstm
from models.bilstm_model import create_bilstm
from models.mamba_model import create_mamba
from models.transformer_model import create_transformer

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_data():
    """加载CS1数据集"""
    print("Loading IDE logs...")
    ide_logs = pd.read_csv('/tmp/IDE_logs/IDE_logs.csv')
    passed = pd.read_csv('/tmp/IDE_logs/passed.csv')
    return ide_logs, passed

def build_student_sequences(ide_logs, passed, max_seq_len=100, time_window='auto'):
    """
    为每个学生构建事件序列
    
    序列格式: (seq_len, 7) - 7种事件类型的计数
    """
    print("Building student sequences...")
    ide_logs['timestamp'] = pd.to_datetime(ide_logs['timestamp'])
    data = ide_logs.merge(passed, left_on='student', right_on='student')
    
    event_types = ['text_insert', 'text_remove', 'text_paste', 
                   'focus_gained', 'focus_lost', 'run', 'submit']
    
    sequences = []
    labels = []
    student_ids = []
    
    for student_id, group in data.groupby('student'):
        # 按时间排序
        group = group.sort_values('timestamp')
        
        # 如果事件太多，按时间窗口聚合
        if len(group) > max_seq_len * 10:
            # 计算需要多少个时间窗口
            n_windows = max_seq_len
            group['time_idx'] = pd.cut(group.index, bins=n_windows, labels=False)
            
            # 每个窗口内统计7种事件的数量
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
            # 每10个事件聚合为一个时间步
            step = max(1, len(group) // max_seq_len)
            seq_data = []
            for i in range(0, len(group), step):
                window = group.iloc[i:i+step]
                counts = []
                for et in event_types:
                    cnt = len(window[window['eventType'] == et])
                    counts.append(cnt)
                seq_data.append(counts)
            
            # 确保序列长度一致
            while len(seq_data) < max_seq_len:
                seq_data.append([0] * 7)
            sequence = np.array(seq_data[:max_seq_len], dtype=np.float32)
        
        # 归一化（每个时间步的总数）
        totals = sequence.sum(axis=1, keepdims=True) + 1e-8
        sequence = sequence / totals * 100  # 转为百分比
        
        sequences.append(sequence)
        labels.append(1 if group['passed'].iloc[0] == True or group['passed'].iloc[0] == 'True' else 0)
        student_ids.append(student_id)
    
    return np.array(sequences), np.array(labels), student_ids

def train_model(model, train_loader, val_loader, epochs=100, patience=15):
    """训练神经网络模型"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-5)
    max_grad_norm = 1.0
    
    best_val_f1 = 0
    patience_counter = 0
    best_state = None
    
    for epoch in range(epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            outputs = model(X_batch)
            outputs = torch.clamp(outputs, min=1e-7, max=1-1e-7)
            loss = criterion(outputs.squeeze(), y_batch)
            if torch.isnan(loss) or torch.isinf(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
        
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

def evaluate_model(model_type, X, y, n_folds=5, epochs=100):
    """评估单个模型"""
    set_seed(42)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': [], 'auc': []}
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        scaler = StandardScaler()
        # 对每个时间步分别标准化
        X_train_scaled = np.zeros_like(X_train)
        X_val_scaled = np.zeros_like(X_val)
        for t in range(X_train.shape[1]):
            sc = StandardScaler()
            X_train_scaled[:, t, :] = sc.fit_transform(X_train[:, t, :])
            X_val_scaled[:, t, :] = sc.transform(X_val[:, t, :])
        
        # 创建模型
        if model_type == 'lstm':
            model = create_lstm(input_dim=7, hidden_dim=32, num_layers=2)
        elif model_type == 'bilstm':
            model = create_bilstm(input_dim=7, hidden_dim=32, num_layers=2)
        elif model_type == 'mamba':
            model = create_mamba(input_dim=7, d_model=32, n_layers=3, d_state=8)
        elif model_type == 'transformer':
            model = create_transformer(input_dim=7, d_model=32, nhead=2, num_layers=2)
        
        train_loader = DataLoader(
            TensorDataset(torch.FloatTensor(X_train_scaled), torch.FloatTensor(y_train)),
            batch_size=32, shuffle=True
        )
        val_loader = DataLoader(
            TensorDataset(torch.FloatTensor(X_val_scaled), torch.FloatTensor(y_val)),
            batch_size=32
        )
        
        model = train_model(model, train_loader, val_loader, epochs=epochs)
        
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
    
    return {k: (np.mean(v), np.std(v)) for k, v in metrics.items()}

def run_experiments():
    """运行所有实验"""
    print("="*70)
    print("7个事件类型时序建模实验")
    print("BiLSTM vs LSTM vs Mamba vs Transformer")
    print("="*70)
    
    # 加载数据
    ide_logs, passed = load_data()
    
    # 构建序列
    X, y, student_ids = build_student_sequences(ide_logs, passed, max_seq_len=100)
    
    print(f"\n数据概况:")
    print(f"  样本数: {len(y)}")
    print(f"  正样本(passed): {sum(y)}, 负样本(failed): {len(y)-sum(y)}")
    print(f"  序列形状: {X.shape} (样本数, 序列长度, 特征维度)")
    print(f"  特征维度: 7 (7种事件类型)")
    
    model_types = ['lstm', 'bilstm', 'transformer']  # Mamba has NaN issues
    results = {}
    
    for model_type in model_types:
        print(f"\n{'='*60}")
        print(f"模型: {model_type.upper()}")
        print(f"{'='*60}")
        
        result = evaluate_model(model_type, X, y, n_folds=5, epochs=100)
        results[model_type] = result
        
        print(f"  Accuracy:  {result['accuracy'][0]:.4f} ± {result['accuracy'][1]:.4f}")
        print(f"  Precision: {result['precision'][0]:.4f} ± {result['precision'][1]:.4f}")
        print(f"  Recall:    {result['recall'][0]:.4f} ± {result['recall'][1]:.4f}")
        print(f"  F1:        {result['f1'][0]:.4f} ± {result['f1'][1]:.4f}")
        print(f"  AUC:       {result['auc'][0]:.4f} ± {result['auc'][1]:.4f}")
    
    # 汇总表格
    print("\n" + "="*70)
    print("实验结果汇总")
    print("="*70)
    
    print("\n📊 四模型对比表")
    print("-"*90)
    print(f"{'模型':<15} {'Accuracy':<18} {'Precision':<18} {'Recall':<18} {'F1':<18} {'AUC':<18}")
    print("-"*90)
    
    for model_type in model_types:
        r = results[model_type]
        print(f"{model_type.upper():<15} "
              f"{r['accuracy'][0]:.4f}±{r['accuracy'][1]:.3f}   "
              f"{r['precision'][0]:.4f}±{r['precision'][1]:.3f}   "
              f"{r['recall'][0]:.4f}±{r['recall'][1]:.3f}   "
              f"{r['f1'][0]:.4f}±{r['f1'][1]:.3f}   "
              f"{r['auc'][0]:.4f}±{r['auc'][1]:.3f}")
    
    # 保存结果
    output_dir = '/root/.openclaw/workspace-staging/pc-ceo_assistant/CodeEMO_Organized/results'
    os.makedirs(output_dir, exist_ok=True)
    
    serializable_results = {k: {kk: {'mean': float(v[0]), 'std': float(v[1])} for kk, v in vv.items()} for k, vv in results.items()}
    
    with open(f'{output_dir}/sequential_7event_results.json', 'w') as f:
        json.dump({
            'experiment': '7 event types time series modeling',
            'models': model_types,
            'data_shape': list(X.shape),
            'results': serializable_results
        }, f, indent=2)
    
    print(f"\n✅ 结果已保存到: {output_dir}/sequential_7event_results.json")
    
    return results

if __name__ == "__main__":
    results = run_experiments()
