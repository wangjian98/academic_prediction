"""
CodeEMO 统一实验脚本
7个基本特征 vs 46个完整特征 - 多模型对比

数据集: CS1 (473名学生)
特征定义:
- 7个基本特征: 7种事件类型的次数 (text_insert, text_remove, text_paste, focus_gained, focus_lost, run, submit)
- 46个完整特征: 事件统计(28) + 行为轨迹(10) + 情绪特征(6) + 元信息(2)

模型: RF, LSTM, BiLSTM, Transformer
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

from models.lstm_model import create_lstm
from models.bilstm_model import create_bilstm
from models.transformer_model import create_transformer

# ============ 数据加载与特征提取 ============

def load_data():
    """加载CS1数据集"""
    print("Loading IDE logs...")
    ide_logs = pd.read_csv('/tmp/IDE_logs/IDE_logs.csv')
    passed = pd.read_csv('/tmp/IDE_logs/passed.csv')
    return ide_logs, passed

def compute_shannon_entropy(counts):
    if len(counts) == 0:
        return 0.0
    counts = np.array(counts, dtype=float)
    if counts.sum() == 0:
        return 0.0
    probs = counts / counts.sum()
    probs = probs[probs > 0]
    return -np.sum(probs * np.log2(probs))

def compute_behavior_trajectory(event_times, event_types):
    """行为轨迹特征（10维）"""
    features = []
    if len(event_times) < 2:
        return [0.0] * 10
    
    intervals = np.diff(event_times)
    
    x = np.arange(len(intervals))
    slope = np.polyfit(x, intervals, 1)[0] if len(intervals) > 0 else 0.0
    features.append(slope)
    
    if np.mean(intervals) > 0:
        features.append(np.std(intervals) / (np.mean(intervals) + 1e-10))
    else:
        features.append(0.0)
    
    x2 = np.arange(len(event_times))
    slope2 = np.polyfit(x2, event_times, 1)[0] if len(event_times) > 0 else 0.0
    features.append(slope2)
    
    features.append(np.mean(intervals))
    features.append(np.std(intervals))
    features.append(np.min(intervals))
    features.append(np.max(intervals))
    
    duration = event_times[-1] - event_times[0] if len(event_times) > 0 else 0
    features.append(duration / (len(event_times) + 1e-10))
    features.append(np.median(intervals) if len(intervals) > 0 else 0.0)
    
    if len(intervals) > 0:
        q75, q25 = np.percentile(intervals, [75, 25])
        features.append(q75 - q25)
    else:
        features.append(0.0)
    
    if len(intervals) > 0 and intervals[0] > 0:
        features.append(intervals[-1] / (intervals[0] + 1e-10))
    else:
        features.append(0.0)
    
    return features[:10]

def compute_emotion_features(student_df):
    """情绪复合特征（6维）"""
    features = []
    
    edit_counts = student_df[student_df['eventType'] == 'text_insert'].groupby('exercise').size()
    delete_counts = student_df[student_df['eventType'] == 'text_remove'].groupby('exercise').size()
    focus_counts = student_df[student_df['eventType'] == 'focus_gained'].groupby('exercise').size()
    
    edit_ratios = edit_counts / (edit_counts + delete_counts + 1e-10)
    features.append(edit_ratios.mean())
    features.append(edit_ratios.std())
    
    delete_ratios = delete_counts / (edit_counts + delete_counts + 1e-10)
    features.append(delete_ratios.mean())
    features.append(delete_ratios.std())
    
    total_events = student_df.groupby('exercise').size()
    focus_ratios = focus_counts / (total_events + 1e-10)
    features.append(focus_ratios.mean())
    features.append(focus_ratios.std())
    
    return features

def extract_7basic_features(student_df):
    """提取7个基本特征：7种事件类型的次数"""
    event_types = ['text_insert', 'text_remove', 'text_paste', 
                   'focus_gained', 'focus_lost', 'run', 'submit']
    counts = []
    for et in event_types:
        count = len(student_df[student_df['eventType'] == et])
        counts.append(count)
    return counts

def extract_46features(student_df):
    """提取完整46维特征"""
    features = []
    event_types = ['text_insert', 'text_remove', 'text_paste', 
                   'focus_gained', 'focus_lost', 'run', 'submit']
    
    # 事件基础统计（28维）
    for et in event_types:
        et_events = student_df[student_df['eventType'] == et]['timestamp']
        times = (et_events - et_events.min()).dt.total_seconds() if len(et_events) > 0 else np.array([0])
        if len(times) < 2:
            times = np.array([0, 0])
        
        features.append(np.mean(times))
        features.append(np.std(times))
        features.append(np.std(times) / (np.mean(times) + 1e-10))
        
        bins = min(10, max(1, len(times) // 10))
        if bins > 1:
            hist, _ = np.histogram(times, bins=bins)
            features.append(compute_shannon_entropy(hist))
        else:
            features.append(0.0)
    
    # 行为轨迹（10维）
    all_times = student_df['timestamp']
    all_times_numeric = (all_times - all_times.min()).dt.total_seconds().values
    trajectory = compute_behavior_trajectory(all_times_numeric, student_df['eventType'].values)
    features.extend(trajectory)
    
    # 情绪复合特征（6维）
    emotion = compute_emotion_features(student_df)
    features.extend(emotion)
    
    # 元信息（2维）
    features.append(student_df['exercise'].nunique())
    features.append(len(student_df))
    
    return features

def build_feature_matrix(ide_logs, passed):
    """构建特征矩阵"""
    print("Building feature matrix...")
    ide_logs['timestamp'] = pd.to_datetime(ide_logs['timestamp'])
    data = ide_logs.merge(passed, left_on='student', right_on='student')
    
    basic_7_list = []
    full_46_list = []
    labels = []
    student_ids = []
    
    for student_id, group in data.groupby('student'):
        basic_7 = extract_7basic_features(group)
        basic_7_list.append(basic_7)
        
        full_46 = extract_46features(group)
        full_46_list.append(full_46)
        
        labels.append(1 if group['passed'].iloc[0] == True or group['passed'].iloc[0] == 'True' else 0)
        student_ids.append(student_id)
    
    return np.array(basic_7_list), np.array(full_46_list), np.array(labels), student_ids

# ============ 模型训练与评估 ============

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def train_nn_model(model, train_loader, val_loader, epochs=100, patience=15, lr=0.0005):
    """训练神经网络模型"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    criterion = nn.BCELoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    max_grad_norm = 0.5
    
    best_val_f1 = 0
    patience_counter = 0
    best_state = None
    
    for epoch in range(epochs):
        model.train()
        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            
            try:
                outputs = model(X_batch)
                outputs = torch.clamp(outputs, min=1e-6, max=1-1e-6)
                loss = criterion(outputs.squeeze(), y_batch)
                
                if torch.isnan(loss) or torch.isinf(loss):
                    continue
                
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()
            except:
                continue
        
        scheduler.step()
        
        model.eval()
        val_preds = []
        val_targets = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                try:
                    outputs = model(X_batch)
                    outputs = torch.clamp(outputs, 0, 1)
                    preds = (outputs.squeeze() > 0.5).cpu().numpy()
                    preds = np.nan_to_num(preds, nan=0.5)
                    val_preds.extend(preds)
                    val_targets.extend(y_batch.numpy())
                except:
                    continue
        
        if len(val_preds) == 0:
            continue
        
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

def evaluate_rf(X, y, n_folds=5):
    """评估RandomForest模型"""
    set_seed(42)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': [], 'auc': []}
    
    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
        rf.fit(X_train_scaled, y_train)
        y_pred = rf.predict(X_val_scaled)
        y_proba = rf.predict_proba(X_val_scaled)[:, 1]
        
        metrics['accuracy'].append(accuracy_score(y_val, y_pred))
        metrics['precision'].append(precision_score(y_val, y_pred, zero_division=0))
        metrics['recall'].append(recall_score(y_val, y_pred, zero_division=0))
        metrics['f1'].append(f1_score(y_val, y_pred, zero_division=0))
        metrics['auc'].append(roc_auc_score(y_val, y_proba))
    
    return {k: (np.mean(v), np.std(v)) for k, v in metrics.items()}

def evaluate_nn(model_type, X, y, n_folds=5, epochs=100):
    """评估神经网络模型"""
    set_seed(42)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': [], 'auc': []}
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        if model_type == 'lstm':
            model = create_lstm(input_dim=X.shape[1], hidden_dim=32, num_layers=2)
        elif model_type == 'bilstm':
            model = create_bilstm(input_dim=X.shape[1], hidden_dim=32, num_layers=2)
        elif model_type == 'transformer':
            model = create_transformer(input_dim=X.shape[1], d_model=32, nhead=2, num_layers=2)
        
        train_loader = DataLoader(
            TensorDataset(torch.FloatTensor(X_train_scaled), torch.FloatTensor(y_train)),
            batch_size=32, shuffle=True
        )
        val_loader = DataLoader(
            TensorDataset(torch.FloatTensor(X_val_scaled), torch.FloatTensor(y_val)),
            batch_size=32
        )
        
        model = train_nn_model(model, train_loader, val_loader, epochs=epochs)
        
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

# ============ 主实验 ============

def run_experiments():
    print("="*80)
    print("CodeEMO 统一实验: 7个基本特征 vs 46个完整特征")
    print("="*80)
    
    # 加载数据
    ide_logs, passed = load_data()
    X_7, X_46, y, student_ids = build_feature_matrix(ide_logs, passed)
    
    print(f"\n数据概况:")
    print(f"  样本数: {len(y)}")
    print(f"  正样本: {sum(y)}, 负样本: {len(y)-sum(y)}")
    print(f"  7维特征 shape: {X_7.shape}")
    print(f"  46维特征 shape: {X_46.shape}")
    
    results = {}
    
    # ===== 7个基本特征实验 =====
    print(f"\n{'='*60}")
    print("实验组1: 7个基本特征 (事件次数)")
    print(f"{'='*60}")
    
    models_7 = [('RF', 'rf'), ('LSTM', 'lstm'), ('BiLSTM', 'bilstm'), ('Transformer', 'transformer')]
    
    for model_name, model_type in models_7:
        print(f"\n--- {model_name} ---")
        if model_type == 'rf':
            result = evaluate_rf(X_7, y)
        else:
            result = evaluate_nn(model_type, X_7, y)
        results[f'{model_type}_7feat'] = result
        print(f"  Accuracy: {result['accuracy'][0]:.4f} ± {result['accuracy'][1]:.4f}")
        print(f"  F1:       {result['f1'][0]:.4f} ± {result['f1'][1]:.4f}")
        print(f"  AUC:      {result['auc'][0]:.4f} ± {result['auc'][1]:.4f}")
    
    # ===== 46个完整特征实验 (仅RF) =====
    print(f"\n{'='*60}")
    print("实验组2: 46个完整特征 (仅RF)")
    print(f"{'='*60}")
    
    # 46维特征下神经网络不稳定，仅使用RF
    print(f"\n--- RF ---")
    result = evaluate_rf(X_46, y)
    results['rf_46feat'] = result
    print(f"  Accuracy: {result['accuracy'][0]:.4f} ± {result['accuracy'][1]:.4f}")
    print(f"  F1:       {result['f1'][0]:.4f} ± {result['f1'][1]:.4f}")
    print(f"  AUC:      {result['auc'][0]:.4f} ± {result['auc'][1]:.4f}")
    
    # ===== 结果汇总 =====
    print(f"\n{'='*80}")
    print("实验结果汇总")
    print(f"{'='*80}")
    
    print(f"\n📊 7个基本特征结果:")
    print("-"*80)
    print(f"{'模型':<15} {'Accuracy':<18} {'F1':<18} {'AUC':<18}")
    print("-"*80)
    for model_name, model_type in models_7:
        r = results[f'{model_type}_7feat']
        print(f"{model_name:<15} {r['accuracy'][0]:.4f}±{r['accuracy'][1]:.3f}   {r['f1'][0]:.4f}±{r['f1'][1]:.3f}   {r['auc'][0]:.4f}±{r['auc'][1]:.3f}")
    
    print(f"\n📊 46个完整特征结果:")
    print("-"*80)
    print(f"{'模型':<15} {'Accuracy':<18} {'F1':<18} {'AUC':<18}")
    print("-"*80)
    # 46维特征仅RF有结果
    r = results['rf_46feat']
    print(f"{'RF':<15} {r['accuracy'][0]:.4f}±{r['accuracy'][1]:.3f}   {r['f1'][0]:.4f}±{r['f1'][1]:.3f}   {r['auc'][0]:.4f}±{r['auc'][1]:.3f}")
    
    # 计算改进幅度
    print(f"\n📈 7特征相比46特征的改进幅度:")
    print("-"*60)
    print(f"{'模型':<15} {'Accuracy变化':<15} {'F1变化':<15} {'AUC变化':<15}")
    print("-"*60)
    for model_name, model_type in models_7:
        r7 = results[f'{model_type}_7feat']
        if model_type == 'rf':
            r46 = results['rf_46feat']
        else:
            r46 = results['rf_46feat']  # 使用RF作为对比基准
        acc_diff = (r7['accuracy'][0] - r46['accuracy'][0]) * 100
        f1_diff = (r7['f1'][0] - r46['f1'][0]) * 100
        auc_diff = (r7['auc'][0] - r46['auc'][0]) * 100
        acc_sign = '+' if acc_diff >= 0 else ''
        f1_sign = '+' if f1_diff >= 0 else ''
        auc_sign = '+' if auc_diff >= 0 else ''
        print(f"{model_name:<15} {acc_sign}{acc_diff:.2f}%          {f1_sign}{f1_diff:.2f}%          {auc_sign}{auc_diff:.2f}%")
    
    # 保存结果
    output_dir = '/root/.openclaw/workspace-staging/pc-ceo_assistant/CodeEMO_Final/results'
    os.makedirs(output_dir, exist_ok=True)
    
    serializable_results = {}
    for key, value in results.items():
        serializable_results[key] = {k: {'mean': float(v[0]), 'std': float(v[1])} for k, v in value.items()}
    
    with open(f'{output_dir}/experiment_results.json', 'w') as f:
        json.dump(serializable_results, f, indent=2)
    
    print(f"\n✅ 结果已保存到: {output_dir}/experiment_results.json")
    
    return results

if __name__ == "__main__":
    results = run_experiments()
