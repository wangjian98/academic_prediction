"""
7个基本特征 vs 46个完整特征 - 各模型对比实验
CS1数据集 - 100%数据量 - 473名学生

7个基本特征: 7种事件类型是否出现（0/1）
- text_insert: 是否有过文本插入
- text_remove: 是否有过文本删除
- text_paste: 是否有过粘贴
- focus_gained: 是否获得过焦点
- focus_lost: 是否失去过焦点
- run: 是否运行过代码
- submit: 是否提交过代码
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
from models.mamba_model import create_mamba
from models.transformer_model import create_transformer

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)

def load_data():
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
    """
    7个基本特征: 7种事件类型的次数
    """
    event_types = ['text_insert', 'text_remove', 'text_paste', 
                   'focus_gained', 'focus_lost', 'run', 'submit']
    features = []
    for et in event_types:
        # 该事件类型出现的次数
        count = len(student_df[student_df['eventType'] == et])
        features.append(count)
    return features  # 7维

def extract_46features(student_df):
    """提取完整46维特征"""
    features = []
    event_types = ['text_insert', 'text_remove', 'text_paste', 
                   'focus_gained', 'focus_lost', 'run', 'submit']
    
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
    
    all_times = student_df['timestamp']
    all_times_numeric = (all_times - all_times.min()).dt.total_seconds().values
    trajectory = compute_behavior_trajectory(all_times_numeric, student_df['eventType'].values)
    features.extend(trajectory)
    
    emotion = compute_emotion_features(student_df)
    features.extend(emotion)
    
    features.append(student_df['exercise'].nunique())
    features.append(len(student_df))
    
    return features

FEATURE_NAMES_7 = [
    'text_insert', 'text_remove', 'text_paste',
    'focus_gained', 'focus_lost', 'run', 'submit'
]

FEATURE_NAMES_46 = [
    'text_insert_mean', 'text_insert_std', 'text_insert_cv', 'text_insert_entropy',
    'text_remove_mean', 'text_remove_std', 'text_remove_cv', 'text_remove_entropy',
    'text_paste_mean', 'text_paste_std', 'text_paste_cv', 'text_paste_entropy',
    'focus_gained_mean', 'focus_gained_std', 'focus_gained_cv', 'focus_gained_entropy',
    'focus_lost_mean', 'focus_lost_std', 'focus_lost_cv', 'focus_lost_entropy',
    'run_mean', 'run_std', 'run_cv', 'run_entropy',
    'submit_mean', 'submit_std', 'submit_cv', 'submit_entropy',
    'traj_interval_slope', 'traj_interval_cv', 'traj_time_slope',
    'traj_interval_mean', 'traj_interval_std', 'traj_interval_min', 'traj_interval_max',
    'traj_duration_ratio', 'traj_interval_median', 'traj_interval_iqr', 'traj_interval_ratio',
    'emotion_edit_ratio_mean', 'emotion_edit_ratio_std',
    'emotion_delete_ratio_mean', 'emotion_delete_ratio_std',
    'emotion_focus_ratio_mean', 'emotion_focus_ratio_std',
    'meta_exercise_count', 'meta_total_events'
]

def build_feature_matrix(ide_logs, passed):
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

def train_nn_model(model, train_loader, val_loader, epochs=100, patience=15):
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
    set_seed(42)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': [], 'auc': []}
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        
        if model_type == 'rf':
            model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_val_scaled)
            y_proba = model.predict_proba(X_val_scaled)[:, 1]
        else:
            if model_type == 'lstm':
                model = create_lstm(input_dim=X.shape[1], hidden_dim=32, num_layers=2)
            elif model_type == 'bilstm':
                model = create_bilstm(input_dim=X.shape[1], hidden_dim=32, num_layers=2)
            elif model_type == 'mamba':
                model = create_mamba(input_dim=X.shape[1], d_model=32, n_layers=3, d_state=8)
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
                y_pred = (outputs.squeeze() > 0.5).cpu().numpy()
                y_pred = np.nan_to_num(y_pred, nan=0.5)
                y_proba = outputs.squeeze().cpu().numpy()
        
        metrics['accuracy'].append(accuracy_score(y_val, y_pred))
        metrics['precision'].append(precision_score(y_val, y_pred, zero_division=0))
        metrics['recall'].append(recall_score(y_val, y_pred, zero_division=0))
        metrics['f1'].append(f1_score(y_val, y_pred, zero_division=0))
        metrics['auc'].append(roc_auc_score(y_val, y_proba))
    
    return {k: (np.mean(v), np.std(v)) for k, v in metrics.items()}

def run_all_experiments():
    print("="*70)
    print("7个基本特征 vs 46个完整特征 - 各模型对比实验")
    print("7个基本特征 = 7种事件类型是否出现（0/1）")
    print("="*70)
    
    ide_logs, passed = load_data()
    X_7, X_46, y, student_ids = build_feature_matrix(ide_logs, passed)
    
    print(f"\n数据概况:")
    print(f"  样本数: {len(y)}")
    print(f"  正样本: {sum(y)}, 负样本: {len(y)-sum(y)}")
    print(f"  7维特征 shape: {X_7.shape}")
    print(f"  46维特征 shape: {X_46.shape}")
    
    # 查看7维特征的分布
    print(f"\n7维特征分布（每个特征有多少学生有过该事件）:")
    for i, name in enumerate(FEATURE_NAMES_7):
        count = X_7[:, i].sum()
        print(f"  {name}: {count}/{len(y)} ({count/len(y)*100:.1f}%)")
    
    model_types = ['rf']
    results = {}
    
    for model_type in model_types:
        print(f"\n{'='*60}")
        print(f"模型: {model_type.upper()}")
        print(f"{'='*60}")
        
        print(f"\n--- 7个基本特征 ---")
        results[f'{model_type}_7feat'] = evaluate_model(model_type, X_7, y)
        r = results[f'{model_type}_7feat']
        print(f"  Accuracy: {r['accuracy'][0]:.4f} ± {r['accuracy'][1]:.4f}")
        print(f"  F1:       {r['f1'][0]:.4f} ± {r['f1'][1]:.4f}")
        print(f"  AUC:      {r['auc'][0]:.4f} ± {r['auc'][1]:.4f}")
        
        print(f"\n--- 46个完整特征 ---")
        results[f'{model_type}_46feat'] = evaluate_model(model_type, X_46, y)
        r = results[f'{model_type}_46feat']
        print(f"  Accuracy: {r['accuracy'][0]:.4f} ± {r['accuracy'][1]:.4f}")
        print(f"  F1:       {r['f1'][0]:.4f} ± {r['f1'][1]:.4f}")
        print(f"  AUC:      {r['auc'][0]:.4f} ± {r['auc'][1]:.4f}")
    
    # 汇总表格
    print("\n" + "="*70)
    print("实验结果汇总")
    print("="*70)
    
    print("\n📊 完整对比表")
    print("-"*90)
    print(f"{'模型':<12} {'特征':<8} {'Accuracy':<18} {'F1':<18} {'AUC':<18}")
    print("-"*90)
    
    for model_type in model_types:
        r7 = results[f'{model_type}_7feat']
        r46 = results[f'{model_type}_46feat']
        
        print(f"{model_type.upper():<12} {'7特征':<8} "
              f"{r7['accuracy'][0]:.4f}±{r7['accuracy'][1]:.3f}   "
              f"{r7['f1'][0]:.4f}±{r7['f1'][1]:.3f}   "
              f"{r7['auc'][0]:.4f}±{r7['auc'][1]:.3f}")
        print(f"{'':<12} {'46特征':<8} "
              f"{r46['accuracy'][0]:.4f}±{r46['accuracy'][1]:.3f}   "
              f"{r46['f1'][0]:.4f}±{r46['f1'][1]:.3f}   "
              f"{r46['auc'][0]:.4f}±{r46['auc'][1]:.3f}")
        print()
    
    # 计算改进幅度
    print("\n📈 46特征相比7特征的改进幅度")
    print("-"*60)
    print(f"{'模型':<12} {'Accuracy变化':<15} {'F1变化':<15} {'AUC变化':<15}")
    print("-"*60)
    
    for model_type in model_types:
        r7 = results[f'{model_type}_7feat']
        r46 = results[f'{model_type}_46feat']
        
        acc_diff = (r46['accuracy'][0] - r7['accuracy'][0]) * 100
        f1_diff = (r46['f1'][0] - r7['f1'][0]) * 100
        auc_diff = (r46['auc'][0] - r7['auc'][0]) * 100
        
        acc_sign = '+' if acc_diff >= 0 else ''
        f1_sign = '+' if f1_diff >= 0 else ''
        auc_sign = '+' if auc_diff >= 0 else ''
        
        print(f"{model_type.upper():<12} {acc_sign}{acc_diff:.2f}%           {f1_sign}{f1_diff:.2f}%           {auc_sign}{auc_diff:.2f}%")
    
    # 保存结果
    output_dir = '/root/.openclaw/workspace-staging/pc-ceo_assistant/CodeEMO_Organized/results'
    os.makedirs(output_dir, exist_ok=True)
    
    serializable_results = {}
    for key, value in results.items():
        serializable_results[key] = {k: {'mean': v[0], 'std': v[1]} for k, v in value.items()}
    
    with open(f'{output_dir}/final_7feat_comparison.json', 'w') as f:
        json.dump(serializable_results, f, indent=2)
    
    print(f"\n✅ 结果已保存到: {output_dir}/final_7feat_comparison.json")
    
    return results

if __name__ == "__main__":
    results = run_all_experiments()
