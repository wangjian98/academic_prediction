"""
正确的7个基本特征消融实验
CS1数据集 - 100%数据量 - 473名学生

7个基本特征定义：7种事件类型的**出现次数**（不是时间戳统计！）
- text_insert_count
- text_remove_count  
- text_paste_count
- focus_gained_count
- focus_lost_count
- run_count
- submit_count
"""
import sys
import os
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

def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)

def load_data():
    """加载数据"""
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

def compute_cv(values):
    if len(values) == 0 or np.mean(values) == 0:
        return 0.0
    return np.std(values) / (np.mean(values) + 1e-10)

def compute_behavior_trajectory(event_times, event_types):
    """计算行为轨迹特征（10维）"""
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
    """计算情绪复合特征（6维）"""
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
    提取7个基本特征：7种事件类型的出现次数
    """
    event_types = ['text_insert', 'text_remove', 'text_paste', 
                   'focus_gained', 'focus_lost', 'run', 'submit']
    
    counts = []
    for et in event_types:
        count = len(student_df[student_df['eventType'] == et])
        counts.append(count)
    
    return counts  # 7维

def extract_full_46_features(student_df):
    """
    提取完整46维特征（原始方法）
    """
    features = []
    event_types = ['text_insert', 'text_remove', 'text_paste', 
                   'focus_gained', 'focus_lost', 'run', 'submit']
    
    # 1. 事件基础统计（28维 = 7事件 × 4统计量）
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
    
    # 2. 行为轨迹（10维）
    all_times = student_df['timestamp']
    all_times_numeric = (all_times - all_times.min()).dt.total_seconds().values
    trajectory = compute_behavior_trajectory(all_times_numeric, student_df['eventType'].values)
    features.extend(trajectory)
    
    # 3. 情绪复合特征（6维）
    emotion = compute_emotion_features(student_df)
    features.extend(emotion)
    
    # 4. 元信息（2维）
    features.append(student_df['exercise'].nunique())
    features.append(len(student_df))
    
    return features  # 46维

# 46维特征的完整名称
FEATURE_NAMES_46 = [
    # 事件基础统计 (28维)
    'text_insert_mean', 'text_insert_std', 'text_insert_cv', 'text_insert_entropy',
    'text_remove_mean', 'text_remove_std', 'text_remove_cv', 'text_remove_entropy',
    'text_paste_mean', 'text_paste_std', 'text_paste_cv', 'text_paste_entropy',
    'focus_gained_mean', 'focus_gained_std', 'focus_gained_cv', 'focus_gained_entropy',
    'focus_lost_mean', 'focus_lost_std', 'focus_lost_cv', 'focus_lost_entropy',
    'run_mean', 'run_std', 'run_cv', 'run_entropy',
    'submit_mean', 'submit_std', 'submit_cv', 'submit_entropy',
    # 行为轨迹 (10维)
    'traj_interval_slope', 'traj_interval_cv', 'traj_time_slope',
    'traj_interval_mean', 'traj_interval_std', 'traj_interval_min', 'traj_interval_max',
    'traj_duration_ratio', 'traj_interval_median', 'traj_interval_iqr', 'traj_interval_ratio',
    # 情绪复合 (6维)
    'emotion_edit_ratio_mean', 'emotion_edit_ratio_std',
    'emotion_delete_ratio_mean', 'emotion_delete_ratio_std',
    'emotion_focus_ratio_mean', 'emotion_focus_ratio_std',
    # 元信息 (2维)
    'meta_exercise_count', 'meta_total_events'
]

# 7个基本特征的名称
FEATURE_NAMES_7 = [
    'text_insert_count',
    'text_remove_count',
    'text_paste_count',
    'focus_gained_count',
    'focus_lost_count',
    'run_count',
    'submit_count'
]

def build_feature_matrix(ide_logs, passed):
    """构建特征矩阵"""
    print("Building feature matrix...")
    ide_logs['timestamp'] = pd.to_datetime(ide_logs['timestamp'])
    data = ide_logs.merge(passed, left_on='student', right_on='student')
    
    # 7维基本特征
    basic_7_list = []
    # 46维完整特征
    full_46_list = []
    labels = []
    student_ids = []
    
    for student_id, group in data.groupby('student'):
        # 7个基本特征：事件次数
        basic_7 = extract_7basic_features(group)
        basic_7_list.append(basic_7)
        
        # 46维完整特征
        full_46 = extract_full_46_features(group)
        full_46_list.append(full_46)
        
        labels.append(1 if group['passed'].iloc[0] == True or group['passed'].iloc[0] == 'True' else 0)
        student_ids.append(student_id)
    
    X_7 = np.array(basic_7_list)
    X_46 = np.array(full_46_list)
    y = np.array(labels)
    
    print(f"7维基本特征 shape: {X_7.shape}")
    print(f"46维完整特征 shape: {X_46.shape}")
    print(f"Positive: {sum(labels)}, Negative: {len(labels) - sum(labels)}")
    
    return X_7, X_46, y, student_ids

def evaluate_with_rf(X, y, n_folds=5):
    """使用随机森林评估特征集"""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': [], 'auc': []}
    
    for train_idx, val_idx in skf.split(X, y):
        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]
        
        rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
        rf.fit(X_train, y_train)
        y_pred = rf.predict(X_val)
        y_proba = rf.predict_proba(X_val)[:, 1]
        
        metrics['accuracy'].append(accuracy_score(y_val, y_pred))
        metrics['precision'].append(precision_score(y_val, y_pred, zero_division=0))
        metrics['recall'].append(recall_score(y_val, y_pred, zero_division=0))
        metrics['f1'].append(f1_score(y_val, y_pred, zero_division=0))
        metrics['auc'].append(roc_auc_score(y_val, y_proba))
    
    return {k: (np.mean(v), np.std(v)) for k, v in metrics.items()}

def compute_feature_importance(X_46, y, feature_names):
    """计算46维特征的重要性"""
    print("\n" + "="*60)
    print("特征重要性分析 (RandomForest)")
    print("="*60)
    
    rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
    rf.fit(X_46, y)
    
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("\n📊 前10个最重要特征:")
    print("-"*50)
    
    top10 = []
    for i in range(10):
        idx = indices[i]
        top10.append({
            'rank': i + 1,
            'name': feature_names[idx],
            'importance': importances[idx]
        })
        print(f"{i+1:2d}. {feature_names[idx]:<30} | 重要性: {importances[idx]:.4f}")
    
    return top10, rf.feature_importances_

def main():
    print("="*70)
    print("正确7基本特征消融实验")
    print("7个基本特征 = 7种事件类型的出现次数")
    print("="*70)
    
    # 加载数据
    ide_logs, passed = load_data()
    X_7, X_46, y, student_ids = build_feature_matrix(ide_logs, passed)
    
    # 评估7维基本特征
    print("\n" + "="*60)
    print("实验组1: 7个基本特征（事件次数）")
    print("="*60)
    results_7 = evaluate_with_rf(X_7, y)
    print(f"Accuracy: {results_7['accuracy'][0]:.4f} ± {results_7['accuracy'][1]:.4f}")
    print(f"F1:       {results_7['f1'][0]:.4f} ± {results_7['f1'][1]:.4f}")
    print(f"AUC:      {results_7['auc'][0]:.4f} ± {results_7['auc'][1]:.4f}")
    
    # 评估46维完整特征
    print("\n" + "="*60)
    print("实验组2: 46维完整特征")
    print("="*60)
    results_46 = evaluate_with_rf(X_46, y)
    print(f"Accuracy: {results_46['accuracy'][0]:.4f} ± {results_46['accuracy'][1]:.4f}")
    print(f"F1:       {results_46['f1'][0]:.4f} ± {results_46['f1'][1]:.4f}")
    print(f"AUC:      {results_46['auc'][0]:.4f} ± {results_46['auc'][1]:.4f}")
    
    # 计算46维特征重要性
    top10, all_importances = compute_feature_importance(X_46, y, FEATURE_NAMES_46)
    
    # 打印7维特征的平均重要性
    print("\n" + "="*60)
    print("7维基本特征重要性分析")
    print("="*60)
    
    # 找出7个基本特征对应的46维特征中的位置
    basic_feature_indices = []
    for name in FEATURE_NAMES_7:
        # 7个基本特征是次数，对应的是meta_total_events相关的
        # 或者说，7个基本特征本身在46维中没有直接对应
        pass
    
    # 计算7个基本特征各自的平均值
    print("\n7个基本特征（事件次数）统计:")
    for i, name in enumerate(FEATURE_NAMES_7):
        print(f"  {name}: mean={X_7[:, i].mean():.1f}, std={X_7[:, i].std():.1f}")
    
    # 对比实验结果
    print("\n" + "="*60)
    print("实验结果对比")
    print("="*60)
    print(f"\n{'指标':<12} {'7基本特征':<18} {'46完整特征':<18} {'改进':<10}")
    print("-"*60)
    print(f"{'Accuracy':<12} {results_7['accuracy'][0]:.4f} ± {results_7['accuracy'][1]:.4f}   "
          f"{results_46['accuracy'][0]:.4f} ± {results_46['accuracy'][1]:.4f}   "
          f"+{(results_46['accuracy'][0]-results_7['accuracy'][0])*100:.2f}%")
    print(f"{'F1':<12} {results_7['f1'][0]:.4f} ± {results_7['f1'][1]:.4f}   "
          f"{results_46['f1'][0]:.4f} ± {results_46['f1'][1]:.4f}   "
          f"+{(results_46['f1'][0]-results_7['f1'][0])*100:.2f}%")
    print(f"{'AUC':<12} {results_7['auc'][0]:.4f} ± {results_7['auc'][1]:.4f}   "
          f"{results_46['auc'][0]:.4f} ± {results_46['auc'][1]:.4f}   "
          f"+{(results_46['auc'][0]-results_7['auc'][0])*100:.2f}%")
    
    # 保存结果
    output_dir = '/root/.openclaw/workspace-staging/pc-ceo_assistant/CodeEMO_Organized/results'
    os.makedirs(output_dir, exist_ok=True)
    
    results_summary = {
        '7_basic': {
            'features': FEATURE_NAMES_7,
            'results': {k: {'mean': v[0], 'std': v[1]} for k, v in results_7.items()}
        },
        '46_full': {
            'features': FEATURE_NAMES_46,
            'results': {k: {'mean': v[0], 'std': v[1]} for k, v in results_46.items()}
        },
        'top10_importance': top10,
        'improvement': {
            'accuracy_improvement': (results_46['accuracy'][0] - results_7['accuracy'][0]) * 100,
            'f1_improvement': (results_46['f1'][0] - results_7['f1'][0]) * 100,
            'auc_improvement': (results_46['auc'][0] - results_7['auc'][0]) * 100
        }
    }
    
    with open(f'{output_dir}/correct_ablation_results.json', 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    print(f"\n✅ 结果已保存到: {output_dir}/correct_ablation_results.json")
    
    return results_summary

if __name__ == "__main__":
    results = main()
