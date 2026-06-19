"""
7个基本特征 vs 46个完整特征 - RF模型对比实验
CS1数据集 - 100%数据量 - 473名学生

7个基本特征: 7种事件类型的出现次数
"""
import sys
import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import warnings
warnings.filterwarnings('ignore')

def set_seed(seed=42):
    np.random.seed(seed)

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
    event_types = ['text_insert', 'text_remove', 'text_paste', 
                   'focus_gained', 'focus_lost', 'run', 'submit']
    counts = []
    for et in event_types:
        count = len(student_df[student_df['eventType'] == et])
        counts.append(count)
    return counts

def extract_46features(student_df):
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
    'text_insert_count', 'text_remove_count', 'text_paste_count',
    'focus_gained_count', 'focus_lost_count', 'run_count', 'submit_count'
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

def evaluate_rf(X, y, n_folds=5):
    set_seed(42)
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    
    metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': [], 'auc': []}
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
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

def get_feature_importance(X, y, feature_names):
    rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
    rf.fit(X, y)
    importances = rf.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    print("\n📊 前10个最重要特征:")
    top10 = []
    for i in range(min(10, len(feature_names))):
        idx = indices[i]
        top10.append({
            'rank': i + 1,
            'name': feature_names[idx],
            'importance': float(importances[idx])
        })
        print(f"{i+1:2d}. {feature_names[idx]:<30} | 重要性: {importances[idx]:.4f}")
    
    return top10

def main():
    print("="*70)
    print("7个基本特征 vs 46个完整特征 - RF模型对比实验")
    print("7个基本特征 = 7种事件类型的出现次数")
    print("="*70)
    
    ide_logs, passed = load_data()
    X_7, X_46, y, student_ids = build_feature_matrix(ide_logs, passed)
    
    print(f"\n数据概况:")
    print(f"  样本数: {len(y)}")
    print(f"  正样本: {sum(y)}, 负样本: {len(y)-sum(y)}")
    print(f"  7维特征 shape: {X_7.shape}")
    print(f"  46维特征 shape: {X_46.shape}")
    
    # 7维特征实验
    print("\n" + "="*60)
    print("实验组1: 7个基本特征（事件次数）")
    print("="*60)
    results_7 = evaluate_rf(X_7, y)
    print(f"Accuracy:  {results_7['accuracy'][0]:.4f} ± {results_7['accuracy'][1]:.4f}")
    print(f"Precision: {results_7['precision'][0]:.4f} ± {results_7['precision'][1]:.4f}")
    print(f"Recall:    {results_7['recall'][0]:.4f} ± {results_7['recall'][1]:.4f}")
    print(f"F1:        {results_7['f1'][0]:.4f} ± {results_7['f1'][1]:.4f}")
    print(f"AUC:       {results_7['auc'][0]:.4f} ± {results_7['auc'][1]:.4f}")
    
    # 46维特征实验
    print("\n" + "="*60)
    print("实验组2: 46个完整特征")
    print("="*60)
    results_46 = evaluate_rf(X_46, y)
    print(f"Accuracy:  {results_46['accuracy'][0]:.4f} ± {results_46['accuracy'][1]:.4f}")
    print(f"Precision: {results_46['precision'][0]:.4f} ± {results_46['precision'][1]:.4f}")
    print(f"Recall:    {results_46['recall'][0]:.4f} ± {results_46['recall'][1]:.4f}")
    print(f"F1:        {results_46['f1'][0]:.4f} ± {results_46['f1'][1]:.4f}")
    print(f"AUC:       {results_46['auc'][0]:.4f} ± {results_46['auc'][1]:.4f}")
    
    # 特征重要性分析
    print("\n" + "="*60)
    print("7维特征组的重要性分析")
    print("="*60)
    top10_7 = get_feature_importance(X_7, y, FEATURE_NAMES_7)
    
    print("\n" + "="*60)
    print("46维特征组的重要性分析")
    print("="*60)
    top10_46 = get_feature_importance(X_46, y, FEATURE_NAMES_46)
    
    # 结果对比
    print("\n" + "="*70)
    print("结果对比汇总")
    print("="*70)
    print(f"\n{'指标':<12} {'7基本特征':<18} {'46完整特征':<18} {'差异':<12}")
    print("-"*60)
    print(f"{'Accuracy':<12} {results_7['accuracy'][0]:.4f} ± {results_7['accuracy'][1]:.3f}   "
          f"{results_46['accuracy'][0]:.4f} ± {results_46['accuracy'][1]:.3f}   "
          f"{(results_46['accuracy'][0]-results_7['accuracy'][0])*100:+.2f}%")
    print(f"{'Precision':<12} {results_7['precision'][0]:.4f} ± {results_7['precision'][1]:.3f}   "
          f"{results_46['precision'][0]:.4f} ± {results_46['precision'][1]:.3f}   "
          f"{(results_46['precision'][0]-results_7['precision'][0])*100:+.2f}%")
    print(f"{'Recall':<12} {results_7['recall'][0]:.4f} ± {results_7['recall'][1]:.3f}   "
          f"{results_46['recall'][0]:.4f} ± {results_46['recall'][1]:.3f}   "
          f"{(results_46['recall'][0]-results_7['recall'][0])*100:+.2f}%")
    print(f"{'F1':<12} {results_7['f1'][0]:.4f} ± {results_7['f1'][1]:.3f}   "
          f"{results_46['f1'][0]:.4f} ± {results_46['f1'][1]:.3f}   "
          f"{(results_46['f1'][0]-results_7['f1'][0])*100:+.2f}%")
    print(f"{'AUC':<12} {results_7['auc'][0]:.4f} ± {results_7['auc'][1]:.3f}   "
          f"{results_46['auc'][0]:.4f} ± {results_46['auc'][1]:.3f}   "
          f"{(results_46['auc'][0]-results_7['auc'][0])*100:+.2f}%")
    
    # 保存结果
    output_dir = '/root/.openclaw/workspace-staging/pc-ceo_assistant/CodeEMO_Organized/results'
    os.makedirs(output_dir, exist_ok=True)
    
    results_summary = {
        '7_basic': {k: {'mean': v[0], 'std': v[1]} for k, v in results_7.items()},
        '46_full': {k: {'mean': v[0], 'std': v[1]} for k, v in results_46.items()},
        'top10_7': top10_7,
        'top10_46': top10_46,
        'improvement': {
            'accuracy': (results_46['accuracy'][0]-results_7['accuracy'][0])*100,
            'precision': (results_46['precision'][0]-results_7['precision'][0])*100,
            'recall': (results_46['recall'][0]-results_7['recall'][0])*100,
            'f1': (results_46['f1'][0]-results_7['f1'][0])*100,
            'auc': (results_46['auc'][0]-results_7['auc'][0])*100,
        }
    }
    
    with open(f'{output_dir}/rf_comparison_results.json', 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    print(f"\n✅ 结果已保存到: {output_dir}/rf_comparison_results.json")
    
    return results_summary

if __name__ == "__main__":
    main()
