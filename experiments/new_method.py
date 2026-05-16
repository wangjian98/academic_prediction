"""
创新方法实验 - 行为风格特征 + SimpleNN

对比项目：
  - 本方法：RF/SimpleNN + 46维行为风格特征
  - 论文方法：Bayesian LSTM + 12维全局均值特征
  - 基线：LR + 论文特征, Bi-LSTM + 论文特征

实验场景：
  1. 5折交叉验证（完整数据）
  2. 低资源场景（10%, 25%, 50%数据量）
  3. 行为风格特征消融实验
  4. 不确定性量化对比
"""

import os
import sys
import json
import time
import random
import warnings
import numpy as np
import pandas as pd
from collections import defaultdict

warnings.filterwarnings('ignore')

# 设置随机种子
SEED = 42
np.random.seed(SEED)
random.seed(SEED)

# 添加项目路径
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

# 导入特征工程
from features.compute_style_features import StyleFeatureExtractor, compute_style_features


# ===================== 数据准备 =====================
def load_real_data():
    """
    加载真实IDE日志数据
    
    期望目录结构：
        data/
            IDE_logs.csv    # IDE行为日志
            passed.csv      # 学生通过标签
    
    数据格式（IDE_logs.csv）：
        student_id, problem_id, event_type, timestamp, ...
    
    数据格式（passed.csv）：
        student_id, passed (0/1)
    """
    data_dir = os.path.join(PROJECT_ROOT, "data")
    
    # 尝试加载真实数据
    ide_logs_path = os.path.join(data_dir, "IDE_logs.csv")
    passed_path = os.path.join(data_dir, "passed.csv")
    
    if os.path.exists(ide_logs_path) and os.path.exists(passed_path):
        print("加载真实数据...")
        ide_logs = pd.read_csv(ide_logs_path)
        passed = pd.read_csv(passed_path)
        
        # 合并数据
        df = ide_logs.merge(passed, on='student_id', how='inner')
        print(f"加载了 {len(df)} 条日志, {df['student_id'].nunique()} 名学生")
        return df, passed
    else:
        print("真实数据不存在，运行模拟数据实验")
        return generate_mock_data(), None


def generate_mock_data():
    """生成模拟数据用于测试"""
    print("生成模拟数据...")
    
    NUM_STUDENTS = 473
    NUM_PROBLEMS = 70
    FAIL_RATE = 0.18
    
    fail_indices = random.sample(range(NUM_STUDENTS), int(NUM_STUDENTS * FAIL_RATE))
    fail_set = set(fail_indices)
    
    EVENT_TYPES = ['focus_gained', 'focus_lost', 'text_insert', 'text_remove', 
                   'text_paste', 'run', 'submit']
    
    records = []
    for sid in range(NUM_STUDENTS):
        is_fail = sid in fail_set
        
        for pid in range(random.randint(50, NUM_PROBLEMS)):
            # 生成多种事件
            n_events = random.randint(5, 50)
            for _ in range(n_events):
                evt = random.choice(EVENT_TYPES)
                records.append({
                    'student_id': sid,
                    'problem_id': pid,
                    'event_type': evt,
                    'passed': 1 if is_fail else 0
                })
    
    return pd.DataFrame(records)


# ===================== 模型定义 =====================
class SimpleNN:
    """
    轻量级神经网络（1.5K参数）
    
    架构：
        Input(46) → Linear(46→32) → ReLU → Dropout(0.3)
                 → Linear(32→16) → ReLU → Dropout(0.3)
                 → Linear(16→2)
    
    对比Bi-LSTM（138K参数）：
        - 参数量减少99%
        - 避免小样本过拟合
    """
    
    def __init__(self, input_dim=46, hidden1=32, hidden2=16, output_dim=2, dropout=0.3):
        import torch
        import torch.nn as nn
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, output_dim)
        ).to(self.device)
        
        self._init_weights()
    
    def _init_weights(self):
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def fit(self, X, y, epochs=100, batch_size=32, lr=1e-3, verbose=False):
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
        
        X_t = torch.FloatTensor(X).to(self.device)
        y_t = torch.LongTensor(y).to(self.device)
        
        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(self.net.parameters(), lr=lr, weight_decay=1e-4)
        
        self.net.train()
        for epoch in range(epochs):
            for batch_X, batch_y in loader:
                optimizer.zero_grad()
                outputs = self.net(batch_X)
                loss = criterion(outputs, batch_y)
                loss.backward()
                optimizer.step()
            
            if verbose and (epoch + 1) % 20 == 0:
                print(f"  Epoch {epoch+1}/{epochs}, Loss: {loss.item():.4f}")
    
    def predict(self, X):
        import torch
        self.net.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X).to(self.device)
            outputs = self.net(X_t)
            _, predicted = torch.max(outputs, 1)
        return predicted.cpu().numpy()
    
    def predict_proba(self, X):
        import torch
        self.net.eval()
        with torch.no_grad():
            X_t = torch.FloatTensor(X).to(self.device)
            outputs = self.net(X_t)
            probs = torch.softmax(outputs, dim=1)
        return probs.cpu().numpy()


class EnsembleNN:
    """
    Ensemble神经网络（5个SimpleNN模型）
    
    用于不确定性量化：
        - 计算5个模型的预测分歧度（disagreement）
        - 分歧度高的样本 → 高风险
    """
    
    def __init__(self, n_models=5, input_dim=46):
        self.n_models = n_models
        self.models = [SimpleNN(input_dim) for _ in range(n_models)]
    
    def fit(self, X, y, epochs=100, batch_size=32, lr=1e-3, verbose=False):
        for i, model in enumerate(self.models):
            if verbose:
                print(f"  训练模型 {i+1}/{self.n_models}...")
            # 使用不同的随机种子
            random.seed(SEED + i)
            np.random.seed(SEED + i)
            model.fit(X, y, epochs=epochs, batch_size=batch_size, lr=lr, verbose=False)
    
    def predict(self, X):
        """多数投票预测"""
        predictions = np.array([model.predict(X) for model in self.models])
        # 多数投票
        from scipy.stats import mode
        result = mode(predictions, axis=0, keepdims=False)[0]
        return result
    
    def get_disagreement(self, X):
        """
        计算预测分歧度
        
        分歧度 = 5个模型预测概率的标准差均值
        
        Returns:
            disagreement: (n_samples,) 分歧度数组
        """
        import torch
        
        all_probs = []
        for model in self.models:
            model.net.eval()
            with torch.no_grad():
                X_t = torch.FloatTensor(X).to(model.device)
                outputs = model.net(X_t)
                probs = torch.softmax(outputs, dim=1).cpu().numpy()
                all_probs.append(probs)
        
        # (n_models, n_samples, n_classes) -> (n_samples, n_classes)
        all_probs = np.array(all_probs)
        disagreement = np.std(all_probs, axis=0).mean(axis=1)
        
        return disagreement


# ===================== 实验函数 =====================
def experiment_full_data(X, y, n_folds=5):
    """5折交叉验证实验（完整数据）"""
    from sklearn.model_selection import StratifiedKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import precision_recall_fscore_support
    
    print("\n" + "=" * 60)
    print("实验1：5折交叉验证（完整数据）")
    print("=" * 60)
    
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    
    results = {}
    
    for name, model_fn in [
        ("RF + 风格特征", lambda: RandomForestClassifier(n_estimators=100, random_state=SEED)),
        ("LR + 风格特征", lambda: LogisticRegression(max_iter=1000, random_state=SEED)),
        ("SimpleNN + 风格特征", lambda: None),  # 单独处理
    ]:
        fold_results = []
        
        for fold, (train_idx, test_idx) in enumerate(skf.split(X, y)):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]
            
            # 标准化
            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_test_s = scaler.transform(X_test)
            
            if "SimpleNN" in name:
                model = SimpleNN(input_dim=X.shape[1])
                model.fit(X_train_s, y_train, epochs=100, verbose=False)
                y_pred = model.predict(X_test_s)
            else:
                model = model_fn()
                model.fit(X_train_s, y_train)
                y_pred = model.predict(X_test_s)
            
            prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary', zero_division=0)
            acc = np.mean(y_pred == y_test)
            fold_results.append({'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1})
        
        results[name] = {
            'acc': np.mean([r['acc'] for r in fold_results]),
            'prec': np.mean([r['prec'] for r in fold_results]),
            'rec': np.mean([r['rec'] for r in fold_results]),
            'f1': np.mean([r['f1'] for r in fold_results])
        }
        print(f"{name}: Acc={results[name]['acc']:.4f}, F1={results[name]['f1']:.4f}")
    
    return results


def experiment_low_resource(X, y, ratios=[0.1, 0.25, 0.5]):
    """低资源场景实验"""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import precision_recall_fscore_support
    
    print("\n" + "=" * 60)
    print("实验2：低资源场景（数据量 vs 性能）")
    print("=" * 60)
    
    results = {}
    
    for ratio in ratios:
        print(f"\n--- 数据比例: {ratio*100:.0f}% ---")
        
        # 划分数据
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y, test_size=1-ratio, random_state=SEED, stratify=y
        )
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp, test_size=0.5, random_state=SEED, stratify=y_temp
        )
        
        # 标准化
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        
        print(f"训练集大小: {len(y_train)}, 测试集大小: {len(y_test)}")
        
        ratio_results = {}
        
        # RF + 风格特征
        rf = RandomForestClassifier(n_estimators=100, random_state=SEED)
        rf.fit(X_train_s, y_train)
        y_pred = rf.predict(X_test_s)
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary', zero_division=0)
        acc = np.mean(y_pred == y_test)
        ratio_results['RF + 风格特征'] = {'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1}
        
        # LR + 风格特征
        lr = LogisticRegression(max_iter=1000, random_state=SEED)
        lr.fit(X_train_s, y_train)
        y_pred = lr.predict(X_test_s)
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary', zero_division=0)
        acc = np.mean(y_pred == y_test)
        ratio_results['LR + 风格特征'] = {'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1}
        
        # SimpleNN + 风格特征
        nn_model = SimpleNN(input_dim=X.shape[1])
        nn_model.fit(X_train_s, y_train, epochs=100, verbose=False)
        y_pred = nn_model.predict(X_test_s)
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary', zero_division=0)
        acc = np.mean(y_pred == y_test)
        ratio_results['SimpleNN + 风格特征'] = {'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1}
        
        results[f"{int(ratio*100)}%"] = ratio_results
        
        for name, metrics in ratio_results.items():
            print(f"  {name}: Acc={metrics['acc']:.4f}, F1={metrics['f1']:.4f}")
    
    return results


def experiment_feature_ablation(X, y):
    """特征消融实验"""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import precision_recall_fscore_support
    
    print("\n" + "=" * 60)
    print("实验3：行为风格特征消融实验")
    print("=" * 60)
    
    # 46维：基础统计(28) + 轨迹(10) + 情绪(6) + 元信息(2)
    # 简化分割
    n_total = X.shape[1]
    
    # 仅基础统计（28维）
    X_basic = X[:, :28]
    # 仅风格特征（轨迹+情绪 = 16维）
    X_style = X[:, 28:44]
    # 全部特征（46维）
    X_full = X
    
    configs = [
        ("仅基础特征(28维)", X_basic),
        ("仅风格特征(16维)", X_style),
        ("全部特征(46维)", X_full),
    ]
    
    results = {}
    
    for name, X_feat in configs:
        X_train, X_test, y_train, y_test = train_test_split(
            X_feat, y, test_size=0.3, random_state=SEED, stratify=y
        )
        
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)
        
        rf = RandomForestClassifier(n_estimators=100, random_state=SEED)
        rf.fit(X_train_s, y_train)
        y_pred = rf.predict(X_test_s)
        
        prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary', zero_division=0)
        acc = np.mean(y_pred == y_test)
        
        results[name] = {'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1}
        print(f"{name}: Acc={acc:.4f}, F1={f1:.4f}")
    
    return results


def experiment_uncertainty(X, y):
    """不确定性量化实验"""
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import precision_recall_fscore_support
    
    print("\n" + "=" * 60)
    print("实验4：Ensemble Disagreement 不确定性量化")
    print("=" * 60)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=SEED, stratify=y
    )
    
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    
    # 训练Ensemble
    ensemble = EnsembleNN(n_models=5, input_dim=X.shape[1])
    ensemble.fit(X_train_s, y_train, epochs=100, verbose=False)
    
    # 获取分歧度
    disagreement = ensemble.get_disagreement(X_test_s)
    
    # 分成三个等级
    low_threshold = np.percentile(disagreement, 33)
    high_threshold = np.percentile(disagreement, 67)
    
    low_mask = disagreement <= low_threshold
    mid_mask = (disagreement > low_threshold) & (disagreement <= high_threshold)
    high_mask = disagreement > high_threshold
    
    # 计算每个等级的一致率
    y_pred = ensemble.predict(X_test_s)
    
    results = {
        '低不确定性': {
            '占比': np.mean(low_mask),
            '一致率': np.mean(y_pred[low_mask] == y_test[low_mask]) if low_mask.sum() > 0 else 0
        },
        '中不确定性': {
            '占比': np.mean(mid_mask),
            '一致率': np.mean(y_pred[mid_mask] == y_test[mid_mask]) if mid_mask.sum() > 0 else 0
        },
        '高不确定性': {
            '占比': np.mean(high_mask),
            '一致率': np.mean(y_pred[high_mask] == y_test[high_mask]) if high_mask.sum() > 0 else 0
        }
    }
    
    for level, metrics in results.items():
        print(f"{level}: 占比={metrics['占比']:.1%}, 一致率={metrics['一致率']:.1%}")
    
    return results


# ===================== 主函数 =====================
def main():
    print("=" * 60)
    print("创新方法实验 - 行为风格特征工程")
    print("=" * 60)
    
    # 加载数据
    df, passed_df = load_real_data()
    
    # 提取特征
    print("\n提取行为风格特征（46维）...")
    extractor = StyleFeatureExtractor()
    X, student_ids = extractor.extract(df)
    
    # 获取标签
    if passed_df is not None:
        label_map = dict(zip(passed_df['student_id'], passed_df['passed']))
        y = np.array([label_map.get(sid, 0) for sid in student_ids])
    else:
        y = df.groupby('student_id')['passed'].first().values
    
    print(f"特征矩阵: {X.shape}, 标签分布: {np.bincount(y)}")
    
    # 运行实验
    results = {}
    
    # 实验1：5折交叉验证
    results['full_data'] = experiment_full_data(X, y, n_folds=5)
    
    # 实验2：低资源场景
    results['low_resource'] = experiment_low_resource(X, ratios=[0.1, 0.25, 0.5])
    
    # 实验3：特征消融
    results['feature_ablation'] = experiment_feature_ablation(X, y)
    
    # 实验4：不确定性量化
    results['uncertainty'] = experiment_uncertainty(X, y)
    
    # 保存结果
    output_path = os.path.join(PROJECT_ROOT, "results", "innovation_experiment_results.json")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    def make_serializable(obj):
        if isinstance(obj, dict):
            return {k: make_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [make_serializable(v) for v in obj]
        elif isinstance(obj, (int, float)):
            return float(obj) if isinstance(obj, float) else obj
        else:
            return str(obj)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(make_serializable(results), f, ensure_ascii=False, indent=2)
    
    print(f"\n结果已保存到: {output_path}")
    
    return results


if __name__ == "__main__":
    results = main()