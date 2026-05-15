"""
行为风格特征工程 - 46维行为风格特征提取器

核心创新：从IDE行为日志中提取学生"行为风格"特征，替代论文的12维全局均值特征。

46维特征构成：
  - 事件基础统计（28维）：mean, std, CV, entropy（每事件类型7个统计量 × 4种事件）
  - 行为轨迹（10维）：improvement, consistency, burst_ratio, trajectory_entropy等
  - 情绪复合特征（6维）：edit_ratio_mean/std, delete_ratio_mean/std, focus_ratio等
  - 元信息（2维）：n_exercises, total_events
"""

import numpy as np
import pandas as pd
from scipy.stats import entropy
from collections import defaultdict


class StyleFeatureExtractor:
    """
    行为风格特征提取器
    
    输入: IDE行为日志DataFrame，格式：
        student_id, problem_id, event_type, timestamp, ...
    
    输出: (n_students, 46) 行为风格特征矩阵
    """
    
    # 7种事件类型
    EVENT_TYPES = ['focus_gained', 'focus_lost', 'text_insert', 'text_remove', 
                   'text_paste', 'run', 'submit']
    
    # 主要事件类型（用于详细统计）
    MAIN_EVENTS = ['text_insert', 'text_remove', 'run', 'submit']
    
    def __init__(self):
        self.feature_names = []
        self._build_feature_names()
    
    def _build_feature_names(self):
        """构建46维特征名称"""
        names = []
        # 事件基础统计（4种事件 × 7统计量 = 28维）
        for evt in self.MAIN_EVENTS:
            names.extend([
                f'{evt}_mean', f'{evt}_std', f'{evt}_cv', 
                f'{evt}_entropy', f'{evt}_min', f'{evt}_max', f'{evt}_range'
            ])
        # 行为轨迹（10维）
        names.extend([
            'edit_improvement', 'edit_consistency', 'burst_ratio',
            'trajectory_entropy', 'focus_stability', 'run_efficiency',
            'deadline_urgency', 'submit_timing', 'pause_pattern', 'session_rhythm'
        ])
        # 情绪复合特征（6维）
        names.extend([
            'edit_ratio_mean', 'edit_ratio_std', 'delete_ratio_mean',
            'delete_ratio_std', 'focus_ratio_mean', 'run_submit_ratio'
        ])
        # 元信息（2维）
        names.extend(['n_exercises', 'total_events'])
        self.feature_names = names
    
    def extract(self, df):
        """
        从IDE日志提取行为风格特征
        
        Args:
            df: DataFrame with columns [student_id, problem_id, event_type, ...]
        
        Returns:
            features: (n_students, 46) numpy array
            student_ids: list of student_ids
        """
        # 按学生聚合
        student_groups = df.groupby('student_id')
        
        results = []
        student_ids = []
        
        for sid, group in student_groups:
            features = self._extract_student_features(group)
            results.append(features)
            student_ids.append(sid)
        
        return np.array(results), student_ids
    
    def _extract_student_features(self, group):
        """提取单个学生的46维特征"""
        features = []
        
        # ========== 1. 事件基础统计（28维）==========
        # 按problem_id聚合每种事件的数量
        event_counts_by_prob = self._aggregate_events_by_problem(group)
        
        for evt in self.MAIN_EVENTS:
            evt_counts = [prob_data.get(evt, 0) for prob_data in event_counts_by_prob]
            features.extend(self._compute_event_stats(evt_counts))
        
        # ========== 2. 行为轨迹（10维）==========
        features.extend(self._compute_trajectory_features(event_counts_by_prob))
        
        # ========== 3. 情绪复合特征（6维）==========
        features.extend(self._compute_emotion_features(event_counts_by_prob))
        
        # ========== 4. 元信息（2维）==========
        n_exercises = len(event_counts_by_prob)
        total_events = sum(sum(d.values()) for d in event_counts_by_prob)
        features.append(n_exercises)
        features.append(total_events)
        
        return features
    
    def _aggregate_events_by_problem(self, group):
        """按problem聚合每种事件的数量"""
        result = {}
        for _, row in group.iterrows():
            pid = row.get('problem_id', 0)
            evt = row.get('event_type', '')
            if pid not in result:
                result[pid] = {et: 0 for et in self.EVENT_TYPES}
            if evt in self.EVENT_TYPES:
                result[pid][evt] += 1
        return list(result.values())
    
    def _compute_event_stats(self, counts):
        """
        计算单个事件的7个统计量
        mean, std, cv, entropy, min, max, range
        """
        counts = np.array(counts) if len(counts) > 0 else np.array([0])
        
        mean_val = np.mean(counts)
        std_val = np.std(counts)
        cv = std_val / max(mean_val, 1e-8)  # 变异系数
        
        # 熵（事件分布的不确定性）
        probs = counts / max(sum(counts), 1e-8)
        ent = entropy(probs + 1e-8)
        
        min_val = np.min(counts)
        max_val = np.max(counts)
        range_val = max_val - min_val
        
        return [mean_val, std_val, cv, ent, min_val, max_val, range_val]
    
    def _compute_trajectory_features(self, event_counts_by_prob):
        """
        计算10维行为轨迹特征
        
        1. edit_improvement: first-half vs second-half 编辑能力提升
        2. edit_consistency: 编辑行为的一致性（CV的倒数）
        3. burst_ratio: 爆发性行为比例（std/mean）
        4. trajectory_entropy: 轨迹的熵（题目间变化的随机性）
        5. focus_stability: 注意力稳定性（focus_ratio的CV）
        6. run_efficiency: 运行效率（run/submit比例）
        7. deadline_urgency: 截止时间紧迫度
        8. submit_timing: 提交时机特征
        9. pause_pattern: 暂停模式（focus_lost间隔）
        10. session_rhythm: 会话节奏
        """
        n = len(event_counts_by_prob)
        if n == 0:
            return [0] * 10
        
        # 编辑数据
        edit_counts = [d.get('text_insert', 0) + d.get('text_remove', 0) 
                       for d in event_counts_by_prob]
        first_half = edit_counts[:n//2]
        second_half = edit_counts[n//2:]
        
        edit_improvement = (np.mean(second_half) - np.mean(first_half)) / max(np.mean(first_half), 1e-8)
        edit_consistency = 1 / (1 + np.std(edit_counts) / max(np.mean(edit_counts), 1e-8))
        
        # 爆发性比例
        burst_ratio = np.std(edit_counts) / max(np.mean(edit_counts), 1e-8)
        
        # 轨迹熵
        if n > 1:
            trajectory_entropy = entropy(np.diff(edit_counts) + 1e-8)
        else:
            trajectory_entropy = 0
        
        # 注意力稳定性
        focus_gained = [d.get('focus_gained', 0) for d in event_counts_by_prob]
        focus_lost = [d.get('focus_lost', 0) for d in event_counts_by_prob]
        focus_ratio = [g / max(l, 1) for g, l in zip(focus_gained, focus_lost)]
        focus_stability = 1 / (1 + np.std(focus_ratio) / max(np.mean(focus_ratio), 1e-8))
        
        # 运行效率
        run_counts = [d.get('run', 0) for d in event_counts_by_prob]
        submit_counts = [d.get('submit', 0) for d in event_counts_by_prob]
        run_efficiency = np.mean(run_counts) / max(np.mean(submit_counts), 1e-8)
        
        # 截止时间紧迫度（如果有timeToDeadline字段）
        # 简化版：用编辑行为的增长代表紧迫感
        deadline_urgency = edit_improvement  # 后期编辑增加说明紧迫
        
        # 提交时机
        submit_timing = np.mean(submit_counts) / max(np.mean(edit_counts), 1e-8)
        
        # 暂停模式
        pause_pattern = np.mean(focus_lost) / max(n, 1)
        
        # 会话节奏
        session_rhythm = np.std(edit_counts) / max(np.mean(edit_counts) + np.mean(focus_gained), 1e-8)
        
        return [
            edit_improvement, edit_consistency, burst_ratio, trajectory_entropy,
            focus_stability, run_efficiency, deadline_urgency, submit_timing,
            pause_pattern, session_rhythm
        ]
    
    def _compute_emotion_features(self, event_counts_by_prob):
        """
        计算6维情绪复合特征
        
        1. edit_ratio_mean/std: 编辑比率的均值和标准差
        2. delete_ratio_mean/std: 删除比率的均值和标准差  
        3. focus_ratio_mean: 注意力比率均值
        4. run_submit_ratio: 运行提交比
        """
        n = len(event_counts_by_prob)
        if n == 0:
            return [0] * 6
        
        edit_ratios = []
        delete_ratios = []
        focus_ratios = []
        run_submit_ratios = []
        
        for d in event_counts_by_prob:
            total = sum(d.values())
            if total > 0:
                insert = d.get('text_insert', 0)
                remove = d.get('text_remove', 0)
                focus_g = d.get('focus_gained', 0)
                focus_l = d.get('focus_lost', 0)
                run = d.get('run', 0)
                submit = d.get('submit', 0)
                
                edit_ratios.append((insert + remove) / total)
                delete_ratios.append(remove / max(insert + remove, 1))
                focus_ratios.append(focus_g / max(focus_l, 1))
                run_submit_ratios.append(run / max(submit, 1))
        
        edit_ratio_mean = np.mean(edit_ratios) if edit_ratios else 0
        edit_ratio_std = np.std(edit_ratios) if edit_ratios else 0
        delete_ratio_mean = np.mean(delete_ratios) if delete_ratios else 0
        delete_ratio_std = np.std(delete_ratios) if delete_ratios else 0
        focus_ratio_mean = np.mean(focus_ratios) if focus_ratios else 0
        run_submit_ratio = np.mean(run_submit_ratios) if run_submit_ratios else 0
        
        return [
            edit_ratio_mean, edit_ratio_std,
            delete_ratio_mean, delete_ratio_std,
            focus_ratio_mean, run_submit_ratio
        ]
    
    def get_feature_names(self):
        return self.feature_names


def compute_style_features(ide_logs_df):
    """
    便捷函数：从IDE日志DataFrame计算46维行为风格特征
    
    Args:
        ide_logs_df: DataFrame with [student_id, problem_id, event_type, ...]
    
    Returns:
        X: (n_students, 46) feature matrix
        student_ids: list of student_ids
        feature_names: list of 46 feature names
    """
    extractor = StyleFeatureExtractor()
    X, student_ids = extractor.extract(ide_logs_df)
    return X, student_ids, extractor.get_feature_names()


# ========== 降维版本（用于对比实验）==========
class SimplifiedFeatureExtractor:
    """
    简化版特征提取器 - 用于对比实验
    12维特征（模拟论文的12维全局均值特征）
    """
    
    BASE_FEATURES = ['text_insert', 'text_remove', 'text_paste', 'focus_gained', 
                     'focus_lost', 'run', 'submit']
    EMOTION_FEATURES = ['edit_ratio', 'focus_ratio', 'run_submit_ratio']
    
    def extract(self, df):
        """提取12维特征（9基础 + 3情绪）"""
        student_groups = df.groupby('student_id')
        
        results = []
        student_ids = []
        
        for sid, group in student_groups:
            features = self._extract_student_features(group)
            results.append(features)
            student_ids.append(sid)
        
        return np.array(results), student_ids
    
    def _extract_student_features(self, group):
        """提取单学生12维特征"""
        # 按problem聚合
        prob_data = defaultdict(lambda: {et: 0 for et in self.BASE_FEATURES})
        
        for _, row in group.iterrows():
            pid = row.get('problem_id', 0)
            evt = row.get('event_type', '')
            if evt in self.BASE_FEATURES:
                prob_data[pid][evt] += 1
        
        # 计算均值
        features = []
        for et in self.BASE_FEATURES:
            vals = [prob_data[pid].get(et, 0) for pid in prob_data]
            features.append(np.mean(vals) if vals else 0)
        
        # 计算情绪特征
        insert_vals = [prob_data[pid].get('text_insert', 0) for pid in prob_data]
        remove_vals = [prob_data[pid].get('text_remove', 0) for pid in prob_data]
        focus_g = [prob_data[pid].get('focus_gained', 0) for pid in prob_data]
        focus_l = [prob_data[pid].get('focus_lost', 0) for pid in prob_data]
        run_vals = [prob_data[pid].get('run', 0) for pid in prob_data]
        submit_vals = [prob_data[pid].get('submit', 0) for pid in prob_data]
        
        mean_insert = np.mean(insert_vals) if insert_vals else 0
        mean_remove = np.mean(remove_vals) if remove_vals else 0
        mean_fg = np.mean(focus_g) if focus_g else 0
        mean_fl = np.mean(focus_l) if focus_l else 0
        mean_run = np.mean(run_vals) if run_vals else 0
        mean_sub = np.mean(submit_vals) if submit_vals else 0
        
        # edit_ratio = (insert + remove) / total
        total = mean_insert + mean_remove + mean_fg + mean_fl + mean_run + mean_sub
        features.append((mean_insert + mean_remove) / max(total, 1))
        features.append(mean_fg / max(mean_fl, 1))
        features.append(mean_run / max(mean_sub, 1))
        
        return features


if __name__ == "__main__":
    # 测试代码
    print("行为风格特征提取器 - 46维")
    print("=" * 50)
    print("特征维度:", len(StyleFeatureExtractor().get_feature_names()))
    print("特征名称:", StyleFeatureExtractor().get_feature_names()[:10], "...")