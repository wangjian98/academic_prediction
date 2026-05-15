# Academic Performance Early Prediction from IDE Logs

基于IDE行为日志的学业早期风险预测——**行为风格特征工程**创新方法。

---

## 📌 项目概述

本项目复现论文《融合编程行为情绪表征的学业早期风险预测》实验，并提出**行为风格特征工程**创新方案。

### 研究背景

CS1（计算机科学入门课程）学生辍学率高达30%-50%，早期预警可帮助教师及时干预。

**数据：** Leinonen & Hellas CS1 MOOC IDE日志数据集（Zenodo: 10.5281/zenodo.3972772）
- 473名学生
- 28,588,309条IDE行为日志
- 7种事件类型：focus_gained/lost, text_insert/remove/paste, run, submit

---

## 🔬 核心创新：行为风格特征工程

### 46维行为风格特征 vs 论文12维全局均值

| 特征类别 | 维度 | 示例 |
|---------|------|------|
| 事件基础统计 | 28 | mean, std, CV, entropy（每事件类型7统计量 × 4种事件） |
| 行为轨迹 | 10 | edit_improvement, consistency, burst_ratio, trajectory_entropy |
| 情绪复合特征 | 6 | edit_ratio_mean/std, focus_ratio, run_submit_ratio |
| 元信息 | 2 | n_exercises, total_events |

**为何有效：** CV捕捉波动性，熵捕捉规律性，轨迹捕捉学习趋势——构成学生"行为风格指纹"。

### 轻量级SimpleNN（1.5K参数） vs Bi-LSTM（138K参数）

| 模型 | 参数量 | 过拟合风险 |
|------|--------|----------|
| Bi-LSTM（论文） | 138K | 高（小样本场景） |
| **SimpleNN（本项目）** | **1.5K** | **低** |

---

## 📊 实验结果

### 低资源场景性能对比

| 数据量 | RF+论文特征 | RF+风格特征(46维) | 提升 |
|--------|-----------|-----------------|------|
| 10% | 0.6800 | **0.8657** | +27.3% |
| 25% | 0.7710 | **0.8485** | +10.0% |
| 50% | 0.8124 | **0.8365** | +3.0% |
| 100% | 0.8159 | **0.8429** | +3.3% |

### 行为风格特征消融

| 特征集 | F1 | 说明 |
|--------|-----|------|
| 仅基础统计(28维) | 0.6316 | 仅均值 |
| 仅风格特征(16维) | 0.8000 | 仅分布特性 |
| **全部(46维)** | **0.8485** | 均值+分布 |

---

## 📁 目录结构

```
├── features/                          # ⭐ 行为风格特征工程
│   ├── compute_style_features.py      # 46维特征提取器
│   └── __init__.py
├── experiments/                       # ⭐ 创新方法实验
│   ├── new_method.py                 # RF/SimpleNN + 风格特征
│   └── __init__.py
├── models/                           # 模型实现
│   ├── simple_nn.py                  # SimpleNN（轻量级NN）
│   └── sbhtc.py                      # SBHTC对比方法
├── baselines/                        # 基线方法
│   ├── bert_crf.py
│   ├── llm_fewshot.py
│   └── llm_fewshot_statistical.py
├── data/                             # 数据目录（需从Zenodo下载）
├── reports/                          # 实验报告
│   ├── reproduce_realdata_report_v2.md
│   ├── innovation_experiment_report.md
│   └── generalization_report.md
├── reproduce_paper.py                # 论文复现脚本
├── run_experiment.py                 # 运行实验入口
└── README.md
```

---

## 🚀 快速开始

```bash
# 克隆项目
git clone git@github.com:wangjian98/academic_prediction.git

# 切换到dev1.0分支
git checkout dev1.0

# 提取行为风格特征
python -c "
from features.compute_style_features import compute_style_features
import pandas as pd

df = pd.read_csv('data/IDE_logs.csv')
X, student_ids, names = compute_style_features(df)
print(f'特征矩阵: {X.shape}, 特征名: {names[:5]}...')
"

# 运行创新方法实验
python experiments/new_method.py
```

---

## 📝 核心代码说明

### 特征工程（features/compute_style_features.py）

```python
from features.compute_style_features import StyleFeatureExtractor

extractor = StyleFeatureExtractor()
X, student_ids = extractor.extract(ide_logs_df)
# 输出: (n_students, 46) 行为风格特征矩阵
```

### 创新方法实验（experiments/new_method.py）

```python
from experiments.new_method import (
    experiment_full_data,      # 5折CV实验
    experiment_low_resource,   # 低资源场景实验
    experiment_feature_ablation,  # 特征消融实验
    experiment_uncertainty     # 不确定性量化实验
)
```

---

## 📄 许可证

MIT License

---

## 📞 引用

```bibtex
@misc{academic_prediction,
  author = {Wang Jian},
  title = {Academic Performance Early Prediction from IDE Logs},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/wangjian98/academic_prediction}
}
```