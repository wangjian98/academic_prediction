# Academic Prediction - 行为风格特征工程

基于IDE行为日志的学业早期风险预测——**行为风格特征工程**创新方法。

---

## 项目背景

CS1（计算机科学入门课程）学生辍学率高达30%-50%，早期预警可帮助教师及时干预。

**数据来源：** Leinonen & Hellas CS1 MOOC IDE日志数据集（Zenodo: 10.5281/zenodo.3972772）

---

## 核心创新：46维行为风格特征

### 特征构成

| 特征类别 | 维度 | 说明 |
|---------|------|------|
| 事件基础统计 | 28 | mean, std, CV, entropy（每事件类型7统计量 × 4种事件） |
| 行为轨迹 | 10 | edit_improvement, consistency, burst_ratio, trajectory_entropy等 |
| 情绪复合特征 | 6 | edit_ratio_mean/std, focus_ratio, run_submit_ratio |
| 元信息 | 2 | n_exercises, total_events |

**为何有效：** CV捕捉波动性，熵捕捉规律性，轨迹捕捉学习趋势——构成学生"行为风格指纹"。

### 轻量级SimpleNN（1.5K参数） vs Bi-LSTM（138K参数）

| 模型 | 参数量 | 过拟合风险 |
|------|--------|----------|
| Bi-LSTM（论文） | 138K | 高（小样本场景） |
| **SimpleNN（本项目）** | **1.5K** | **低** |

---

## 快速开始

```bash
# 提取行为风格特征
python -c "
from features.compute_style_features import compute_style_features
import pandas as pd

df = pd.read_csv('data/IDE_logs.csv')
X, student_ids, names = compute_style_features(df)
print(f'特征矩阵: {X.shape}')
"

# 运行创新方法实验
python experiments/new_method.py
```

---

## 目录结构

```
academic_prediction/
├── features/                      # 行为风格特征工程
│   ├── compute_style_features.py  # 46维特征提取器
│   └── __init__.py
├── experiments/                   # 创新方法实验
│   ├── new_method.py             # RF/SimpleNN + 风格特征
│   └── __init__.py
├── models/                        # 模型实现
│   ├── sbhtc.py                  # SBHTC对比方法
│   └── __init__.py
├── utils/                        # 工具函数
│   ├── evaluator.py
│   └── __init__.py
└── data/                         # 数据目录（需从Zenodo下载）
```

---

## 许可证

MIT License