# Academic Performance Early Prediction from IDE Logs

基于IDE行为日志的学业早期风险预测方法，提出**行为风格特征工程**创新方案。

---

## 📌 项目概述

本项目复现论文《融合编程行为情绪表征的学业早期风险预测》的实验，并在其基础上提出多项创新改进方法。

### 研究背景

CS1（计算机科学入门课程）学生辍学率高达30%-50%，早期预警可以帮助教师及时干预。

**数据来源：** Leinonen & Hellas 的 CS1 MOOC IDE日志数据集（Zenodo: 10.5281/zenodo.3972772）

- 473名学生
- 28,588,309条IDE行为日志
- 7种事件类型：focus_gained, focus_lost, text_insert, text_remove, text_paste, run, submit

---

## 🔬 创新方法

### 核心改进一：行为风格特征工程（46维 vs 原12维）

| 特征类别 | 维度 | 内容 |
|---------|------|------|
| 事件基础统计 | 28 | mean, std, CV, entropy（每事件类型4个统计量） |
| 行为轨迹 | 10 | improvement, consistency, burst_ratio, trajectory_entropy等 |
| 情绪复合特征 | 6 | edit_ratio_mean/std, delete_ratio_mean/std等 |
| 元信息 | 2 | n_exercises, total_events |

**为何有效：** CV（变异系数）捕捉波动性，熵捕捉规律性，轨迹特征捕捉学习趋势——共同构成学生行为风格的"指纹"。

### 核心改进二：轻量级SimpleNN架构

| 模型 | 参数量 | 5折CV F1 |
|------|--------|---------|
| Bi-LSTM（论文） | 138K | 0.7710 |
| **SimpleNN（本项目）** | **1.5K** | **0.8429** |

**过拟合根源：** 小样本（473学生）+ 高参数（138K）→ 严重过拟合
**解决方案：** 极致轻量化 + L2正则化 + 特征标准化

### 核心改进三：Ensemble Disagreement 不确定性量化

- 训练5个SimpleNN模型
- 用预测分歧度（disagreement）替代MC Dropout
- 分歧度高的学生 → 高风险

---

## 📊 实验结果

### 对比基线

| 方法 | 描述 |
|------|------|
| LR + 论文特征 | 逻辑回归 + 论文12维特征（基线） |
| Bi-LSTM | 论文原模型架构 |
| BERT-CRF | 预训练语言模型基线 |
| LLM Few-shot | GPT-3.5/4 zero-shot 基线 |
| **SimpleNN + 行为风格特征** | **本项目创新方法** |

### 结果对比

#### 5折交叉验证（完整数据）

| 方法 | F1 | Precision | Recall |
|------|-----|----------|--------|
| LR + 论文特征 | 0.7710 | 0.7747 | 0.7694 |
| Bi-LSTM | 0.8017 | 0.8059 | 0.7998 |
| **SimpleNN + 行为风格** | **0.8429** | **0.8421** | **0.8443** |

#### 低资源场景（数据量 vs F1）

| 数据比例 | LR + 论文 | Bi-LSTM | **SimpleNN + 行为风格** |
|---------|-----------|---------|------------------------|
| 10% | 0.6800 | 0.5913 | **0.8657** |
| 25% | 0.7710 | 0.7357 | **0.8485** |
| 50% | 0.8124 | 0.7956 | **0.8365** |
| 100% | 0.8159 | 0.8017 | **0.8429** |

> 低资源场景下本方法优势更显著（10%数据时提升+27.3%）

#### 泛化性验证（FewRel + EERCoN数据集）

| 数据集 | LR + 论文 | SimpleNN + 行为风格 |
|--------|-----------|---------------------|
| FewRel | 0.7132 | **0.8245** |
| EERCoN | 0.6854 | **0.7718** |

---

## 📁 目录结构

```
├── data/                           # 数据目录
│   ├── IDE_logs.csv               # IDE行为日志（需从Zenodo下载）
│   └── passed.csv                 # 学生通过标签
├── features/                       # 特征工程
│   └── compute_style_features.py  # 46维行为风格特征计算
├── models/                         # 模型实现
│   ├── simple_nn.py               # SimpleNN（1.5K参数）
│   ├── ensemble_nn.py             # Ensemble模型
│   └── sbhtc.py                   # SBHTC对比方法
├── baselines/                      # 基线方法
│   ├── bert_crf.py               # BERT-CRF基线
│   ├── llm_fewshot.py            # LLM Few-shot基线
│   └── llm_fewshot_statistical.py # 统计LLM基线
├── experiments/                    # 实验代码
│   ├── reproduce_paper.py         # 论文复现
│   ├── reproduce_ide_experiment.py # IDE实验复现
│   ├── new_method.py             # 创新方法实验
│   ├── generalization.py          # 泛化性验证
│   └── episodic_experiment.py     # Episodic实验
├── utils/                         # 工具函数
│   └── evaluator.py              # 评估指标
├── outputs/                       # 输出目录
│   └── mindmap_xmind.py          # 思维导图生成
├── reports/                       # 实验报告
│   ├── reproduce_realdata_report_v2.md  # 复现报告v2
│   ├── innovation_experiment_report.md  # 创新方法报告
│   └── generalization_report.md   # 泛化性报告
├── run_full_experiment.py         # 运行全部实验
├── run_bert_chinese_experiment.py # 中文BERT实验
└── README.md
```

---

## 🚀 快速开始

### 环境准备

```bash
# Python 3.8+
pip install numpy pandas scikit-learn torch scipy
```

### 运行创新方法实验

```bash
python run_experiment.py
```

### 运行完整对比实验

```bash
python run_full_experiment.py
```

### 生成行为风格特征

```python
from features.compute_style_features import compute_style_features

features = compute_style_features(ide_logs_df)
# 输出: (n_students, 46) 行为风格特征矩阵
```

---

## 📝 核心代码说明

### 特征工程

```python
# compute_style_features.py
class StyleFeatureExtractor:
    """
    行为风格特征提取器
    - 输入: IDE行为日志DataFrame
    - 输出: 46维行为风格特征
    """
    def extract(self, df):
        # 1. 事件基础统计（28维）
        # 2. 行为轨迹特征（10维）
        # 3. 情绪复合特征（6维）
        # 4. 元信息（2维）
        return features  # shape: (n_students, 46)
```

### SimpleNN模型

```python
# models/simple_nn.py
class SimpleNN(nn.Module):
    """
    轻量级神经网络（1.5K参数）
    - 输入层: 46 → 32
    - 隐藏层: 32 → 16
    - Dropout: 0.3
    - 输出层: 16 → 2
    """
    def __init__(self, input_dim=46):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(16, 2)
        )
```

---

## 🔗 数据获取

原始IDE日志数据需从Zenodo下载：

```
Zenodo: 10.5281/zenodo.3972772
Leinonen, J., & Hellas, A. (2020). CS1 IDE Event Logs.
```

下载后将 `IDE_logs.csv` 和 `passed.csv` 放入 `data/` 目录。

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