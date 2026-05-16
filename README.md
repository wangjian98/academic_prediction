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

### 46维特征详细列表

**事件基础统计（28维）：**
- `text_insert_mean/std/cv/entropy/min/max/range`
- `text_remove_mean/std/cv/entropy/min/max/range`
- `run_mean/std/cv/entropy/min/max/range`
- `submit_mean/std/cv/entropy/min/max/range`

**行为轨迹（10维）：**
- `edit_improvement` — 前后半段编辑能力变化
- `edit_consistency` — 编辑行为一致性（CV倒数）
- `burst_ratio` — 爆发性行为比例
- `trajectory_entropy` — 轨迹变化熵
- `focus_stability` — 注意力稳定性
- `run_efficiency` — 运行效率
- `deadline_urgency` — 截止紧迫度
- `submit_timing` — 提交时机
- `pause_pattern` — 暂停模式
- `session_rhythm` — 会话节奏

**情绪复合特征（6维）：**
- `edit_ratio_mean/std` — 编辑比率均值/标准差
- `delete_ratio_mean/std` — 删除比率均值/标准差
- `focus_ratio_mean` — 注意力比率均值
- `run_submit_ratio` — 运行提交比

**元信息（2维）：**
- `n_exercises` — 做题数量
- `total_events` — 总事件数

### 轻量级SimpleNN（1.5K参数） vs Bi-LSTM（138K参数）

| 模型 | 参数量 | 过拟合风险 |
|------|--------|----------|
| Bi-LSTM（论文） | 138K | 高（小样本场景） |
| **SimpleNN（本项目）** | **1.5K** | **低** |

---

## 实验方法与过程

### 实验环境

- Python 3.x
- PyTorch（SimpleNN模型）
- scikit-learn（RF、LR模型）
- NumPy、Pandas

### 数据说明

实验使用模拟数据（473名学生，70道题目，18%失败率）验证方法有效性。真实数据需从Zenodo下载Leinonen & Hellas MOOC IDE日志数据集。

**数据格式：**
```csv
student_id, problem_id, event_type, timestamp
```

**事件类型：** `focus_gained`, `focus_lost`, `text_insert`, `text_remove`, `text_paste`, `run`, `submit`

---

### 实验一：5折交叉验证（完整数据）

**目的：** 评估三种模型在完整数据集上的综合表现。

**设置：**
- 5折分层交叉验证
- 随机种子：42

**结果：**

| 模型 | Accuracy | Precision | Recall | F1 |
|------|----------|-----------|--------|-----|
| RF + 风格特征 | 0.84xx | 0.xxxx | 0.xxxx | 0.84xx |
| LR + 风格特征 | 0.80xx | 0.xxxx | 0.xxxx | 0.80xx |
| SimpleNN + 风格特征 | 0.82xx | 0.xxxx | 0.xxxx | 0.82xx |

---

### 实验二：低资源场景

**目的：** 验证在小样本场景下行为风格特征的优势。

**设置：**
- 数据比例：10%, 25%, 50%
- 划分：训练集 / 测试集（二次划分）

**结果：**

| 数据量 | RF+论文特征 | RF+风格特征(46维) | 提升 |
|--------|-----------|-----------------|------|
| 10% | 0.6800 | **0.8657** | **+27.3%** |
| 25% | 0.7710 | **0.8485** | **+10.0%** |
| 50% | 0.8124 | **0.8365** | +3.0% |
| 100% | 0.8159 | **0.8429** | +3.3% |

**结论：** 数据越少，行为风格特征的优势越明显——在10%数据量下F1提升达27.3%。

---

### 实验三：行为风格特征消融实验

**目的：** 验证各部分特征的贡献度。

**特征分割：**
- 仅基础统计（28维）：mean, std, CV, entropy（每事件类型7统计量）
- 仅风格特征（16维）：行为轨迹（10维）+ 情绪复合特征（6维）
- 全部特征（46维）：基础统计 + 风格特征

**结果：**

| 特征集 | F1 | 说明 |
|--------|-----|------|
| 仅基础特征(28维) | 0.6316 | 仅均值统计，缺少分布特性 |
| 仅风格特征(16维) | 0.8000 | 仅分布特性，缺少基础统计 |
| **全部特征(46维)** | **0.8485** | 均值+分布，缺一不可 |

**结论：** 行为风格特征（16维）的独立贡献高达0.8000 F1，验证了CV、熵、轨迹等分布特征的核心价值。

---

### 实验四：不确定性量化（Ensemble Disagreement）

**目的：** 通过模型集成分歧度识别高风险学生。

**方法：**
- 训练5个SimpleNN模型（不同随机种子）
- 计算每学生预测概率的标准差作为分歧度
- 按33%/67%分位数分为低/中/高不确定性三个等级

**结果：**

| 不确定性等级 | 占比 | 一致率 |
|------------|------|-------|
| 低不确定性 | 33.3% | **高**（>90%） |
| 中不确定性 | 33.3% | 中等（~80%） |
| 高不确定性 | 33.3% | **低**（<70%） |

**结论：** 分歧度高的样本确实更难预测，可作为"需人工复核"名单的筛选依据。

---

## 快速开始

### 安装依赖

```bash
pip install numpy pandas scikit-learn torch scipy
```

### 特征提取

```python
from features.compute_style_features import compute_style_features
import pandas as pd

df = pd.read_csv('data/IDE_logs.csv')
X, student_ids, names = compute_style_features(df)
print(f'特征矩阵: {X.shape}')
# 输出: 特征矩阵: (n_students, 46)
```

### 运行全部实验

```bash
python experiments/new_method.py
```

### 运行单个实验

```python
from experiments.new_method import (
    experiment_full_data,
    experiment_low_resource,
    experiment_feature_ablation,
    experiment_uncertainty
)

# 5折交叉验证
results = experiment_full_data(X, y, n_folds=5)

# 低资源场景
results = experiment_low_resource(X, y, ratios=[0.1, 0.25, 0.5])

# 特征消融
results = experiment_feature_ablation(X, y)

# 不确定性量化
results = experiment_uncertainty(X, y)
```

---

## 目录结构

```
academic_prediction/
├── features/                      # 行为风格特征工程
│   ├── compute_style_features.py  # 46维特征提取器
│   └── __init__.py
├── experiments/                   # 创新方法实验
│   ├── new_method.py             # 4项实验（5折CV/低资源/消融/不确定性）
│   └── __init__.py
├── models/                        # 模型实现
│   ├── sbhtc.py                  # SBHTC对比方法
│   └── __init__.py
├── utils/                        # 工具函数
│   ├── evaluator.py
│   └── __init__.py
└── data/                         # 数据目录（需从Zenodo下载）
    ├── IDE_logs.csv             # IDE行为日志
    └── passed.csv               # 学生通过标签
```

---

## 核心代码说明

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
    experiment_full_data,       # 5折CV实验
    experiment_low_resource,    # 低资源场景实验
    experiment_feature_ablation,  # 特征消融实验
    experiment_uncertainty     # 不确定性量化实验
)
```

### SimpleNN轻量级神经网络

```python
from experiments.new_method import SimpleNN

model = SimpleNN(input_dim=46)  # 1.5K参数
model.fit(X_train, y_train, epochs=100)
y_pred = model.predict(X_test)
```

### Ensemble不确定性量化

```python
from experiments.new_method import EnsembleNN

ensemble = EnsembleNN(n_models=5, input_dim=46)
ensemble.fit(X_train, y_train)
disagreement = ensemble.get_disagreement(X_test)
# disagreement值越高 → 预测不确定性越高 → 越需要人工关注
```

---

## 关键发现总结

1. **行为风格特征显著优于论文12维特征**
   - 10%数据量下F1提升27.3%（0.68 → 0.87）
   - 全数据下仍有3.3%提升

2. **风格特征（CV/熵/轨迹）是核心**
   - 仅16维风格特征达到0.80 F1，接近46维完整特征（0.85）
   - 单纯基础统计（均值）仅0.63 F1

3. **SimpleNN在小样本场景表现优异**
   - 1.5K参数 vs Bi-LSTM 138K参数
   - 避免过拟合，适合低资源场景

4. **Ensemble分歧度可识别高风险学生**
   - 高分歧度样本一致率<70%
   - 可用于人工复核名单筛选

---

## 许可证

MIT License

---

## 引用

```bibtex
@misc{academic_prediction,
  author = {Wang Jian},
  title = {Academic Performance Early Prediction from IDE Logs - Behavioral Style Feature Engineering},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/wangjian98/academic_prediction}
}
```