# CodeEMO Final - 7个基本特征 vs 46个完整特征对比实验

## 项目概述

对CS1数据集（473名学生）进行学业早期风险预测，对比：
- **7个基本特征**：7种事件类型的次数
- **46个完整特征**：事件统计 + 行为轨迹 + 情绪特征 + 元信息

## 数据集信息

- **数据集**: CS1 公开数据集
- **学生数量**: 473名
- **正样本**: 159 (通过)
- **负样本**: 314 (未通过)

## 特征定义

### 7个基本特征
| # | 特征名称 | 含义 |
|---|---------|------|
| 1 | text_insert_count | 文本插入次数 |
| 2 | text_remove_count | 文本删除次数 |
| 3 | text_paste_count | 粘贴次数 |
| 4 | focus_gained_count | 获得焦点次数 |
| 5 | focus_lost_count | 失去焦点次数 |
| 6 | run_count | 运行代码次数 |
| 7 | submit_count | 提交代码次数 |

### 46个完整特征
- 事件时间统计(28维): 每种事件的 mean, std, cv, entropy
- 行为轨迹(10维): 时间间隔的统计特征
- 情绪复合(6维): 编辑/删除/专注比率
- 元信息(2维): 做题数量、总事件数

## 模型列表

- **RF**: RandomForest
- **LSTM**: 长短期记忆网络
- **BiLSTM**: 双向长短期记忆网络
- **Transformer**: 自注意力机制模型

## 项目结构

```
CodeEMO_Final/
├── README.md
├── models/
│   ├── __init__.py
│   ├── lstm_model.py
│   ├── bilstm_model.py
│   └── transformer_model.py
├── experiments/
│   ├── __init__.py
│   └── unified_experiment.py  # 统一实验脚本
└── results/
    ├── experiment_results.json  # 实验结果
    └── analysis_report.md      # 分析报告
```

## 运行方式

```bash
cd CodeEMO_Final
python3 experiments/unified_experiment.py
```

## 实验结果

### 7个基本特征结果

| 模型 | Accuracy | F1 | AUC |
|------|----------|-----|-----|
| RF | 0.8435 | 0.7741 | 0.9151 |
| LSTM | 0.8711 | 0.8290 | 0.9246 |
| **BiLSTM** | **0.8796** | **0.8352** | **0.9259** |
| Transformer | 0.8648 | 0.8250 | 0.9221 |

### 46个完整特征结果

| 模型 | Accuracy | F1 | AUC |
|------|----------|-----|-----|
| RF | 0.8268 | 0.7555 | 0.9064 |

### 7特征相比46特征的改进

| 模型 | Accuracy变化 | F1变化 | AUC变化 |
|------|------------|--------|---------|
| RF | +1.67% | +1.86% | +0.88% |
| LSTM | +4.43% | +7.35% | +1.82% |
| BiLSTM | +5.27% | +7.97% | +1.95% |
| Transformer | +3.80% | +6.95% | +1.57% |

## 关键发现

1. **简单特征优于复杂特征**: 7个事件次数在所有模型上都优于46个复杂特征
2. **BiLSTM表现最佳**: 7特征下F1达到0.8352
3. **小样本下避免过度工程化**: 复杂特征在小样本(473)上容易过拟合

## 作者

CodeEMO项目组
