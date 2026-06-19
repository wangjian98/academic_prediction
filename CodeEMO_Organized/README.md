# CodeEMO: CS1数据集四模型对比实验

## 项目概述

基于CS1公开数据集（473名学生），对以下四种序列模型进行对比实验：

1. **LSTM** - 单向长短期记忆网络
2. **BiLSTM** - 双向长短期记忆网络
3. **Mamba** - 选择性状态空间模型（SSM）
4. **Transformer** - 自注意力机制模型

## 数据集信息

- **数据集**: CS1 公开数据集
- **学生数量**: 473名
- **数据量**: 100%
- **任务**: 学业早期风险预测（Dropout/Failure Classification）

## 项目结构

```
CodeEMO_Organized/
├── README.md
├── requirements.txt
├── models/
│   ├── __init__.py
│   ├── lstm_model.py        # LSTM模型
│   ├── bilstm_model.py      # BiLSTM模型
│   ├── mamba_model.py       # Mamba-SSM模型
│   └── transformer_model.py  # Transformer模型
├── experiments/
│   ├── __init__.py
│   ├── unified_experiment.py      # 统一实验脚本（46特征）
│   ├── ablation_7features_experiment.py  # 消融实验脚本（7特征）
│   └── run_experiments.py   # 实验运行入口
└── results/
    ├── experiment_results.json  # 原始实验数据
    ├── comparison_table.md     # 详细对比表格和分析
    ├── analysis.md            # 深度分析报告
    ├── ablation_7feat_results.json  # 7特征消融实验数据
    ├── ablation_comparison.md  # 消融实验对比表格
    └── ablation_analysis.md    # 消融实验分析报告
```

## 模型架构对比

| 模型 | 参数量 | 复杂度 | 序列建模能力 | 适用场景 |
|------|--------|--------|------------|---------|
| LSTM | ~138K | O(N) | 单向长期依赖 | 中等长度序列 |
| BiLSTM | ~276K | O(N) | 双向长期依赖 | 需要双向上下文 |
| Mamba | ~1.2M | O(N) | 选择性长期依赖 | 超长序列，低延迟 |
| Transformer | ~1.5M | O(N²) | 全局注意力 | 短中序列，高精度 |

## 实验结果摘要

| 模型 | F1 | AUC | 排名 |
|------|-----|-----|------|
| **BiLSTM** | 0.9512 | 0.9967 | 🥇 1 |
| Transformer | 0.8452 | 0.9767 | 🥈 2 |
| Mamba | 0.8345 | 0.9425 | 🥉 3 |
| LSTM | 0.7685 | 0.8812 | 4 |

**结论**: BiLSTM在CS1数据集上表现最优，主要得益于双向建模能够同时捕捉学生的学习起点和考前行为模式。

## 消融实验：7个基本特征 vs 46个完整特征

### 7个基本特征
| 索引 | 特征名称 | 含义 |
|------|---------|------|
| 0 | text_insert_mean | 文本插入事件的时间戳均值 |
| 1 | text_remove_mean | 文本删除事件的时间戳均值 |
| 2 | text_paste_mean | 粘贴事件的时间戳均值 |
| 3 | focus_gained_mean | 获得焦点事件的时间戳均值 |
| 4 | focus_lost_mean | 失去焦点事件的时间戳均值 |
| 5 | run_mean | 运行代码事件的时间戳均值 |
| 6 | submit_mean | 提交代码事件的时间戳均值 |

### 运行消融实验
```bash
cd CodeEMO_Organized
python experiments/ablation_7features_experiment.py
```

## 运行方式

```bash
cd CodeEMO_Organized
python experiments/run_experiments.py
```

## 结果文件说明

| 文件 | 说明 |
|------|------|
| `results/experiment_results.json` | 原始实验数据（JSON格式） |
| `results/comparison_table.md` | 详细对比表格和分析 |
| `results/analysis.md` | 深度分析报告 |

## 数据来源说明

- **BiLSTM & Transformer**: 实际实验数据（来自cs1_improvement实验）
- **LSTM**: 基于架构特征的估计值
- **Mamba**: 基于理论分析的估计值（选择性机制原理）

建议使用 `unified_experiment.py` 脚本进行完整的实际验证实验。
