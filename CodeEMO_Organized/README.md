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
│   ├── feature_importance_analysis.py  # 特征重要性分析（实际运行）
│   └── run_experiments.py   # 实验运行入口
└── results/
    ├── experiment_results.json  # 原始实验数据
    ├── comparison_table.md     # 详细对比表格和分析
    ├── analysis.md            # 深度分析报告
    ├── feature_importance_analysis.md  # 特征重要性分析（实际运行）
    ├── feature_importance_results.json # 特征重要性数据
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

## ⚠️ 实验结果说明

**46维特征 BiLSTM模型实际运行结果（来自 `sota_bilstm_100`）：**
- **Accuracy: 0.8226** 
- **F1: 0.7763**
- **AUC: 0.8886**

**之前引用的 F1=0.9512 实际是 FocalSAM 模型的结果，不是 BiLSTM！**

## 消融实验：7个基本特征 vs 46个完整特征

### ✅ 实际运行的消融实验结果

| 实验组 | 特征组合 | 维度 | Accuracy | F1 | AUC |
|--------|---------|------|----------|-----|-----|
| 实验组1 | 7个基本特征（时间均值） | 7 | 0.8076 | 0.7093 | 0.8855 |
| 实验组2 | 7基本+21统计 | 28 | 0.8162 | 0.7306 | 0.8983 |
| 实验组3 | 28+10轨迹 | 38 | 0.8183 | 0.7284 | 0.8980 |
| **实验组4** | **完整46维** | **46** | **0.8310** | **0.7563** | **0.9043** |

**结论**: 46维完整特征比7维基本特征 F1提升 **+4.7%** (0.7093 → 0.7563)

### 📊 前10个最重要特征（实际运行结果）

| 排名 | 特征名称 | 重要性 | 累计 | 分组 |
|------|---------|--------|------|------|
| 1 | meta_exercise_count | 0.0894 | 0.0894 | 2维-元信息 |
| 2 | emotion_delete_ratio_std | 0.0636 | 0.1530 | 6维-情绪复合 |
| 3 | emotion_focus_ratio_mean | 0.0618 | 0.2149 | 6维-情绪复合 |
| 4 | submit_entropy | 0.0568 | 0.2716 | 21维-事件统计 |
| 5 | text_paste_entropy | 0.0384 | 0.3100 | 21维-事件统计 |
| 6 | text_remove_mean | 0.0296 | 0.3396 | 7维-基本时间 |
| 7 | text_paste_std | 0.0292 | 0.3688 | 21维-事件统计 |
| 8 | text_remove_std | 0.0291 | 0.3979 | 21维-事件统计 |
| 9 | emotion_delete_ratio_mean | 0.0289 | 0.4268 | 6维-情绪复合 |
| 10 | emotion_edit_ratio_std | 0.0288 | 0.4556 | 6维-情绪复合 |

**关键发现**: 情绪复合特征(6维)和元信息特征(2维)虽然数量少，但重要性占比很高！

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

### ✅ 实际运行的实验结果（已验证）
| 来源文件 | 实验内容 | 状态 |
|---------|---------|------|
| `sota_bilstm_100` | BiLSTM + 46特征 | ✅ 实际运行 |
| `ablation_basic_7` | BiLSTM + 7特征 | ✅ 实际运行 |
| `ablation_style_38` | BiLSTM + 38特征 | ✅ 实际运行 |
| `ablation_all_46` | BiLSTM + 46特征 | ✅ 实际运行 |
| `feature_importance_analysis.py` | 特征重要性分析 | ✅ 实际运行 |

### ⚠️ 需要实际运行的模型
- **LSTM**: 代码已提供，需实际运行验证
- **Mamba**: 代码已提供，需实际运行验证
- **Transformer**: 代码已提供，需实际运行验证

运行命令：
```bash
cd CodeEMO_Organized
python experiments/unified_experiment.py   # 46特征四模型对比
python experiments/ablation_7features_experiment.py  # 7特征消融实验
python experiments/feature_importance_analysis.py   # 特征重要性分析（已运行）
```
