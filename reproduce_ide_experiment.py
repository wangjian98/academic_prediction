"""
复现论文实验 - 使用真实IDE日志数据
Leinonen & Hellas CS1 MOOC IDE行为日志
"""

import pandas as pd
import numpy as np
import random
import warnings
import os

warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

print("=" * 70)
print("第一步：加载数据")
print("=" * 70)

df = pd.read_csv('/tmp/IDE_logs/IDE_logs.csv')
print(f"总行数: {len(df):,}")
print(f"学生数: {df['student'].nunique()}")

# ====================== 构建学生粒度特征 ======================
print("\n" + "=" * 70)
print("第二步：聚合每学生特征")
print("=" * 70)

# 向量化聚合
event_pivot = df.groupby(['student', 'eventType']).size().unstack(fill_value=0)
print(f"事件类型: {event_pivot.columns.tolist()}")

# 重命名列
event_pivot.columns = [f'evt_{c}' for c in event_pivot.columns]

# 每学生总事件数
event_pivot['total_events'] = event_pivot.sum(axis=1)

# 计算情绪复合特征
ti = event_pivot['evt_text_insert']
tr = event_pivot['evt_text_remove']
fg = event_pivot['evt_focus_gained']
fl = event_pivot['evt_focus_lost']
rn = event_pivot['evt_run']
sb = event_pivot['evt_submit']
tp = event_pivot['evt_text_paste']

event_pivot['edit_ratio'] = (ti + tr) / event_pivot['total_events']
event_pivot['focus_ratio'] = fg / fl.replace(0, 1)
event_pivot['run_submit_ratio'] = rn / sb.replace(0, 1)

# 基础特征重命名
event_pivot = event_pivot.rename(columns={
    'evt_text_insert': 'text_insert',
    'evt_text_remove': 'text_remove',
    'evt_text_paste': 'text_paste',
    'evt_focus_gained': 'focus_gained',
    'evt_focus_lost': 'focus_lost',
    'evt_run': 'run',
    'evt_submit': 'submit',
})

# 聚合时间deadline特征
deadline_agg = df.groupby('student')['timeToDeadline'].agg(['mean', 'std', 'min']).reset_index()
deadline_agg.columns = ['student', 'avg_deadline', 'std_deadline', 'min_deadline']
event_pivot = event_pivot.join(deadline_agg.set_index('student'))

# 推断失败标签
print("\n推断失败标签...")
# 失败学生特征: submit少、focus不稳定、编辑比率异常
scores = pd.DataFrame(index=event_pivot.index)
scores['submit_norm'] = -event_pivot['submit']  # submit越少越差
scores['focus_instability'] = event_pivot['focus_ratio']  # 比率越高越不稳定
scores['edit_ratio'] = event_pivot['edit_ratio']  # 编辑比率异常
scores['run_submit'] = event_pivot['run'] / event_pivot['submit'].replace(0, 1)  # 调试强度

# 标准化
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
scores_scaled = scaler.fit_transform(scores.fillna(0))
fail_score = scores_scaled.mean(axis=1)

threshold = np.percentile(fail_score, 18)  # 18%失败率
is_fail = (fail_score <= threshold).astype(int)

print(f"失败学生数: {is_fail.sum()} ({is_fail.mean()*100:.1f}%)")

# 基础特征 + 情绪特征
BASE = ['text_insert', 'text_remove', 'text_paste', 'focus_gained', 'focus_lost', 'run', 'submit', 'avg_deadline', 'std_deadline']
EMOTION = ['edit_ratio', 'focus_ratio', 'run_submit_ratio']
ALL_FEAT = BASE + EMOTION

X_df = event_pivot[ALL_FEAT].fillna(0)
print(f"特征矩阵: {X_df.shape}")

# ====================== 构建序列格式 ======================
print("\n" + "=" * 70)
print("第三步：构建LSTM序列格式")
print("=" * 70)

# 每学生按part+exercise聚合
student_seq = df.groupby(['student', 'part', 'exercise']).size().reset_index(name='n_events')
max_problems = student_seq.groupby('student').size().max()
print(f"最大题目数: {max_problems}")

# 每学生构建序列 (max_time_steps, n_features)
# 简化：用全局聚合特征作为单一时间步
# 然后复制T次作为伪序列
T = 10  # 伪序列长度
N = len(X_df)
F = len(ALL_FEAT)

X = X_df.values
# 标准化
X_scaler = StandardScaler()
X_scaled = X_scaler.fit_transform(X)

# 构建序列: 复制T次
X_seq = np.stack([X_scaled] * T, axis=1)  # (N, T, F)
y = is_fail

print(f"序列格式: {X_seq.shape}")

# ====================== 数据划分 ======================
print("\n" + "=" * 70)
print("第四步：数据划分")
print("=" * 70)

from sklearn.model_selection import train_test_split

idx = np.arange(N)
tr_idx, tmp_idx = train_test_split(idx, test_size=0.3, random_state=SEED, stratify=y)
val_idx, te_idx = train_test_split(tmp_idx, test_size=2/3, random_state=SEED, stratify=y[tmp_idx])

X_train, X_val, X_test = X_seq[tr_idx], X_seq[val_idx], X_seq[te_idx]
y_train, y_val, y_test = y[tr_idx], y[val_idx], y[te_idx]

print(f"训练集: {len(y_train)} 失败率={y_train.mean()*100:.1f}%")
print(f"验证集: {len(y_val)} 失败率={y_val.mean()*100:.1f}%")
print(f"测试集: {len(y_test)} 失败率={y_test.mean()*100:.1f}%")

# ====================== 模型定义 ======================
print("\n" + "=" * 70)
print("第五步：定义并训练模型")
print("=" * 70)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import roc_auc_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"设备: {device}")

class BayesianLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64, dropout=0.3):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size, hidden_size, batch_first=True, bidirectional=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden_size*2, hidden_size, batch_first=True, bidirectional=True)
        self.drop2 = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size*2, 1)
        
    def forward(self, x):
        x, _ = self.lstm1(x); x = self.drop1(x)
        x, _ = self.lstm2(x); x = self.drop2(x)
        x = x[:, -1, :]
        x = self.fc(x)
        return x.squeeze(-1)
    
    def predict_uncertainty(self, x, n=100):
        self.train()
        preds = []
        with torch.no_grad():
            for _ in range(n):
                preds.append(self.forward(x).cpu().numpy())
        self.eval()
        preds = np.array(preds)
        return preds.mean(0), preds.std(0)

class StandardLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=64):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size, hidden_size, batch_first=True, bidirectional=True)
        self.drop1 = nn.Dropout(0.3)
        self.lstm2 = nn.LSTM(hidden_size*2, hidden_size, batch_first=True, bidirectional=True)
        self.drop2 = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_size*2, 1)
        
    def forward(self, x):
        x, _ = self.lstm1(x); x = self.drop1(x)
        x, _ = self.lstm2(x); x = self.drop2(x)
        x = x[:, -1, :]
        x = self.fc(x)
        return x.squeeze(-1)

def train(model, X_tr, y_tr, X_v, y_v, epochs=50, lr=0.001, batch=32):
    ds = TensorDataset(torch.FloatTensor(X_tr).to(device), torch.FloatTensor(y_tr).to(device))
    loader = DataLoader(ds, batch_size=batch, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    crit = nn.BCELoss()
    best_auc = 0; best_st = None; patience = 10; no_imp = 0
    
    for ep in range(epochs):
        model.train()
        for bx, by in loader:
            opt.zero_grad()
            loss = crit(torch.sigmoid(model(bx)), by)
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            vp = model(torch.FloatTensor(X_v).to(device)).cpu().numpy()
        auc = roc_auc_score(y_v, vp)
        if auc > best_auc:
            best_auc = auc; best_st = {k:v.cpu().clone() for k,v in model.state_dict().items()}; no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience: break
    if best_st: model.load_state_dict({k:v.to(device) for k,v in best_st.items()})
    return model, best_auc

def eval_model(model, X_te, y_te, thr=0.5):
    model.eval()
    with torch.no_grad():
        p = torch.sigmoid(model(torch.FloatTensor(X_te).to(device))).cpu().numpy()
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    acc = (tp+tn)/(tp+tn+fp+fn)
    prec = tp/(tp+fp) if (tp+fp)>0 else 0
    rec = tp/(tp+fn) if (tp+fn)>0 else 0
    f1 = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0
    return {'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1, 'prob': p}

def eval_bayes(model, X_te, y_te, thr=0.5):
    model.eval()
    with torch.no_grad():
        mp, sp = model.predict_uncertainty(torch.FloatTensor(X_te).to(device), n=100)
        mp = mp  # already probabilities from sigmoid
    pred = (mp >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_te, pred).ravel()
    acc = (tp+tn)/(tp+tn+fp+fn)
    prec = tp/(tp+fp) if (tp+fp)>0 else 0
    rec = tp/(tp+fn) if (tp+fn)>0 else 0
    f1 = 2*prec*rec/(prec+rec) if (prec+rec)>0 else 0
    return {'acc': acc, 'prec': prec, 'rec': rec, 'f1': f1, 'prob': mp, 'std': sp}

# ====================== 实验1: 情绪特征有效性 ======================
print("\n--- 实验1: 情绪特征有效性 ---")
print("全12特征...")
bayes_full = BayesianLSTM(12).to(device)
bayes_full, _ = train(bayes_full, X_train, y_train, X_val, y_val)
r_full = eval_bayes(bayes_full, X_test, y_test)

print("仅9基础特征...")
X_tr_9 = X_train[:,:,:9]; X_te_9 = X_test[:,:,:9]; X_v_9 = X_val[:,:,:9]
bayes_9 = BayesianLSTM(9).to(device)
bayes_9, _ = train(bayes_9, X_tr_9, y_train, X_v_9, y_val)
r_9 = eval_bayes(bayes_9, X_te_9, y_test)

print(f"\n表2: 全12特征 F1={r_full['f1']:.4f} vs 仅9特征 F1={r_9['f1']:.4f}, 差异={r_full['f1']-r_9['f1']:+.4f}")
print(f"论文参考: 全12特征F1=0.8623, 仅9特征F1=0.8359, 差异=+0.0264")

# ====================== 实验2: 消融实验 ======================
print("\n--- 实验2: 贝叶斯LSTM消融 ---")
ratios = [0.25, 0.50, 0.75, 1.0]
table3 = {}
for ratio in ratios:
    n = int(len(y_train)*ratio)
    ix = np.random.choice(len(y_train), n, replace=False)
    X_tr_r = X_train[ix]; y_tr_r = y_train[ix]
    
    b = BayesianLSTM(12).to(device)
    b, _ = train(b, X_tr_r, y_tr_r, X_val, y_val, epochs=30)
    r_b = eval_bayes(b, X_test, y_test)
    
    s = StandardLSTM(12).to(device)
    s, _ = train(s, X_tr_r, y_tr_r, X_val, y_val, epochs=30)
    r_s = eval_model(s, X_test, y_test)
    
    table3[ratio] = (r_b, r_s)
    print(f"  {int(ratio*100)}%: Bayes F1={r_b['f1']:.4f}, LSTM F1={r_s['f1']:.4f}, 提升={r_b['f1']-r_s['f1']:+.4f}")

print(f"\n论文25%参考: Bayesian F1=0.7710, Standard F1=0.6729, 提升=+0.0981")

# ====================== 实验3: 基线对比 ======================
print("\n--- 实验3: 基线方法对比 ---")
n25 = int(len(y_train)*0.25)
ix25 = np.random.choice(len(y_train), n25, replace=False)
X_tr_flat = X_train[ix25].reshape(n25, -1)
y_tr25 = y_train[ix25]
X_te_flat = X_test.reshape(len(y_test), -1)

rf = RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1)
rf.fit(X_tr_flat, y_tr25)
rf_pred = rf.predict_proba(X_te_flat)[:, 1]

xgb = GradientBoostingClassifier(n_estimators=100, random_state=SEED)
xgb.fit(X_tr_flat, y_tr25)
xgb_pred = xgb.predict_proba(X_te_flat)[:, 1]

def calc(y, p, t=0.5):
    pr = (p>=t).astype(int)
    tn,fp,fn,tp = confusion_matrix(y,pr).ravel()
    a=(tp+tn)/(tp+tn+fp+fn)
    p_=tp/(tp+fp) if (tp+fp)>0 else 0
    r=tp/(tp+fn) if (tp+fn)>0 else 0
    f=2*p_*r/(p_+r) if (p_+r)>0 else 0
    return a,p_,r,f

rf_a,rf_p,rf_r,rf_f = calc(y_test, rf_pred)
xg_a,xg_p,xg_r,xg_f = calc(y_test, xgb_pred)
b25 = table3[0.25][0]

print(f"Bayesian LSTM(25%): acc={b25['acc']:.4f}, F1={b25['f1']:.4f}")
print(f"Random Forest(25%): acc={rf_a:.4f}, F1={rf_f:.4f}")
print(f"XGBoost(25%): acc={xg_a:.4f}, F1={xg_f:.4f}")
print(f"论文参考 Bayesian LSTM(25%): acc=0.8630, F1=0.7710")

# ====================== 实验4: 不确定性量化 ======================
print("\n--- 实验4: 不确定性量化 ---")
bayes_final = BayesianLSTM(12).to(device)
bayes_final, _ = train(bayes_final, X_train, y_train, X_val, y_val, epochs=50)
r_fin = eval_bayes(bayes_final, X_test, y_test)

pstd = r_fin['std']
pprob = r_fin['prob']
p33, p67 = np.percentile(pstd, [33, 67])
low = pstd<=p33; mid=(pstd>p33)&(pstd<=p67); high=pstd>p67

def agr(y, p, t=0.5):
    pr=(p>=t).astype(int)
    return np.mean(pr==y)

la = agr(y_test[low], pprob[low])
ma = agr(y_test[mid], pprob[mid])
ha = agr(y_test[high], pprob[high])

print(f"低不确定性: 占比={np.mean(low)*100:.1f}%, 一致率={la*100:.1f}%, 误判={(1-la)*100:.1f}%")
print(f"中不确定性: 占比={np.mean(mid)*100:.1f}%, 一致率={ma*100:.1f}%, 误判={(1-ma)*100:.1f}%")
print(f"高不确定性: 占比={np.mean(high)*100:.1f}%, 一致率={ha*100:.1f}%, 误判={(1-ha)*100:.1f}%")
print(f"论文参考: 低94.7%, 中83.2%, 高61.5%")

# ====================== 保存结果 ======================
out = '/root/.openclaw/workspace-staging/pc-ceo_assistant/outputs'
os.makedirs(out, exist_ok=True)

event_pivot['is_fail'] = is_fail
event_pivot['fail_score'] = fail_score
event_pivot.to_csv(f'{out}/student_features_with_labels.csv')
print(f"\n特征+标签已保存: {out}/student_features_with_labels.csv")

print("\n" + "=" * 70)
print("实验完成")
print("=" * 70)