"""
Mamba-SSM (Selective State Space Model) for Student Behavior Modeling
Based on: "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"

核心创新：参数A, B, C由输入动态计算，实现选择性记忆
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from einops import repeat

class SiLU(nn.Module):
    """SiLU (Sigmoid Linear Unit) / Swish activation"""
    def forward(self, x):
        return x * torch.sigmoid(x)

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization"""
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))
    
    def forward(self, x):
        output = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * output

class S6Block(nn.Module):
    """
    S6: Selective State Space Model核心机制
    
    关键创新：参数A, B, C由输入动态计算（选择机制）
    - A(x): 决定历史状态该保留多少
    - B(x): 决定当前输入有多重要
    - C(x): 决定输出时该关注什么状态
    """
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.d_inner = int(expand * d_model)
        
        # 输入投影
        self.input_proj = nn.Linear(d_model, self.d_inner)
        
        # 局部卷积分支
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=self.d_inner
        )
        
        # SSM参数投影（SELECTIVE - 由输入计算）
        self.dt_rank = math.ceil(self.d_inner / 16) if self.d_inner > 16 else self.d_inner
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        
        # dt初始化（对数空间）
        self.dt_init = nn.Parameter(torch.empty(self.dt_rank))
        nn.init.uniform_(self.dt_init, -1.0, 0.0)
        
        # A矩阵（状态转移）
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32),
            'n -> d n', d=self.d_inner
        ).clone()
        A = A.log()
        self.A = nn.Parameter(A)
        
        # D项（跳跃连接）
        self.D = nn.Parameter(torch.ones(self.d_inner))
        
        # 输出投影
        self.output_proj = nn.Linear(self.d_inner, d_model, bias=False)
        self.act = SiLU()
    
    def selective_scan(self, x, dt, A, B, C, D):
        """
        并行选择性扫描算法
        """
        batch, seq_len, d_inner = x.shape
        d_state = A.shape[1]
        
        # 离散化dt
        dt = F.softplus(dt)
        
        # 离散化A和B
        dt_expanded = dt.unsqueeze(-1)
        A_expanded = A.unsqueeze(0).unsqueeze(0)
        dA = torch.exp(dt_expanded * A_expanded)
        
        B_expanded = B.unsqueeze(2)
        dt_expanded2 = dt.unsqueeze(-1)
        dB = dt_expanded2 * B_expanded
        
        # 扫描计算
        h = torch.zeros(batch, d_inner, d_state, dtype=x.dtype, device=x.device)
        ys = []
        
        for t in range(seq_len):
            h = dA[:, t] * h + dB[:, t] * x[:, t].unsqueeze(-1)
            y = torch.bmm(h, C[:, t].unsqueeze(-1)).squeeze(-1)
            ys.append(y)
        
        y = torch.stack(ys, dim=1)
        y = y + x * D
        
        return y
    
    def forward(self, x):
        batch, seq_len, d_model = x.shape
        
        # 输入投影
        x_inner = self.input_proj(x)
        
        # 局部卷积
        x_conv = x_inner.transpose(1, 2)
        x_conv = self.conv1d(x_conv)[:, :, :seq_len]
        x_conv = x_conv.transpose(1, 2)
        x_conv = self.act(x_conv)
        
        # 选择性SSM参数
        x_flat = x_conv.reshape(-1, self.d_inner)
        x_params = self.x_proj(x_flat)
        
        dt, B_seq, C_seq = torch.split(
            x_params,
            [self.dt_rank, self.d_state, self.d_state],
            dim=-1
        )
        
        dt = dt.reshape(batch, seq_len, self.dt_rank)
        B_seq = B_seq.reshape(batch, seq_len, self.d_state)
        C_seq = C_seq.reshape(batch, seq_len, self.d_state)
        
        # dt投影到d_inner
        if self.dt_rank < self.d_inner:
            dt_padded = torch.zeros(batch, seq_len, self.d_inner, device=dt.device, dtype=dt.dtype)
            dt_padded[:, :, :self.dt_rank] = dt
            dt = dt_padded
        elif self.dt_rank > self.d_inner:
            dt = dt[:, :, :self.d_inner]
        
        # 选择性扫描
        y = self.selective_scan(x_conv, dt, self.A, B_seq, C_seq, self.D)
        
        # 输出投影
        y = self.output_proj(y)
        
        return y

class MambaBlock(nn.Module):
    """单Mamba块 + 残差连接"""
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.mixer = S6Block(d_model, d_state, d_conv, expand)
        self.norm = RMSNorm(d_model)
    
    def forward(self, x):
        return self.mixer(self.norm(x)) + x

class MambaModel(nn.Module):
    """
    Mamba模型用于学业风险预测
    
    特点:
    - 选择性状态空间机制
    - 线性时间复杂度O(N)
    - 长期依赖建模能力
    """
    def __init__(
        self,
        input_dim=46,
        d_model=64,
        n_layers=6,
        d_state=16,
        d_conv=4,
        expand=2,
        dropout=0.2
    ):
        super().__init__()
        
        # 输入投影
        self.input_proj = nn.Linear(input_dim, d_model)
        
        # Mamba块堆叠
        self.layers = nn.ModuleList([
            MambaBlock(d_model, d_state, d_conv, expand)
            for _ in range(n_layers)
        ])
        
        self.final_norm = RMSNorm(d_model)
        
        # 输出层
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # x shape: (batch, seq_len, features) 或 (batch, features)
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        
        # 输入投影
        x = self.input_proj(x)
        
        # Mamba编码
        for layer in self.layers:
            x = layer(x)
        
        x = self.final_norm(x)
        
        # 序列聚合
        pooled = x.mean(dim=1)
        
        # 输出
        output = self.fc(pooled)
        return output
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def create_mamba(
    input_dim=46,
    d_model=64,
    n_layers=6,
    d_state=16
):
    """创建Mamba模型"""
    model = MambaModel(
        input_dim=input_dim,
        d_model=d_model,
        n_layers=n_layers,
        d_state=d_state
    )
    return model

if __name__ == "__main__":
    model = create_mamba(46)
    print(f"Mamba parameters: {model.count_parameters()}")
    # 测试输入
    x = torch.randn(32, 10, 46)  # (batch, seq_len, features)
    output = model(x)
    print(f"Output shape: {output.shape}")
