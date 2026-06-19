"""
LSTM Model for Student Behavior Sequence Modeling
"""
import torch
import torch.nn as nn

class LSTMModel(nn.Module):
    """单向LSTM模型"""
    
    def __init__(self, input_dim=46, hidden_dim=64, num_layers=2, dropout=0.3):
        super(LSTMModel, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # 特征嵌入
        self.feature_embedding = nn.Linear(input_dim, hidden_dim)
        
        # LSTM层（单向）
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False  # 单向LSTM
        )
        
        # 输出层
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # x shape: (batch, seq_len, features) 或 (batch, features)
        if len(x.shape) == 2:
            x = x.unsqueeze(1)  # 添加序列维度
        
        # 特征嵌入
        embedded = self.feature_embedding(x)
        
        # LSTM
        lstm_out, _ = self.lstm(embedded)
        
        # 取最后一个输出
        last_output = lstm_out[:, -1, :]
        
        # 全连接输出
        output = self.fc(last_output)
        return output
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def create_lstm(input_dim=46, hidden_dim=64, num_layers=2):
    """创建LSTM模型"""
    model = LSTMModel(input_dim=input_dim, hidden_dim=hidden_dim, num_layers=num_layers)
    return model

if __name__ == "__main__":
    model = create_lstm(46)
    print(f"LSTM parameters: {model.count_parameters()}")
    # 测试输入
    x = torch.randn(32, 10, 46)  # (batch, seq_len, features)
    output = model(x)
    print(f"Output shape: {output.shape}")
