"""
BiLSTM Model for Student Behavior Sequence Modeling
"""
import torch
import torch.nn as nn

class BiLSTMModel(nn.Module):
    """双向LSTM模型"""
    
    def __init__(self, input_dim=46, hidden_dim=64, num_layers=2, dropout=0.3):
        super(BiLSTMModel, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # 特征嵌入
        self.feature_embedding = nn.Linear(input_dim, hidden_dim)
        
        # Bi-LSTM层（双向）
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True  # 双向
        )
        
        # 输出层
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),  # *2 因为双向拼接
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        # x shape: (batch, seq_len, features) 或 (batch, features)
        if len(x.shape) == 2:
            x = x.unsqueeze(1)  # 添加序列维度
        
        # 特征嵌入
        embedded = self.feature_embedding(x)
        
        # Bi-LSTM
        lstm_out, _ = self.lstm(embedded)
        
        # 取最后一个输出（双向，所以是最后的正向+最先的反向）
        last_output = lstm_out[:, -1, :]
        
        # 全连接输出
        output = self.fc(last_output)
        return output
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def create_bilstm(input_dim=46, hidden_dim=64, num_layers=2):
    """创建BiLSTM模型"""
    model = BiLSTMModel(input_dim=input_dim, hidden_dim=hidden_dim, num_layers=num_layers)
    return model

if __name__ == "__main__":
    model = create_bilstm(46)
    print(f"BiLSTM parameters: {model.count_parameters()}")
    # 测试输入
    x = torch.randn(32, 10, 46)  # (batch, seq_len, features)
    output = model(x)
    print(f"Output shape: {output.shape}")
