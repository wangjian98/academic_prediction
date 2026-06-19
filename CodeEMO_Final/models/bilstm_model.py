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
        
        self.feature_embedding = nn.Linear(input_dim, hidden_dim)
        
        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )
        
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        if len(x.shape) == 2:
            x = x.unsqueeze(1)
        
        embedded = self.feature_embedding(x)
        lstm_out, _ = self.lstm(embedded)
        last_output = lstm_out[:, -1, :]
        output = self.fc(last_output)
        return output
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def create_bilstm(input_dim=46, hidden_dim=64, num_layers=2):
    return BiLSTMModel(input_dim=input_dim, hidden_dim=hidden_dim, num_layers=num_layers)
