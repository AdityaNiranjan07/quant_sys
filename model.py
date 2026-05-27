import torch
import torch.nn as nn

class QuantLSTM(nn.Module):
    def __init__(self, input_size, hidden_size=128, num_layers=3, 
                 dropout=0.3, output_size=1):
        super(QuantLSTM, self).__init__()

        self.hidden_size = hidden_size
        self.num_layers  = num_layers

        # Main LSTM stack
        self.lstm = nn.LSTM(
            input_size  = input_size,
            hidden_size = hidden_size,
            num_layers  = num_layers,
            batch_first = True,
            dropout     = dropout
        )

        # Attention mechanism — focuses on important time steps
        self.attention = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
            nn.Softmax(dim=1)
        )

        # Output layers
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, output_size)
        )

    def forward(self, x):
        h0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)
        c0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size)

        # LSTM output
        lstm_out, _ = self.lstm(x, (h0, c0))

        # Attention weights
        attn_weights = self.attention(lstm_out)
        context = torch.sum(attn_weights * lstm_out, dim=1)

        # Final prediction
        out = self.fc(context)
        return out