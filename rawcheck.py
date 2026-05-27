import numpy as np
import torch
import pickle
from model import QuantLSTM
from config import *

X_test = np.load('data/AAPL_X_test.npy')
y_test = np.load('data/AAPL_y_test.npy')

model = QuantLSTM(input_size=X_test.shape[2], hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, dropout=DROPOUT)
model.load_state_dict(torch.load('models/AAPL_model.pth', weights_only=True))
model.eval()

with torch.no_grad():
    preds = model(torch.tensor(X_test, dtype=torch.float32)).numpy()

print('Raw preds (scaled):', preds[:5].flatten())
print('Raw actuals (scaled):', y_test[:5].flatten())