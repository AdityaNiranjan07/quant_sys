import numpy as np
from backtest import get_predictions

predictions, actuals = get_predictions("AAPL")
print("Actual prices   :", actuals[:5])
print("Predicted prices:", predictions[:5])
print("Actual (end)    :", actuals[-5:])
print("Predicted (end) :", predictions[-5:])