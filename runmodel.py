import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

class Model(nn.Module):
  # Input layer (4 features of the flower) -->
  # Hidden Layer1 (number of neurons) -->
  # H2 (n) -->
  # output (3 classes of iris flowers)
  def __init__(self, in_features=4, h1=8, h2=9, out_features=3):
    super().__init__() # instantiate our nn.Module
    # here fc means fully connected - just a representation to tell that the layers are fully connected with each other
    # Linear means we are using affine linear transformation  (y= x A^T + b)
    self.fc1 = nn.Linear(in_features, h1)
    self.fc2 = nn.Linear(h1, h2)
    self.out = nn.Linear(h2, out_features)

  def forward(self, x):
    # relu = rectified linear unit
    x = F.relu(self.fc1(x))
    x = F.relu(self.fc2(x))
    x = self.out(x)

    return x
  

new_model = Model()
new_model.load_state_dict(torch.load('iris_model.pt'))

print(new_model.eval())

new_iris2 = torch.tensor([5.8, 2.6, 4.0, 1.2])
with torch.no_grad():
  print(new_model(new_iris2))