# Start with Iris Dataset here:
# https://www.kaggle.com/datasets/uciml/iris
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# if torch.cuda.is_available():
#    print('Cuda is available')

class Model(nn.Module):
    def __init__(self, in_features=4, h1=8, h2=9, out_features=3):
        super().__init__()
        # affine linear transformation  (y= x A^T + b)
        self.fc1 = nn.Linear(in_features, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.out = nn.Linear(h2, out_features)

    def forward(self, x):
        # define how values will be passed forward in the network
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = self.out(x)
        return x

model = Model()
# print(model.parameters)
dataframe = pd.read_csv('data.csv')
print(dataframe.tail())


# we have encoded string values to numbers for our model
dataframe['variety'] = dataframe['variety'].replace('Setosa', 0.0)
dataframe['variety'] = dataframe['variety'].replace('Versicolor', 1.0)
dataframe['variety'] = dataframe['variety'].replace('Virginica', 2.0)

X = dataframe.drop('variety', axis=1)
y = dataframe['variety']

# # Convert these to numpy arrays
X = X.values
y = y.values

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

X_train = torch.FloatTensor(X_train)
X_test = torch.FloatTensor(X_test)

y_train = torch.LongTensor(y_train)
y_test = torch.LongTensor(y_test)

criterion = nn.CrossEntropyLoss()

# lr = learning rate
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

# start training
epochs = 100
losses = []
for i in range(epochs):
    # Go forward
    y_pred = model.forward(X_train)

    # Measure the loss/error, gonna be high at first
    # computes the difference between predictions and actual labels.
    loss = criterion(y_pred, y_train)
    
    # Keep Track of our losses. detach disconnects it from tensor memory and converts it to a numpy object
    losses.append(loss.detach().numpy())

    # if i % 10 == 0:
        # print(f'Epoch: {i} and loss: {loss}')

    optimizer.zero_grad() # This is to ensure that we are not interesting in calculating gradient descent calculation right now
    loss.backward() # computes gradients for all weights.
    optimizer.step() # updates the weights based on the computed gradients.

# print(losses)
# # Graph it out!
# plt.plot(range(epochs), losses)
# plt.ylabel("loss/error")
# plt.xlabel('Epoch')
# plt.show()

# Evaluate Model on Test Data Set (validate model on test set)
with torch.no_grad():  # Basically turn off back propogation
  y_eval = model.forward(X_test) # X_test are features from our test set, y_eval will be predictions
  loss = criterion(y_eval, y_test) # Find the loss or error
  print(loss)

correct = 0
with torch.no_grad():
  for i, data in enumerate(X_test):
    y_val = model.forward(data)

    if y_test[i] == 0:
      x = "Setosa"
    elif y_test[i] == 1:
      x = 'Versicolor'
    else:
      x = 'Virginica'
    
    # print(f'{i+1}) {str(y_val)} \t {y_test[i]}')
    # print(f'{i+1}) {str(y_val)} \t {x} \t {y_val.argmax().item()} \t {y_test[i]}')

    if y_val.argmax().item() == y_test[i]:
      correct += 1
print(f'We got {correct} correct')

# At this point we have confidence that our model works
new_iris2 = torch.tensor([5.8, 2.6, 4.0, 1.2])

# with torch.no_grad():
#   print(model(new_iris2))

iris3 = torch.tensor([6.9, 3.2, 5.7, 2.3])
with torch.no_grad():
  print(model(iris3))

torch.save(model.state_dict(), 'iris_model.pt')