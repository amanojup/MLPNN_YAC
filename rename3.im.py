# -*- coding: utf-8 -*-
"""
Created on Mon Nov 11 00:27:39 2025

@author: MANOJ KUMAR
"""

from torch.utils.data import Dataset, DataLoader
from scipy.special import gamma
from torch import nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import torch

# set random seed
np.random.seed(42)
torch.manual_seed(42)

def g(x):
    '''
    inputs
        :param x: float, x value
    return
        concrete example functions value
    e.x.
    ===================
    x + 1
    '''
    return x**4

def h(x):
    '''
    inputs
        :param x: float, x value
    return
        concrete example functions value
    e.x.
    ===================
    x + 1
    '''
    return x**2

def d(x, k, beta, n_max):
    """Computes the d function as described"""
    if i < np.ceil(beta):
        return 0.0
    term = 0
    for n in range(n_max):
        term += (((-1) ** n) * gamma(k + 1)) / (gamma(k + beta + 1 + n * (beta + 1)))* x ** (((n + 1) * (beta + 1)) + k)
    return term

def f(x, a_value, n=3):
    '''
    left formula, Df(x) : spde
    inputs
        :param x: float, x value
        :param a_value: train args
        :param n:  a_{j}, j=1,2,...,n
    '''
    global lambda_v
    # artificially set parameters
    lambda_v = 0.88

    error = torch.zeros(1)
    for idx, xx in enumerate(x): 
        total_value = 0
        total_value1 = 0
        for i in range(n+1):
            total_value += a_value[i] * d(xx, i, 3, 20)
        for i in range(n+1):
            total_value += a_value[i] * d(xx, i, 2.5, 20)
        for i in range(n+1):
            total_value1 += a_value[i] * (xx) **i
        total_value =  total_value1**2 +   total_value 
        g_result = g(xx)

        er = (total_value - g_result) ** 2 + lambda_v * (a_value[0] - 0) ** 2 + lambda_v * (a_value[1] - 0) ** 2  #+ lambda_v * (a_value[2] - 2) ** 2  
        error += er

    return torch.sqrt(error / (len(x) + 1))

class DataSet(Dataset):
    def __init__(self, sample_list):
        self.len = len(sample_list)
        self.data = torch.tensor(np.array(sample_list, np.float32))

    def __getitem__(self, index):
        return self.data[index]

    def __len__(self):
        return self.len

# ANN
class MyNet3(nn.Module):
    def __init__(self, input_param, n_h1, n_h2, n_h3, output_param):
        super(MyNet3, self).__init__()
        self.linear0 = nn.Linear(input_param, n_h1, bias=True)
        self.linear1 = nn.Linear(n_h1, n_h2, bias=True)
        self.linear2 = nn.Linear(n_h2, n_h3, bias=True)
        self.linear3 = nn.Linear(n_h3, output_param, bias=True)

    def forward(self, x):
        x = self.linear0(x)
        x = F.relu(x)
        x = self.linear1(x)
        x = F.relu(x)
        x = self.linear2(x)
        x = F.dropout(x, p=0.01)
        x = F.relu(x)
        x = self.linear3(x)
        return x

# Parameters
data_nums = 11
lr = 0.001

input_param = data_nums
n_h1 = 10
n_h2 = 120
n_h3 = 17
output_param = 4

# Training parameters
n_iter_max = 10000
x = np.linspace(0, 1, data_nums)
y = g(x)

x_tensor = torch.tensor(x, dtype=torch.float32)
y_tensor = torch.tensor(y, dtype=torch.float32)

dataset = DataSet(x)

train_loader = DataLoader(
    dataset=dataset,
    batch_size=data_nums,
    shuffle=True,
    num_workers=0
)

model = MyNet3(input_param, n_h1, n_h2, n_h3, output_param)
optimizer = torch.optim.Adam(model.parameters(), lr=lr)
model = model.float()

for iter_n in range(n_iter_max):
    for i, data in enumerate(train_loader, 0):
        data = data.view(-1, input_param)  # Ensure data has correct shape
        a_value = model(data)
        a_value = a_value.squeeze()  # Flatten if necessary
        loss = f(data.squeeze(), a_value, n=output_param - 1)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    if (iter_n) % 10 == 0:
        print("iter-->", iter_n, "loss-->", loss.item())

# Evaluation
print(a_value)
print(x_tensor)

total_values = []
g_values = []

for xx in x:
    total_value = 0
    for i in range(output_param):
        total_value += a_value[i].item() * xx ** i
    total_values.append(total_value)
    g_values.append(h(xx))
    
errora = abs(np.array(total_values)-np.array(g_values))

plt.figure(figsize=(10, 6))
plt.plot(x, total_values, label='Model Results', color='blue')
plt.plot(x, g_values, label='Exact Solution', color='red', linestyle='--')
plt.title('Exact Solution vs Model Results')
plt.legend()
plt.grid(True)
plt.savefig('YACExS3.eps')
plt.show()
plt.figure(figsize=(10, 6))
plt.plot(x, errora, label='Error', color='blue')
plt.title('Absolute Error: Comparing Exact Solution and Model Results')
plt.legend()
plt.grid(True)
plt.savefig('YACExE3.eps')
plt.show()