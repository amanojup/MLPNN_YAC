# -*- coding: utf-8 -*-
"""
Created on Tue Aug 27 21:45:15 2025

@author: MANOJ KUMAR
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Jun  1 11:16:43 2021

@author: Tamirat Temesgen Dufera
"""

"""
Experiment for comparing the performance of the network as a function of the number of neurons.
The code is for a system of differential equations with two unknowns. 
"""

# Import necessary packages
import seaborn as sns
import modelnn
from torch.utils.data import Dataset, DataLoader
from scipy.special import gamma
import matplotlib.pyplot as plt
import numpy as np
import torch
import time
sns.set_style('whitegrid')
   
np.random.seed(0)                      # to obtain a consistent solution
                

def g(x):
    """Concrete example function"""
    return x + 1

def d(x, k, beta, n):
    """Computes the d function as described"""
    result = 0
    for l in range(5):
        term = (((-1) ** n) * gamma(k + 1)) / (gamma(k + beta + 1 + n * (beta + 1)))
        term *= x ** (((n + 1) * (beta + 1)) + k)
        result += term
    return result

def f(x, a_value, n=3):
    """
    Left formula, Df(x) : spde
    :param x: float, x value
    :param a_value: train args
    :param n: a_{j}, j=1,2,...,n
    """
    error = torch.zeros(1)
    for idx, xx in enumerate(x):
        total_value = 0
        for i in range(n + 1):
            total_value += a_value[i] * d(xx, i, 2, 5)

        for i in range(n + 1):
            total_value += a_value[i] * d(xx, i, 1.5, 5)

        for i in range(n + 1):
            total_value += a_value[i] * xx ** i

        g_result = g(xx)
        er = (total_value - g_result) ** 2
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
   
# Parameters
data_nums = 11
lr = 0.001

input_param = data_nums
output_param = 4

# Training parameters
n_iter_max = 1500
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

fig2 = plt.figure(figsize=(8,10))
#fig2 = plt.fig2(figsize=(20,40))
H1 = [17, 75, 120]
H2 = [17, 75, 120]
H3 = [17, 75, 120]

for h1 in range(0, len(H1)):
    for h2 in range(0, len(H2)):
        for h3 in range(0, len(H3)):
            tic = time.time()
            model = modelnn.MyNet2(input_param, H1[h1],H2[h2], output_param)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            model = model.float()

            losses = []
            epoch = []

            for iter_n in range(n_iter_max):
                for i, data in enumerate(train_loader, 0):
                    data = data.view(-1, input_param)  # Ensure data has correct shape
                    a_value = model(data)
                    a_value = a_value.squeeze()  # Flatten if necessary
                    loss = f(data.squeeze(), a_value, n=output_param - 1)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()


                if iter_n % 10 == 0:
                    print("iter-->", iter_n, "loss-->", loss.item())
                    losses.append(loss.item())
                    epoch.append(iter_n)
            toc = time.time()
            print("time : " + str((toc-tic))+ "s")
            # Plot the batch losses
            plt.plot(epoch, losses, label='$[n_{h1},n_{h2},n_{h3}]$ ='+str([H1[h1],H2[h2],H3[h3]]) + ', cost = ' + str(round(losses[-1], 4)) + ', time = ' + str(round((toc-tic),2)) + ' s')
plt.legend(loc='upper right')
plt.title("Three Hidden Layer" )
plt.xlabel("Number of Iterations")
plt.ylabel("Cost")
plt.grid(True)
plt.savefig('1vs23.eps')
plt.show()
