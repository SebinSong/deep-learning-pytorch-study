import numpy as np
import matplotlib.pyplot as plt

def fx(x):
  return 3*x**2 - 3*x + 4

def dfx(x):
  return 6*x - 3

x = np.linspace(-5, 5, 2001)

local_min = np.random.choice(x, 1)
learning_rate = .005
training_epochs = 100
trajectories = np.zeros((training_epochs, 3))

for i in range(training_epochs):
  grad = dfx(local_min)
  local_min -= learning_rate * grad
  trajectories[i, :] = local_min.item(), fx(local_min).item(), dfx(local_min).item()

def plot_funcs():
  fig, ax = plt.subplots(1, 3, figsize=(14, 4))

  ax[0].plot(x, fx(x), x, dfx(x))
  ax[0].plot(trajectories[:, 0], trajectories[:, 1], 'ro-')
  ax[0].set_xlim(x[[0, -1]])
  ax[0].grid()
  ax[0].set_xlabel('x')
  ax[0].set_ylabel('f(x)')
  ax[0].legend(['y', 'dy', 'GD'])

  ax[1].plot(range(training_epochs), trajectories[:, 1], 'o-')
  ax[1].set_xlabel('Epoch')
  ax[1].set_ylabel('Local minimum')
  ax[1].set_title(f'Final estimated minimum: {trajectories[training_epochs - 1, 1]:.5f}')

  ax[2].plot(range(training_epochs), trajectories[:, 2], 'o-')
  ax[2].set_xlabel('Epoch')
  ax[2].set_ylabel('Gradient')
  ax[2].set_title(f'Final estimated minimum: {trajectories[training_epochs - 1, 2]:.5f}')
  plt.show()

plot_funcs()
