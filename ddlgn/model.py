import torch
import torch.nn as nn

class DDLGNLayer(nn.Module):
  def __init__(self, n_neurons):
    super().__init__()
    self.n_neurons = n_neurons
    self.weights = nn.Parameter(torch.randn(n_neurons, 16))
    self.softmax = nn.Softmax(dim=1)

  #a, b are tensors of shape [batch_size, n_neurons]
  #for every image, each neuron has an a and b from prev layer
  @staticmethod
  def f_lookup(idx: int, a, b):
    match idx: 
      case 0:
        return torch.zeros_like(a)
      case 1: 
        return a * b
      case 2:
        return a - (a*b)
      case 3: 
        return a
      case 4: 
        return b - (a*b)
      case 5:
        return b
      case 6:
        return a+b - (2 * a * b)
      case 7:
        return a+b - (a * b)
      case 8:
        return 1 - (a+b - (a*b))
      case 9:
        return 1 - (a+b - (2*a*b)) 
      case 10:
        return 1 - b
      case 11: 
        return 1 - b + (a*b)
      case 12:
        return 1 - a
      case 13: 
        return 1 - a + (a*b)
      case 14: 
        return 1 - (a * b)
      case 15:
        return torch.ones_like(a)

  def forward(self, a, b): 
    self.distribution = self.softmax(self.weights) #(n_neurons, 16)
    f_outputs = [self.f_lookup(i, a, b) for i in range(16)]
    f_stacked = torch.stack(f_outputs, dim=-1) #(batch_size, n_neurons, 16)
    weighted = self.distribution * f_stacked
    weighted_sum = torch.sum(weighted, dim=-1) #this is z = \sum p_i \cdot f_i(a, b)
    return weighted_sum

class DDLGN(nn.Module):
  def __init__(self, n_layers, n_neurons, input_size):
    super().__init__()
    self.n_layers = n_layers
    self.n_neurons = n_neurons
    self.layers = nn.ModuleList([DDLGNLayer(n_neurons) for _ in range(n_layers)])

    prev_n = input_size
    for i in range(n_layers):
      #Every neuron in layer l+1 receives input from 2 randomly chosen neurons in layer l
      #We can simply create random permutations along the last dimension of z, but with repetitions allowed 
      idxs_a = torch.randint(0, prev_n, (n_neurons,))
      idxs_b = torch.randint(0, prev_n, (n_neurons,))
      #Freeze random connections at init
      self.register_buffer(f"idxs_a_{i}", idxs_a)
      self.register_buffer(f"idxs_b_{i}", idxs_b)
      prev_n = n_neurons
  
  def forward(self, z):
    for i, layer in enumerate(self.layers):
      idxs_a = getattr(self, f"idxs_a_{i}")
      idxs_b = getattr(self, f"idxs_b_{i}")
      a = z[:, idxs_a]
      b = z[:, idxs_b]
      z = layer(a, b)
    return z