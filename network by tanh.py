import numpy as np

np.random.seed(42)

x = np.array([[0.6],
              [0.8]])

W1 = np.random.uniform(-0.5, 0.5, (2, 2))   
W2 = np.random.uniform(-0.5, 0.5, (1, 2))   

b1 = 0.5
b2 = 0.7

def tanh(x):
    return np.tanh(x)

z1 = np.dot(W1, x) + b1
a1 = tanh(z1)

z2 = np.dot(W2, a1) + b2
output = tanh(z2)

print("W1 =\n", W1)
print("\nW2 =\n", W2)
print("\nHidden layer output =\n", a1)
print("\nFinal Output of the Network =\n", output)