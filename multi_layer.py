from torch import nn

m=3
n=4

model = nn.Sequential(
    nn.Linear(m,n),
    nn.ReLU,
    nn.Linear(n,2)
)

print(model)


""" 

    loss function: 

    torch.nn.functional.cross_entropy(predicted, y)  // binary cross entrpy
    torch.nn.functional.mse_loss(predicted, y) // mean squared
"""