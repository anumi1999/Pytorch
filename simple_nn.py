import torch
import torch.nn as nn

class MyDenseLayer(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(MyDenseLayer, self).__init__()

        self.W = nn.Parameter(torch.randn(input_dim, output_dim, requires_grad=True))
        self.B = nn.Parameter(torch.randn(1, output_dim, requires_grad=True))
    
    def feedFoward(self, input):
        z = torch.matmul(input, self.W) + self.B
        output = torch.sigmoid(z)

        return output
    
""" for dense layers:
    pytorch has something like:
    nn.Linear(in_features=m, out_features = 2)  

    in_features = input size
    out_features = classes/ output size

 """

def main():
    layer = MyDenseLayer(3, 2)
    input_tensor = torch.tensor([[2.0, 4.0, 1.0]])  # shape [1, 3]
    output = layer.feedFoward(input_tensor)
    print(output)

if __name__ == '__main__':
    main()
