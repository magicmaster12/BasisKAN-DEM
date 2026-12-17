import torch
import torch.nn as nn


class ChebyKANLayer(nn.Module):
    def __init__(self, input_dim, output_dim, degree):
        super().__init__()

        self.input_dim = input_dim
        self.output_dim = output_dim
        self.degree = degree

        self.coefficients = nn.Parameter(
            torch.empty(input_dim, output_dim, degree + 1)
        )

        nn.init.normal_(self.coefficients,mean=0.0,std=1.0 / (input_dim * (degree + 1)))

    def forward(self, x):
        x = x.reshape(-1, self.input_dim)
        x = torch.tanh(x)

        values = [torch.ones_like(x)]

        if self.degree >= 1:
            values.append(x)

        for n in range(2, self.degree + 1):
            values.append(
                2.0 * x * values[-1] - values[-2]
            )

        chebyshev_values = torch.stack(values, dim=-1)

        output = torch.einsum(
            "bid,iod->bo",
            chebyshev_values,
            self.coefficients
        )

        return output.reshape(-1, self.output_dim)


class ChebyKAN(nn.Module):
    def __init__(self, layers, degree):
        super().__init__()

        self.layers = nn.ModuleList([
            ChebyKANLayer(
                layers[i],
                layers[i + 1],
                degree
            )
            for i in range(len(layers) - 1)
        ])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class ChebyPINN(nn.Module):
    def __init__(self, layers, degree):
        super().__init__()
        self.model = ChebyKAN(layers, degree)

    def forward(self, x):
        return self.model(x)