import torch
import torch.nn as nn
from typing import Type
class MLP(nn.Module):
    def __init__(
        self, 
        input_dim: int, 
        hidden_dims: list[int], 
        output_dim: int, 
        activation: Type[nn.Module] = nn.ReLU,  # Передаем класс активации
        dropout: float = 0.0
    ):
        super().__init__()
        # Собираем все размерности в один список
        dims = [input_dim] + hidden_dims + [output_dim]
        #Задаем линейные слои
        self.layers = nn.ModuleList([
            nn.Linear(dims[i], dims[i + 1]) 
            for i in range(len(dims) - 1)
        ])
        
        # Создаем отдельный экземпляр активации для каждого скрытого слоя
        self.activations = nn.ModuleList([
            activation() for _ in range(len(hidden_dims))
        ])
        
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Проходимся по слоям
        for layer, act in zip(self.layers[:-1], self.activations):
            x = act(layer(x))
            x = self.dropout(x)
            
        x = self.layers[-1](x)
        return x