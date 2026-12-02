import torch.nn as nn

class DQN(nn.Module):
    """
    Обычный MLP: вход -> скрытый слой -> скрытый слой -> выход.
    Вход: вектор состояния (например 4 числа для CartPole).
    Выход: одно Q-значение на каждое возможное действие.
    """
    def __init__(self, state_size, action_size, hidden_size=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_size, hidden_size),
            nn.ReLU(),                              # активация — без неё сеть "схлопнется" в линейную (помнишь наш разговор?)
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, action_size),    # тут БЕЗ активации — нужны сырые Q-значения, не 0..1
        )

    def forward(self, x):
        return self.net(x)