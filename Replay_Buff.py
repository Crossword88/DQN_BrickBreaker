import random
from collections import deque

class ReplayBuffer:
    """
    Память прошлых ходов. deque с maxlen сам выкидывает самое старое,
    когда память переполняется — вручную следить за размером не надо.
    """
    def __init__(self, capacity=50_000):
        self.memory = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)