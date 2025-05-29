import math
from typing import Iterable, List, Sequence


def tanh(x: float) -> float:
    # Stable tanh
    if x > 20:
        return 1.0
    if x < -20:
        return -1.0
    e2x = math.exp(2.0 * x)
    return (e2x - 1.0) / (e2x + 1.0)


class MLP:
    """
    Tiny feedforward neural network with one hidden layer (pure Python).

    Architecture defined by sizes: [input_dim, hidden_dim, output_dim]
    Weights are stored as flat list for GA compatibility.
    """

    def __init__(self, sizes: Sequence[int]):
        assert len(sizes) == 3, "MLP expects [in, hidden, out]"
        self.in_dim, self.hid_dim, self.out_dim = sizes
        self.W1 = [[0.0 for _ in range(self.in_dim)] for _ in range(self.hid_dim)]
        self.b1 = [0.0 for _ in range(self.hid_dim)]
        self.W2 = [[0.0 for _ in range(self.hid_dim)] for _ in range(self.out_dim)]
        self.b2 = [0.0 for _ in range(self.out_dim)]

    @staticmethod
    def num_params(sizes: Sequence[int]) -> int:
        in_d, h_d, o_d = sizes
        return in_d * h_d + h_d + h_d * o_d + o_d

    def load_from_vector(self, vec: Sequence[float]):
        expected = self.in_dim * self.hid_dim + self.hid_dim + self.hid_dim * self.out_dim + self.out_dim
        assert len(vec) == expected, f"Parameter size mismatch: expected {expected}, got {len(vec)}"
        idx = 0
        # W1
        for j in range(self.hid_dim):
            for i in range(self.in_dim):
                self.W1[j][i] = vec[idx]
                idx += 1
        # b1
        for j in range(self.hid_dim):
            self.b1[j] = vec[idx]
            idx += 1
        # W2
        for k in range(self.out_dim):
            for j in range(self.hid_dim):
                self.W2[k][j] = vec[idx]
                idx += 1
        # b2
        for k in range(self.out_dim):
            self.b2[k] = vec[idx]
            idx += 1

    def forward(self, x: Sequence[float]) -> List[float]:
        # Hidden layer
        h = [0.0 for _ in range(self.hid_dim)]
        for j in range(self.hid_dim):
            s = self.b1[j]
            row = self.W1[j]
            for i in range(self.in_dim):
                s += row[i] * x[i]
            h[j] = tanh(s)
        # Output layer (tanh)
        out = [0.0 for _ in range(self.out_dim)]
        for k in range(self.out_dim):
            s = self.b2[k]
            row = self.W2[k]
            for j in range(self.hid_dim):
                s += row[j] * h[j]
            out[k] = tanh(s)
        return out

