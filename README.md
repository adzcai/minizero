# minizero

Implementations of a few reinforcement learning algorithms in [PureJaxRL](https://github.com/luchris429/purejaxrl) style.
These rely on either a GRU or S5 recurrent model (see [structured state space models for in-context RL](https://github.com/luchris429/popjaxrl)).

- [PPO](./ppo_rnn.py)
- [AlphaZero (online)](./alphazero_online.py)
- [AlphaZero (unplugged)](./alphazero_unplugged.py)
- [MuZero (online)](./muzero_online.py)
- [MuZero (unplugged)](./muzero_unplugged.py)

All of these support [multitask preplay](https://arxiv.org/abs/2507.05561),
a model-based strategy for multitask RL that starts in the middle of a trajectory,
conditions on a different goal than the one being pursued,
rolls out a few steps,
and then learns from it by bootstrapping.

These are based on the PPO implementation in [xland-minigrid](https://github.com/dunnolab/xland-minigrid/blob/main/training/train_single_task.py)
which is in turn based on that of [PureJaxRL](https://github.com/luchris429/purejaxrl/blob/main/purejaxrl/ppo_rnn.py).

# Installation

```python
uv sync
```

# Jax

See [this list of Jax resources](https://github.com/luchris429/purejaxrl/blob/main/RESOURCES.md)
