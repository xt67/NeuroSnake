<h1 align="center">NeuroSnake</h1>
<p align="center"><a href="https://neurosnake-web.vercel.app"><b>Watch the agent ↗</b></a> · <a href="RESULTS.md">Training results</a></p>

![NeuroSnake game board and agent controls](https://github.com/user-attachments/assets/0a71ff0f-b6b5-429f-85b7-c846ff09c59d)

How long can a snake survive when it learns from its own moves? Train a Double DQN agent with NumPy or PyTorch, then watch it navigate a 12 × 12 board.

### One NumPy training run

Training games | Evaluation games | Mean score | Best score
---:|---:|---:|---:
500 | 100 | 23.24 | 42

### Play locally

```sh
python -m pip install -r requirements.txt
python -m neurosnake play
```

### Train and replay

```sh
python -m neurosnake train --backend numpy --games 500
python -m neurosnake play --model artifacts/numpy/model.npz
```
