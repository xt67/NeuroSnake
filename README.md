<h1 align="center">NeuroSnake</h1>
<p align="center"><strong>Double DQN · NumPy · PyTorch · Pygame</strong></p>
<p align="center"><a href="https://neurosnake-web.vercel.app"><b>Watch the agent ↗</b></a> · <a href="RESULTS.md">Training results</a></p>

![NeuroSnake game board and agent controls](https://github.com/user-attachments/assets/0a71ff0f-b6b5-429f-85b7-c846ff09c59d)

How long can a snake survive when it learns from its own moves? Train a Double DQN agent with NumPy or PyTorch, then watch it navigate a 12 × 12 board.

## One NumPy training run

Training games | Evaluation games | Mean score | Best score
---:|---:|---:|---:
500 | 100 | 23.24 | 42

## How the agent learns

Each move gives the agent another example of what happens when it turns or continues forward. Experience replay mixes past moves into training batches. A second network helps estimate how valuable the next state will be.

| Try this | What to look for |
| --- | --- |
| Watch a game | Notice how the agent approaches food when its own tail blocks the direct route. |
| Train with NumPy | Follow the forward pass and backpropagation in the project code. |
| Evaluate a checkpoint | Compare the average over many games with the best individual score. |

The scores above come from one training run. Your results will vary with exploration and initialization.

## Play locally

```sh
python -m pip install -r requirements.txt
python -m neurosnake play
```

## Train and replay

```sh
python -m neurosnake train --backend numpy --games 500
python -m neurosnake play --model artifacts/numpy/model.npz
```


Evaluate the saved model over 100 games before comparing it with another run.

```sh
python -m neurosnake evaluate --model artifacts/numpy/model.npz --games 100
```

For the optional PyTorch backend, install PyTorch separately and use `--backend torch` with a separate output folder.
