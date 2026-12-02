# DQN_BrickBreaker

A Deep Q-Network agent that learns to play **Google Block Breaker** in the browser. It sees the game only through screen capture: YOLO detects the ball and the paddle, and the agent controls the paddle with keyboard presses.

> Status: work in progress.

## How it works

```
screen capture (mss) → YOLO (ball, paddle) → state vector → DQN → key press (left / right / stop)
                     ↘ pixel colors → brick states → reward
```

1. **Vision.** A YOLO26s model finds the ball and the paddle on every captured frame.
2. **State.** The network gets 5 normalized numbers:
   `ball_x`, `ball_y`, `ball_dx`, `ball_dy`, `paddle_x`
   (coordinates divided by 1000, velocities clipped and divided by 50).
3. **Bricks.** Instead of detecting ~30 bricks with YOLO, the game field is split into 28 cells and each cell is checked by pixel color. This gives the number of broken bricks for the reward.
4. **Actions.** 3 discrete actions: move left, move right, stop.
5. **Reward.** Points for broken bricks, penalty when the ball falls below the paddle, micropoints for moments when paddle_x and ball_x are close.

## Network and training

| Parameter | Value |
|---|---|
| Architecture | MLP 5 → 64 → 64 → 3 |
| Algorithm | DQN with target network |
| Optimizer | Adam, lr = 1e-3 |
| Loss | MSE |

## Requirements

- Windows (uses `pydirectinput` for key presses)
- Python 3.10+
