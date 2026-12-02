import random
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import threading
import winsound

import os
import pyautogui
import cv2
import mss

from DQN_Network import DQN
from Showing import NetViz
from Replay_Buff import ReplayBuffer
from ultralytics import YOLO
from collections import Counter

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Устройство:", device)

# ---------- Переменные для Yolo ----------

screen_w, screen_h = pyautogui.size()
center_x, center_y = screen_w // 2, screen_h // 2
CAP_WIDTH, CAP_HEIGHT = 1000, 1000
monitor = {
    "top": max(0, center_y - CAP_HEIGHT // 2),
    "left": max(0, center_x - CAP_WIDTH // 2),
    "width": CAP_WIDTH,
    "height": CAP_HEIGHT
}

yolo_model_path = r"YOLO_best.pt"	 #originally used the .engine version of neuro model (YOLOv26s)

CONF = 0.8
IMGSZ = 640

TARGET_BALL = 1     #sometimes classes are changing (thank weird system of LS)
TARGET_WALL = 0

ball = {'x': 0, 'y': 0}
wall = 0
dx, dy = 0, 0

# ---------- Гиперпараметры ----------
EPISODES        = 5000
BATCH_SIZE      = 64
GAMMA           = 0.99
LR              = 1e-3
EPSILON_START   = 1.0
EPSILON_MIN     = 0.05
EPSILON_DECAY   = 0.996
SYNC_EVERY      = 500
MEMORY_CAPACITY = 50_000
#TRAIN = False


# ---------- Среда и сети ----------

state_size  = 5     #first layer of the nn. For bricks (ball's x,y; difference of ball's x,y from prev frame; platform x)
action_size = 3     #for bricks (left; right; stop)

main_net = DQN(state_size, action_size).to(device)
target_net = DQN(state_size, action_size).to(device)

if os.path.exists("DQN_best.pt"):				#if you want to use pretrained model
    main_net.load_state_dict(torch.load("DQN_best.pt"))	
    target_net.load_state_dict(main_net.state_dict())
    print("model  loaded")


target_net.load_state_dict(main_net.state_dict())

optimizer = optim.Adam(main_net.parameters(), lr=LR)
loss_fn   = nn.MSELoss()
memory    = ReplayBuffer(MEMORY_CAPACITY)

epsilon = 0.8		#chance of random moves (bigger - better for training start from zero)
best_reward = -1


def choose_action(state):
    if random.random() < epsilon:
        return random.randint(0, 2)
    with torch.no_grad():
        state_t = torch.tensor(state, dtype=torch.float32, device = device).unsqueeze(0)
        return main_net(state_t).argmax().item()


def train_step():
    if len(memory) < BATCH_SIZE:
        return
    batch = memory.sample(BATCH_SIZE)
    states, actions, rewards, next_states, dones = zip(*batch)

    states = torch.tensor(np.array(states), dtype=torch.float32, device=device)
    actions = torch.tensor(actions, dtype=torch.int64, device=device)
    rewards = torch.tensor(rewards, dtype=torch.float32, device=device)
    next_states = torch.tensor(np.array(next_states), dtype=torch.float32, device=device)
    dones = torch.tensor(dones, dtype=torch.float32, device=device)

    current_q = main_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)
    with torch.no_grad():
        max_next_q = target_net(next_states).max(dim=1)[0]
        target_q = rewards + GAMMA * max_next_q * (1 - dones)

    loss = loss_fn(current_q, target_q)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()


reward = 0
terminated = False
total_reward = 0
games_lost = 0
study_stop = False
episodes = 0
saved = 0
frame = None
high_ball = 0
lose = False
catches = 0          # растёт в потоке point_counting
best_avg = -1

actions_log = Counter()     #counting of actions

# # ---------- Главный цикл обучения ----------
# from collections import Counter

def state_maker():
    return [ball['x'] / 1000,
            ball['y'] / 1000,
            float(max(-1, min(1, int(dx) / 50))),	#reduced cuz of math problems. It's hard for NN to see patterns when parametrs are for example (324, 111, 7, 12, 640)
            float(max(-1, min(1, int(dy) / 50))),
            wall / 1000]

def study():
    global reward, total_reward, epsilon, best_reward, terminated, study_stop, actions_log, episodes, saved, best_avg, catches

    steps = 0
    episode = 0
    while saved < 8:
        episodes = episode
        state = state_maker()
        #print(f"USA: {state}")
        total_reward = 0
        done = False
        terminated = False

        while not done:
            reward = 0
            action = choose_action(state)

            if (action == 0):
                pyautogui.keyUp('right')
                pyautogui.keyDown('left')
            if (action ==  1):
                pyautogui.keyUp('left')
                pyautogui.keyDown('right')
            if (action ==  2):
                pyautogui.keyUp('right')
                pyautogui.keyUp('left')

            steps += 1
            actions_log[action] += 1
            # if actions_log[action] % 10 == 0:
            #     print(actions_log)

            next_state = state_maker()      #Got a problem here once, stuff like [ball['x'], ball['y'], dx, dy, wall] instead of state_maker()
            done = terminated

            memory.push(state, action, reward, next_state, done)
            state = next_state
            total_reward += reward

             train_step()


            if steps % SYNC_EVERY == 0:
                target_net.load_state_dict(main_net.state_dict())

        # if episode % 50 == 0 and episode != 0:
        #     avg = catches / 50
        #     catches = 0
        #     if avg > best_avg:
        #         best_avg = avg
        #         torch.save(main_net.state_dict(), "trained_model_best.pt")		#saving of model
        #         saved += 1
        #     torch.save(main_net.state_dict(), "trained_model_last.pt")


        epsilon = max(EPSILON_MIN, epsilon * EPSILON_DECAY)

        if total_reward > best_reward:
            best_reward = total_reward

        print(f"Эпизод {episode:4d} | награда {total_reward:6.1f} | рекорд {best_reward:6.1f} | epsilon {epsilon:.3f} | шагов {steps}")

        episode += 1

    print(f"Готово. Лучшая модель (награда {best_reward:.0f}) сохранена в trained_model.pt")
    study_stop = True


BRICKS = np.array([
    [(685,288), (765,288), (845,288), (925,288), (1005,288), (1085,288), (1165,288)],
    [(685,333), (765,333), (845,333), (925,333), (1005,333), (1085,333), (1165,333)],
    [(685,378), (765,378), (845,378), (925,378), (1005,373), (1085,378), (1165,378)],
    [(685,423), (765,423), (845,423), (925,423), (1005,423), (1085,423), (1165,423)],
])

pts = BRICKS.reshape(-1, 2) - np.array([monitor["left"], monitor["top"]])

def read_colors(frame):
    return frame[pts[:, 1], pts[:, 0]].astype(int)

def point_counting():
    global reward, lose, games_lost, terminated, high_ball, total_reward, catches
    time.sleep(2)
    #pyautogui.press('space')

    alive = np.ones(len(pts), dtype=bool)
    while True:
        if random.randint(1, 10) == 9:
            pyautogui.press('space')

        cur_colors = read_colors(frame)

        for i in range(len(pts)):
            if alive[i] and (cur_colors[i] < 60).all():  # условие: кирпич i пропал
                alive[i] = False
                # winsound.Beep(200, 500)
                reward += 3
            if not any(alive):
                time.sleep(1)
                alive = np.ones(len(pts), dtype=bool)

        if abs(dy) < 2:
            continue

        if 0 < ball['y'] < 840:
            reward -= 0.05 * (abs(wall - ball['x'])) / 1000

        if high_ball > 800:
            time.sleep(0.5)

            if dy < -1:
                catches += 1
                reward += 5
            else:
                reward -= 10
                games_lost += 1
                time.sleep(0.5)
                terminated = True
                high_ball = 0
                pyautogui.press('space')


        if games_lost >= 3:
            alive = np.ones(len(pts), dtype=bool)
            total_reward = 0
            time.sleep(1)
            pyautogui.press('esc')
            time.sleep(0.1)
            pyautogui.press('space')
            time.sleep(0.1)
            pyautogui.press('space')
            games_lost = 0



        time.sleep(0.3)


def showing():
    global total_reward, dy, ball, games_lost, actions_log, study_stop, epsilon
    viz = NetViz(main_net,
                 input_names=["ball x", "ball y", "dx", "dy", "paddle x"],
                 output_names=["left", "right", "stop"])
    while True:
        viz.show(total_reward, dy, ball, games_lost, actions_log, epsilon, episodes, saved)

def main():
    start_time = time.perf_counter()

    global terminated, wall, dx, dy, ball, study_stop, actions_log, frame, high_ball
    model = YOLO(yolo_model_path)
    print(model.names)

    sct = mss.MSS()

    tmp_x = 0
    tmp_y = 0

    nn_learning = threading.Thread(target=study, args=(), daemon=True)
    nn_learning.start()

    sct_img = sct.grab(monitor)
    frame = cv2.cvtColor(np.array(sct_img), cv2.COLOR_BGRA2BGR)

    start_colors = read_colors(frame)  # один раз, когда все кирпичи целы и мяч не закрывает клетки


    show_thread = threading.Thread(target=showing, args=(), daemon=True)
    show_thread.start()

    point_thread = threading.Thread(target=point_counting, args=(), daemon=True)
    point_thread.start()

    while not study_stop:
        sct_img = sct.grab(monitor)
        frame = cv2.cvtColor(np.array(sct_img), cv2.COLOR_BGRA2BGR)



        results = model.predict(frame, conf = CONF, device = "cuda", verbose = False)[0]

        for box, cls, conf in zip(results.boxes.xyxy, results.boxes.cls, results.boxes.conf):
            x1,y1,x2,y2 = box
            if cls == TARGET_WALL:
                wall = float((x1+x2)/2)
            elif cls == TARGET_BALL:
                ball['x'] = float((x1+x2)/2)
                ball['y'] = float((y1+y2)/2)
                high_ball = y2

                dx = float(ball['x'] - tmp_x)
                dy = float(ball['y'] - tmp_y)       #dy < -1 - flying up, dy > 0 - falling down

                if terminated:
                    break

                tmp_x = ball['x']
                tmp_y = ball['y']





    elapsed_time = time.perf_counter() - start_time
    print(
        f"\n\nПрограмма отработала за: {elapsed_time:.2f} сек. (или"
        f" {elapsed_time / 60:.1f} мин.)"
    )

    print("\n\nAll you need:\n")
    print(f"Left moves: {actions_log[0]}")
    print(f"Right moves: {actions_log[1]}")
    print(f"Stop moves: {actions_log[2]}")




if __name__ == "__main__":
    main()