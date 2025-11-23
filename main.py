import random
import torch
import torch.nn as nn
import torch.optim as optim


# ================================================================
# 1. 可変マスの1次元環境
# ------------------------------------------------
# num_states を変えるだけで、0〜(num_states-1) の1D環境になる
# ================================================================
class MiniEnv:
    def __init__(self, num_states):
        self.num_states = num_states
        self.goal = num_states - 1
        self.reset()

    def reset(self):
        self.pos = 0
        return self.pos

    def step(self, a):
        # 行動: 0=左, 1=右
        if a == 1:
            self.pos += 1
        else:
            self.pos -= 1

        # 境界でクリップ
        self.pos = max(0, min(self.goal, self.pos))

        # 報酬はゴールのみ +1
        reward = 1 if self.pos == self.goal else 0
        done = self.pos == self.goal

        return self.pos, reward, done


# ================================================================
# 2. 可変サイズ Qネットワーク
# ------------------------------------------------
# input_size = num_states（one-hot）
# output_size = 行動2つ（Left/Right）
# ================================================================
class QNet(nn.Module):
    def __init__(self, num_states):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(num_states, 32),  # 出力数少し増やして安定化
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, s):
        return self.fc(s)


# one-hot 変換（可変）
def one_hot(x, num_states):
    v = torch.zeros(num_states)
    v[x] = 1
    return v


# ================================================================
# ★ パラメータ（変更可能）
# ================================================================
NUM_STATES = 10  # ← マス数（例: 10マス）
EPISODES = 200  # ← 学習エピソード数
GAMMA = 0.9
EPSILON = 0.1
LR = 0.01


# ================================================================
# 3. 環境・ネットワーク・メモリ準備
# ================================================================
env = MiniEnv(NUM_STATES)
qnet = QNet(NUM_STATES)
optimizer = optim.Adam(qnet.parameters(), lr=LR)

memory = []


# ================================================================
# 4. 可視化用：Q値を表示
# ================================================================
def print_Q_values():
    print("\n--- Q VALUES ---")
    for s in range(NUM_STATES):
        q = qnet(one_hot(s, NUM_STATES)).detach().numpy()
        print(f"State {s}: Left={q[0]:.3f}, Right={q[1]:.3f}")
    print("----------------\n")


# ================================================================
# 5. 学習ループ
# ================================================================
for episode in range(EPISODES):
    s = env.reset()
    done = False

    while not done:
        # ε-greedy 行動選択
        if random.random() < EPSILON:
            a = random.randint(0, 1)
        else:
            a = qnet(one_hot(s, NUM_STATES)).argmax().item()

        s2, r, done = env.step(a)

        # メモリに保存
        memory.append((s, a, r, s2, done))

        # メモリからランダム1サンプル
        bs, ba, br, bs2, bdone = random.choice(memory)

        # ベルマンターゲット
        with torch.no_grad():
            if bdone:
                target = br
            else:
                target = br + GAMMA * qnet(one_hot(bs2, NUM_STATES)).max()

        # Q(s,a)
        q = qnet(one_hot(bs, NUM_STATES))[ba]

        # 損失
        loss = (target - q) ** 2

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # 進捗表示
    if episode % 20 == 0:
        print(f"Episode {episode}: loss={loss.item():.4f}")
        print_Q_values()
