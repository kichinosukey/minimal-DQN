import random
import torch
import torch.nn as nn
import torch.optim as optim


class MiniEnv:
    """
    環境: 1次元のマス
    - マス数 num_states を指定可能
    - 行動: 0=左, 1=右
    - 報酬: ゴール(右端)に到達したら +1

    Attributes:
        num_states (int): マス数
        goal (int): ゴール位置（右端）
        pos (int): 現在位置
    """

    def __init__(self, num_states: int):
        """1 次元マスの環境を初期化する。

        Args:
            num_states: マス数（1 以上の整数）
        """
        self.num_states: int = num_states
        self.goal: int = num_states - 1
        self.pos: int = 0
        self.reset()

    def reset(self) -> int:
        """環境を初期化し、開始位置を返す。"""
        self.pos = 0
        return self.pos

    def step(self, action: int) -> tuple[int, int, bool]:
        """1 ステップ進めて状態・報酬・終了フラグを返す。

        Args:
            action: 0=左, 1=右

        Returns:
            state: 現在のマス位置
            reward: ゴールに到達した場合のみ 1、それ以外は 0
            done: ゴールに到達したかどうか
        """
        # 行動: 0=左, 1=右
        if action == 1:
            self.pos += 1
        else:
            self.pos -= 1

        # 左端(0)より左、右端(goal)より右には行けないよう現在位置を境界で挟む。
        # 例: 左端で左に動いても 0、右端を超えても goal に張り付く。
        self.pos = max(0, min(self.goal, self.pos))

        # 報酬はゴールのみ +1
        # 判定を見やすくするために if/else を展開
        if self.pos == self.goal:
            goal_reached = True
            reward = 1
        else:
            goal_reached = False
            reward = 0

        # ゴール到達かどうかをそのまま終了フラグとして使う
        done = goal_reached

        return self.pos, reward, done


class QNet(nn.Module):
    """Qnetwork（可変サイズ）"""

    def __init__(self, num_states):
        """可変サイズ Qネットワークの初期化
        Args:
            num_states: マス数（状態数）
        """
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(num_states, 32),  # 出力数少し増やして安定化
            nn.ReLU(),
            nn.Linear(32, 2),
        )

    def forward(self, s: torch.Tensor) -> torch.Tensor:
        """順伝搬

        Args:
            s (torch.Tensor): 状態の one-hot ベクトル。単一入力なら
                shape `(num_states,)`、バッチ入力なら `(batch, num_states)`。

        Returns:
            torch.Tensor: Q 値ベクトル。単一入力なら shape `(2,)`、
                バッチ入力なら `(batch, 2)`。インデックス 0 が左(行動0)、
                1 が右(行動1) の期待累積報酬を表す。
        """
        return self.fc(s)


def one_hot(x: int, num_states: int):
    """状態 x を one-hot ベクトルに変換
    Args:
        x: 状態（マス位置）
        num_states: マス数（状態数）

    Returns:
        torch.Tensor: one-hot ベクトル shape: (num_states,)
    """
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
# 1. 環境・ネットワーク・メモリ準備
# ================================================================
env = MiniEnv(NUM_STATES)
qnet = QNet(NUM_STATES)
optimizer = optim.Adam(qnet.parameters(), lr=LR)

memory = []


# ================================================================
# 2. 可視化用：Q値を表示
# ================================================================
def print_Q_values():
    print("\n--- Q VALUES ---")
    for s in range(NUM_STATES):
        q = qnet(one_hot(s, NUM_STATES)).detach().numpy()
        print(f"State {s}: Left={q[0]:.3f}, Right={q[1]:.3f}")
    print("----------------\n")


# ================================================================
# 3. 学習ルーチン（メイン処理）
#    環境をリセットし、ε-greedy で収集→Q 学習→進捗表示までを回す。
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
