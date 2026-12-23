# 構えの計算（ROS を使わない部分）: 形 → 球の式 → 強化学習の補正 → ハンドの置き方
#   プロファイル → estimate（形）→ 球の式（2本でつまめなければ 1本で押す式）→ 強化学習の補正 → placement
# アームの目標位置は、ここでは出さない（司令塔が tf で出す）
import os
from dataclasses import dataclass

import numpy as np

# 構えの計算はシミュレーションと同じもの（hand_sim/ は Mujoco からのコピー）
from hand_sim.baseline import placement, press_formula, sphere_formula
from hand_sim.observation import ACT_SCALE, N_ACTOR, N_PRIV, actor_obs, estimate


@dataclass
class Grasp:
    fingers: int        # 2: つまむ、1: 押す
    R: float
    r: float
    a: float
    b: float
    theta: float        # 球の式の θ（予測）
    act: tuple          # 強化学習の補正 (指先側, ゲル指側, 高さ [mm], ロール [deg])
    slide: float
    slide_pad: float
    roll: float
    forward: float
    lateral: float
    height: float


class Planner:
    def __init__(self, policy_paths):
        # policy_paths: {指の本数: 方策の zip のパス（無ければ None か ""）}
        self.policy_paths = policy_paths
        self._models = {}

    def plan(self, profile_u, profile_v, use_policy=True):
        pu = np.array(profile_u, float)
        pv = np.array(profile_v, float)
        R, r, a, b = estimate(pu, pv)

        sr, fingers = sphere_formula(R, r), 2
        if not sr.ok:
            sr, fingers = press_formula(R, r), 1
            if not sr.ok:
                raise ValueError(f"2本でつまむ式も 1本で押す式も使えない形です（R {R:.1f}, r {r:.1f}）")

        act = self.correction(fingers, pu, pv, R, r, sr, a, b) if use_policy else (0.0, 0.0, 0.0, 0.0)
        p = placement(sr, act)
        return Grasp(fingers=fingers, R=float(R), r=float(r), a=float(a), b=float(b), theta=float(sr.theta),
                     act=tuple(act), slide=float(p.slide), slide_pad=float(p.slide_pad), roll=float(p.roll),
                     forward=float(p.forward), lateral=float(p.lateral), height=float(p.height))

    def correction(self, fingers, pu, pv, R, r, sr, a, b):
        # 強化学習の補正。方策が無ければ 0（球の式だけ）
        path = self.policy_paths.get(fingers)
        if not path or not os.path.exists(path):
            return (0.0, 0.0, 0.0, 0.0)
        if fingers not in self._models:            # 読み込みは 1 回だけ
            self._models[fingers] = load_policy(path)
        # 観測はシミュレーション（env.py）と同じ: Actor の観測 ＋ Critic だけの情報（実機では分からないので 0）
        obs = np.concatenate([actor_obs(pu, pv, R, r, sr, a, b), np.zeros(N_PRIV, np.float32)])
        action, _ = self._models[fingers].predict(obs, deterministic=True)
        return tuple(float(v) for v in np.clip(action, -1, 1) * ACT_SCALE)


def load_policy(path):
    # 方策（PPO の zip）を読む。
    # 学習は numpy 2 の環境（Windows の Mujoco）でしたが、ROS 2 Jazzy は numpy 1 系なので、
    # zip の中で numpy ごと保存された値（空間・学習途中の観測など）はそのままでは読めない。
    # 推論には要らないか、中身が分かっている値なので、ここで作ったものに差し替えて読む。
    from gymnasium import spaces
    from stable_baselines3 import PPO
    zero = lambda _: 0.0
    custom = {
        "observation_space": spaces.Box(-np.inf, np.inf, (N_ACTOR + N_PRIV,), np.float32),
        "action_space": spaces.Box(-1.0, 1.0, (4,), np.float32),
        "lr_schedule": zero, "clip_range": zero, "learning_rate": 0.0,
        "_last_obs": None, "_last_episode_starts": None, "_last_original_obs": None,
        "ep_info_buffer": None, "ep_success_buffer": None,
    }
    return PPO.load(path, device="cpu", custom_objects=custom)
