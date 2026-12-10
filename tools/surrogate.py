# -*- coding: utf-8 -*-
"""代理数据零模型生成器（I6 · SINDy 符号回归的对照）。

物理规律发现（SINDy 等）最大的自欺：把与真实动力学无关的过拟合项当成物理项。
零模型：
  1) shuffle 代理：随机置换——保留幅值分布，破坏时间结构（自相关→≈0）；
  2) 相位随机化代理：FFT 相位随机化——保留功率谱，破坏非线性相位关系。
判据（预注册写定）：若在代理数据上 SINDy 同样"发现"出与真实数据相同数量的
"物理"项，则这些项不能归因于动力学——判 null。

诚实边界：代理只保留被声明的统计量；代理上出现同项 ≠ "数据没有物理"，
而是"发现的项在同等非动力结构下也会出现"。
"""
import math
import random


def shuffle_surrogate(xs, seed):
    ys = list(xs)
    random.Random(seed).shuffle(ys)
    return ys


def _dft(xs):
    """朴素 DFT 全谱（复数），n≤2048；判据级精度，非生产性能。"""
    n = len(xs)
    out = []
    for k in range(n):
        re = im = 0.0
        for j, x in enumerate(xs):
            ang = -2 * math.pi * k * j / n
            re += x * math.cos(ang)
            im += x * math.sin(ang)
        out.append(complex(re, im))
    return out


def _idft(spec):
    n = len(spec)
    out = []
    for j in range(n):
        v = 0.0
        for k, c in enumerate(spec):
            ang = 2 * math.pi * k * j / n
            v += (c * complex(math.cos(ang), math.sin(ang))).real
        out.append(v / n)
    return out


def phase_randomized(xs, seed):
    """相位随机化：保留功率谱，破坏相位关系。共轭对称保持 → 输出为实序列。"""
    n = len(xs)
    spec = _dft(xs)
    rng = random.Random(seed)
    new = [complex(0, 0)] * n
    half = n // 2
    for k in range(0, half + 1):
        c = spec[k]
        mag = abs(c)
        if mag == 0:
            new[k] = 0
            continue
        if k == 0 or (n % 2 == 0 and k == half):
            # DC 与 Nyquist 是实数：只能保留符号
            new[k] = complex(mag * (1 if c.real >= 0 else -1), 0)
        else:
            ph = rng.uniform(0, 2 * math.pi)
            new[k] = mag * complex(math.cos(ph), math.sin(ph))
            new[n - k] = (new[k]).conjugate()
    return _idft(new)


def lag1_autocorr(xs):
    n = len(xs)
    m = sum(xs) / n
    num = sum((xs[i] - m) * (xs[i + 1] - m) for i in range(n - 1))
    den = sum((x - m) ** 2 for x in xs)
    return num / den if den else 0.0


def spectral_energy(xs):
    return sum(x * x for x in xs)


def selftest():
    xs = [math.sin(2 * math.pi * i / 25.0) + 0.05 * math.sin(2 * math.pi * i / 3.0)
          for i in range(400)]  # 双频确定性信号，强自相关
    e0 = spectral_energy(xs)
    a0 = lag1_autocorr(xs)

    sh = shuffle_surrogate(xs, seed=7)
    a1 = lag1_autocorr(sh)
    assert abs(a1) < 0.2 and abs(a0) > 0.5, (a0, a1)
    e1 = spectral_energy(sh)
    assert abs(e1 - e0) / e0 < 1e-9  # shuffle 精确保留幅值分布→能量

    ph = phase_randomized(xs, seed=7)
    a2 = lag1_autocorr(ph)
    e2 = spectral_energy(ph)
    assert abs(e2 - e0) / e0 < 1e-6, (e0, e2)  # 相位随机化精确保持功率谱（Parseval）
    assert abs(a2 - a0) < 0.25, (a0, a2)      # 线性自相关近似保留
    print("selftest OK: ac1 原=%.3f shuffle=%.3f 相位随机=%.3f | 能量比 shuffle=%.6f 相位=%.8f"
          % (a0, a1, a2, e1 / e0, e2 / e0))


if __name__ == "__main__":
    selftest()
