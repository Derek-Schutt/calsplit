"""Test 0: are the SC91 / WAS13 degrees-of-freedom estimators unbiased for time-domain noise?
True nu = 2<E>^2/Var(E) of the window energy, by Monte Carlo; compared with the mean of nu_hat
for each E4 variant.  Also WAS13's own frequency-domain test (real Gaussian g_i), to reproduce it."""
import sys, numpy as np
sys.path.insert(0, __file__.rsplit('/sims/', 1)[0] + '/src')
from calsplit.classic import nu_hat, E4_COEF
from calsplit.synthetic import coloured_noise

rng = np.random.default_rng(1)
n, delta, nmc = 220, 0.1, 20000


def gauss_smooth(x, h):          # WAS13 eq. (34)-style smoothing, width h*T
    if h == 0:
        return x
    T = x.size
    t = np.arange(-T, T + 1)
    k = np.exp(-0.5 * (t / (h * T)) ** 2)
    return np.convolve(x, k / k.sum(), 'same')


def run(gen, label):
    X = np.array([gen() for _ in range(nmc)])
    E = np.sum(X ** 2, 1)
    nu = 2 * E.mean() ** 2 / E.var()
    est = {v: np.mean([nu_hat(x, v) for x in X[:3000]]) for v in E4_COEF}
    print(f'{label:28s} nu_true={nu:7.1f}  ' + '  '.join(f'{v}={est[v] / nu:5.2f}' for v in est), flush=True)


run(lambda: rng.standard_normal(n), 'white')
for h in (0.005, 0.01, 0.02, 0.05):
    run(lambda: gauss_smooth(rng.standard_normal(3 * n), h / 3)[n:2 * n], f'gauss-smoothed h={h}')
run(lambda: coloured_noise(rng, n, delta), 'SKS-band (0.03-0.3 Hz)')

# WAS13's test: real Gaussian g_i generated in the frequency domain (their para. 57)
m = n // 2 + 1
for h in (0.0, 0.02):
    fq = np.exp(-0.5 * (2 * np.pi * np.arange(m) / n * h * n) ** 2) if h > 0 else np.ones(m)
    G = rng.standard_normal((nmc, m)) * fq
    a = np.ones(m); a[0] = a[-1] = 0.5
    E = np.sum(a * G ** 2, 1)
    nu = 2 * E.mean() ** 2 / E.var()
    out = []
    for v, (c, d) in E4_COEF.items():
        E2 = E
        E4 = c * np.sum(G[:, 1:-1] ** 4, 1) + d * (G[:, 0] ** 4 + G[:, -1] ** 4)
        out.append(f'{v}={np.mean(2 * (2 * E2 ** 2 / E4 - 1)) / nu:5.2f}')
    print(f'{"WAS13 test, real g, h=" + str(h):28s} nu_true={nu:7.1f}  ' + '  '.join(out))
