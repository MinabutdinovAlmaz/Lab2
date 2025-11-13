# monte_carlo_product_k4_v2.py
# -*- coding: utf-8 -*-

import numpy as np
from math import prod, sqrt
from scipy.stats import norm
from pathlib import Path

def read_float(prompt, default):
    s = input(f"{prompt} [{default}]: ").strip()
    return float(s) if s != "" else float(default)

def run_experiment(xp, xp_max, N, rng):
    xp = np.array(xp, dtype=float)
    xp_max = np.array(xp_max, dtype=float)
    r = rng.random(size=(N, 4)) * xp_max[np.newaxis, :]
    successes = np.all(r <= xp[np.newaxis, :], axis=1)
    Q = int(successes.sum())
    M = float(prod(xp))
    Mmax = float(prod(xp_max))
    M_hat = Mmax * (Q / N)
    return Q, M, Mmax, M_hat, r, successes

def error_bound(Mmax, N, gamma=0.95):
    t = round(norm.ppf((1.0 + gamma) / 2.0),2)
    E = Mmax * t / (2.0 * sqrt(N))
    return E, t

# ------------------ Новая функция сохранения таблиц ------------------
def save_all_trials_tables(xp, xp_max, N_list=(64,256,1024), filename="trials_results.txt", seed=None, out_dir="outputs"):
    """
    Выполняет серии испытаний для каждого N в N_list и сохраняет результаты в текстовый файл.
    В каждой таблице: индекс, x1, x2, x3, x4, Success (1/0).
    Возвращает: Path к созданному файлу.
    """
    xp = np.array(xp, dtype=float)
    xp_max = np.array(xp_max, dtype=float)
    if xp.shape[0] != 4 or xp_max.shape[0] != 4:
        raise ValueError("xp и xp_max должны содержать ровно 4 числа")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    file_path = out_path / filename

    base_rng = np.random.default_rng(seed)

    with file_path.open("w", encoding="utf-8") as f:
        f.write("Trials results\n")
        f.write(f"Parameters (inscribed xp): {tuple(xp)}\n")
        f.write(f"Parameters (circumscribed xp_max): {tuple(xp_max)}\n")
        f.write(f"Seed (base): {seed}\n")
        f.write("="*80 + "\n\n")

        for run_idx, N in enumerate(N_list, start=1):
            # получаем независимый дочерний rng для каждого прогона
            child_seed = int(base_rng.integers(0, 2**31 - 1))
            rng = np.random.default_rng(child_seed)

            # сгенерировать N x 4 точек
            pts = rng.random((N, 4)) * xp_max[np.newaxis, :]
            successes = np.all(pts <= xp[np.newaxis, :], axis=1).astype(int)
            Q = int(successes.sum())

            # вычислим краткую сводку
            M = float(np.prod(xp))
            Mmax = float(np.prod(xp_max))
            y_bar = Q / N
            M_hat = Mmax * y_bar

            # Заголовок раздела
            f.write(f"Run #{run_idx}  (N = {N})\n")
            f.write(f" child_seed = {child_seed}    Q = {Q}\n")
            f.write(f" Summary: M_exact = {M:.6f}   Mmax = {Mmax:.6f}   y_bar = {y_bar:.6f}   M_hat = {M_hat:.6f}\n")
            f.write("-"*80 + "\n")
            # Заголовок таблицы
            f.write(f"{' #':>4s} | {'x1':>9s} | {'x2':>9s} | {'x3':>9s} | {'x4':>9s} | {'Success':>7s}\n")
            f.write("-"*80 + "\n")

            # Запись строк: индекс и четыре числа + Success
            for i in range(N):
                x1, x2, x3, x4 = pts[i]
                succ = successes[i]
                # 4 знака после запятой
                f.write(f"{i+1:4d} | {x1:9.4f} | {x2:9.4f} | {x3:9.4f} | {x4:9.4f} | {succ:7d}\n")

            f.write("\n\n")

    return file_path

def main():
    print("Stochastic product estimator (k=4), improved RNG handling.")
    # Read parameters with defaults
    x1 = read_float("x'1 (inscribed side 1)", 0.5)
    x2 = read_float("x'2 (inscribed side 2)", 0.6)
    x3 = read_float("x'3 (inscribed side 3)", 0.7)
    x4 = read_float("x'4 (inscribed side 4)", 0.8)

    x1max = read_float("x'1_max (circumscribed side 1)", 1.0)
    x2max = read_float("x'2_max (circumscribed side 2)", 1.0)
    x3max = read_float("x'3_max (circumscribed side 3)", 1.0)
    x4max = read_float("x'4_max (circumscribed side 4)", 1.0)

    gamma = read_float("Доверительная вероятность gamma (например 0.95)", 0.95)

    seed_input = input("Seed for RNG (optional, integer). Если не задан — генерация нерепродуцируема. [none]: ").strip()
    seed = int(seed_input) if seed_input != "" else None

    xp = (x1, x2, x3, x4)
    xp_max = (x1max, x2max, x3max, x4max)

    Ns = [64, 256, 1024]

    # Создаём базовый RNG
    base_rng = np.random.default_rng(seed)

    print("\n--- Results ---")
    for idx, N in enumerate(Ns):
        child_seed = base_rng.integers(0, 2**31 - 1)
        rng = np.random.default_rng(int(child_seed))

        Q, M, Mmax, M_hat, _, _ = run_experiment(xp, xp_max, N, rng)
        E, t = error_bound(Mmax, N, gamma=gamma)
        abs_err = abs(M - M_hat)
        passed = abs_err <= E

        print(f"\nRun #{idx+1}: N = {N}")
        print(f" child_seed = {child_seed}")
        print(f" Q (successes) = {Q}")
        print(f" Exact inscribed volume M = {M:.6f}")
        print(f" Exact circumscribed volume Mmax = {Mmax:.6f}")
        print(f" Estimator M_hat = Mmax * Q/N = {M_hat:.6f}")
        print(f" |M - M_hat| = {abs_err:.6f}")
        print(f" t (z_{{(1+gamma)/2}}) = {t:.4f}")
        print(f" Error bound E = Mmax * t / (2*sqrt(N)) = {E:.6f}")
        print(f" Condition |M - M_hat| <= E : {'PASSED' if passed else 'FAILED'}")

    # --- Вызов функции сохранения всех испытаний в текстовый файл ---
    try:
        out_path = save_all_trials_tables(xp, xp_max, N_list=Ns, filename="trials_results.txt", seed=seed, out_dir="outputs")
        print("\nAll trials saved to:", out_path.resolve())
    except Exception as ex:
        print("Error while saving trials tables:", ex)

    print("\nDone.")

if __name__ == '__main__':
    main()
