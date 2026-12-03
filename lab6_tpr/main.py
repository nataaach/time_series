import numpy as np

ALTERNATIVES_NUM = 15
CRITERIA_NUM = 9
STANDARD_CRITERIA_DIRECTIONS = ["max"] * CRITERIA_NUM

MATRIX_DATA = np.array([
    [8, 5, 8, 1, 10, 8, 10, 1, 9],
    [2, 4, 6, 8, 4, 1, 8, 4, 6],
    [10, 8, 8, 8, 9, 8, 10, 6, 2],
    [8, 1, 9, 10, 1, 2, 5, 10, 4],
    [4, 3, 4, 9, 6, 8, 4, 6, 5],
    [5, 1, 1, 5, 4, 3, 10, 3, 7],
    [3, 2, 2, 6, 3, 3, 10, 2, 1],
    [7, 4, 2, 10, 9, 9, 1, 4, 6],
    [1, 9, 6, 5, 5, 3, 10, 4, 9],
    [8, 4, 5, 5, 8, 9, 5, 4, 3],
    [8, 5, 3, 1, 8, 1, 2, 3, 9],
    [1, 3, 6, 3, 4, 10, 4, 4, 3],
    [6, 10, 8, 4, 2, 4, 1, 4, 10],
    [5, 8, 6, 6, 3, 6, 2, 3, 3],
    [1, 3, 8, 8, 4, 9, 8, 1, 7]
], dtype=float)

WEIGHTS_DATA = np.array([0.12, 0.10, 0.10, 0.02, 0.14, 0.15, 0.13, 0.15, 0.09], dtype=float)


def print_formatted_matrix(matrix, title):
    print(f"\n--- {title} ---")
    for row in matrix:
        print(" ".join(f"{x:7.5f}" for x in row))


def find_f_solutions(matrix, directions):
    f_star = []
    f_minus = []
    for j in range(matrix.shape[1]):
        col = matrix[:, j]
        if directions[j] == "max":
            f_star.append(col.max())
            f_minus.append(col.min())
        elif directions[j] == "min":
            f_star.append(col.min())
            f_minus.append(col.max())
        else:
            raise ValueError(f"Неправильний напрямок '{directions[j]}' для критерію {j + 1}")
    return np.array(f_star), np.array(f_minus)


def calculate_weighted_normalized_matrix(matrix, weights, directions):
    f_star, f_minus = find_f_solutions(matrix, directions)
    rows, cols = matrix.shape
    normalized_matrix = np.zeros((rows, cols))
    weighted_normalized_matrix = np.zeros((rows, cols))

    for i in range(rows):
        for j in range(cols):
            denom = abs(f_star[j] - f_minus[j])
            norm_val = 0.0 if denom == 0 else abs(f_star[j] - matrix[i, j]) / denom
            normalized_matrix[i, j] = round(norm_val, 5)
            weighted_normalized_matrix[i, j] = round(weights[j] * norm_val, 5)

    return f_minus, f_star, normalized_matrix, weighted_normalized_matrix


def get_S_and_R_values(weighted_normalized_matrix):
    Sk = np.round(np.sum(weighted_normalized_matrix, axis=1), 4).tolist()
    Rk = np.round(np.max(weighted_normalized_matrix, axis=1), 4).tolist()
    S_star, S_minus = min(Sk), max(Sk)
    R_star, R_minus = min(Rk), max(Rk)
    return Sk, Rk, S_star, R_star, S_minus, R_minus


def calculate_Q(Sk, Rk, S_star, R_star, S_minus, R_minus, v=0.5):
    denom_S = (S_minus - S_star) if (S_minus - S_star) != 0 else 1.0
    denom_R = (R_minus - R_star) if (R_minus - R_star) != 0 else 1.0
    Qk = []
    for i in range(len(Sk)):
        val = v * (Sk[i] - S_star) / denom_S + (1 - v) * (Rk[i] - R_star) / denom_R
        Qk.append(round(float(val), 5))
    return Qk


def print_experiment_result(v, Sk, Rk, Qk):
    print("\n" + "=" * 60)
    if v == 0.5:
        print(f"Основне завдання (v = {v:.1f})")
    else:
        print(f"Результати для v = {v:.1f}")
    print("=" * 60)

    n = len(Sk)
    alts = [f"A{i + 1}" for i in range(n)]

    s_pairs = sorted(zip(alts, Sk), key=lambda x: x[1], reverse=True)
    r_pairs = sorted(zip(alts, Rk), key=lambda x: x[1], reverse=True)
    q_pairs = sorted(zip(alts, Qk), key=lambda x: x[1], reverse=True)

    print(f"{'Sk':<15} {'Rk':<15} {'Qk':<15}")
    for i in range(n):
        print(f"{s_pairs[i][0]:<3} ({s_pairs[i][1]:.4f})   "
              f"{r_pairs[i][0]:<3} ({r_pairs[i][1]:.4f})   "
              f"{q_pairs[i][0]:<3} ({q_pairs[i][1]:.4f})")

    q_ranked = sorted(zip(alts, Qk), key=lambda x: x[1])
    print("\nРанжування за Q (за спаданням важливості): " + " > ".join(p[0] for p in q_ranked))

    DQ = 1.0 / (n - 1)
    best_alt, second_alt = q_ranked[0], q_ranked[1]

    c1_satisfied = (second_alt[1] - best_alt[1]) >= DQ
    print(f"Умова C1 ({second_alt[1]:.4f} - {best_alt[1]:.4f} >= {DQ:.4f}): "
          f"{'Виконується' if c1_satisfied else 'Не виконується'}")

    best_idx = int(best_alt[0][1:]) - 1
    c2_satisfied = (Sk[best_idx] == min(Sk)) or (Rk[best_idx] == min(Rk))
    print(f"Умова C2 (найкраща за S або R): "
          f"{'Виконується' if c2_satisfied else 'Не виконується'}")

    compromise_set = [best_alt[0]]
    if not c1_satisfied:
        print("-> Перевірка додаткових альтернатив через невиконання C1:")
        for i in range(1, n):
            diff = q_ranked[i][1] - best_alt[1]
            if diff < DQ:
                print(f"   {q_ranked[i][0]}: {q_ranked[i][1]:.4f} - {best_alt[1]:.4f} = {diff:.4f} < {DQ:.4f} [додано]")
                if q_ranked[i][0] not in compromise_set:
                    compromise_set.append(q_ranked[i][0])
            else:
                print(f"   {q_ranked[i][0]}: {q_ranked[i][1]:.4f} - {best_alt[1]:.4f} = {diff:.4f} >= {DQ:.4f} [стоп]")
                break

    if not c2_satisfied and second_alt[0] not in compromise_set:
        print(f"-> Додано {second_alt[0]} через невиконання C2.")
        compromise_set.append(second_alt[0])

    print("Компромісний розв'язок:", ", ".join(compromise_set))


def print_summary_table(Sk, Rk, S_star, R_star, S_minus, R_minus):
    print("\n" + "=" * 149)
    print("Зведена таблиця результатів (значення Qk та ранг для v від 0.0 до 1.0)")
    print("=" * 149)

    v_values = [round(v, 1) for v in np.linspace(0, 1, 11)]
    q_by_v = [calculate_Q(Sk, Rk, S_star, R_star, S_minus, R_minus, v=v) for v in v_values]
    ranks_by_v = []
    for q_vec in q_by_v:
        sorted_vals = sorted(q_vec)
        ranks_by_v.append([sorted_vals.index(val) + 1 for val in q_vec])

    header = f"{'Альт.':<6}|" + "".join(f"v={v:.1f}".center(13) for v in v_values)
    print(header)
    print("-" * len(header))

    for i in range(len(Sk)):
        row = f"A{i + 1:<5}|"
        for idx_v in range(len(v_values)):
            q_val = q_by_v[idx_v][i]
            rank = ranks_by_v[idx_v][i]
            row += f"{q_val:.4f} ({rank})".center(13)
        print(row)
    print("=" * 149)


def main():
    np.set_printoptions(precision=4, suppress=True, linewidth=200)

    print(f"Матриця оцінок {MATRIX_DATA.shape}:")
    print(MATRIX_DATA.astype(int))
    print(f"\nВагові коефіцієнти ({len(WEIGHTS_DATA)}):")
    print(WEIGHTS_DATA)

    f_minus, f_star, normalized, weighted_norm = calculate_weighted_normalized_matrix(
        MATRIX_DATA, WEIGHTS_DATA, STANDARD_CRITERIA_DIRECTIONS
    )
    print(f"\nf* = {f_star.astype(int)}")
    print(f"f- = {f_minus.astype(int)}")

    print_formatted_matrix(normalized, "Нормалізована матриця")
    print_formatted_matrix(weighted_norm, "Зважена нормалізована матриця")

    Sk, Rk, S_star, R_star, S_minus, R_minus = get_S_and_R_values(weighted_norm)
    print("\n--- Базові значення ---")
    print(f"Sk = {Sk}")
    print(f"Rk = {Rk}")
    print(f"S* = {S_star:.4f}, S- = {S_minus:.4f}")
    print(f"R* = {R_star:.4f}, R- = {R_minus:.4f}")

    print("\nОберіть режим роботи:")
    print("1 - Повний експеримент (v від 0.0 до 1.0 з кроком 0.1)")
    print("2 - Ручне введення параметра v")

    choice = input("Ваш вибір (1 або 2): ").strip()

    if choice == "1":
        for v_val in np.linspace(0, 1, 11):
            v_val = round(float(v_val), 1)
            Qk = calculate_Q(Sk, Rk, S_star, R_star, S_minus, R_minus, v=v_val)
            print_experiment_result(v_val, Sk, Rk, Qk)
        print_summary_table(Sk, Rk, S_star, R_star, S_minus, R_minus)

    elif choice == "2":
        try:
            user_input = input("Введіть значення v (від 0 до 1): ").strip()
            v_val = float(user_input.replace(",", "."))
            if 0 <= v_val <= 1:
                Qk = calculate_Q(Sk, Rk, S_star, R_star, S_minus, R_minus, v=v_val)
                print_experiment_result(v_val, Sk, Rk, Qk)
            else:
                print("Помилка: значення v має бути в межах [0, 1].")
        except ValueError:
            print("Помилка: некоректне значення.")
    else:
        print("Невірний вибір.")


if __name__ == "__main__":
    main()