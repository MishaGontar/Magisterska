import sys
from dataclasses import dataclass
from typing import List, Optional
import matplotlib.pyplot as plt


# ==========================
#  Налаштування
# ==========================

# За замовчуванням читаємо останній лог
DEFAULT_LOG_FILE = "2025-12-10"


@dataclass
class ExperimentPoint:
    """Одна точка експерименту."""
    x: float          # числове значення фактора / кількості постачальників
    x_label: str      # текстовий підпис для осі X
    F1: float         # значення F1 (загальні витрати)
    F2: float         # значення F2 (довіра постачань)
    alpha: float      # α(F1)
    beta: float       # β(F2)


# ==========================
#  Допоміжні функції парсингу
# ==========================

def load_log(path: str) -> List[str]:
    """Зчитати лог-файл у вигляді списку рядків."""
    with open(path, "r", encoding="utf-8") as f:
        return f.read().splitlines()


def _flush_point(points: List[ExperimentPoint],
                 current_x: Optional[float],
                 current_x_label: Optional[str],
                 F1: Optional[float],
                 F2: Optional[float],
                 alpha: Optional[float],
                 beta: Optional[float]) -> None:
    """Якщо всі дані для точки заповнені – додати її у список."""
    if (
        current_x is not None
        and current_x_label is not None
        and F1 is not None
        and F2 is not None
        and alpha is not None
        and beta is not None
    ):
        points.append(
            ExperimentPoint(
                x=current_x,
                x_label=current_x_label,
                F1=F1,
                F2=F2,
                alpha=alpha,
                beta=beta,
            )
        )


def parse_factor_experiment(
    lines: List[str],
    exp_no: int,
    header_prefix: str,
    *,
    next_exp_no: Optional[int] = None,
    x_is_int: bool = False,
    x_label_fmt: Optional[str] = None,
) -> List[ExperimentPoint]:
    """
    Універсальний парсер експериментів, де X – це деякий фактор.

    header_prefix:
        рядок, з якого починається заголовок блоку, наприклад:
        '--- Фактор попиту' або '--- Фактор транспортних витрат'

    x_is_int:
        якщо True – парсимо X як ціле (для кількості постачальників);
        якщо False – як float.

    x_label_fmt:
        формат для текстового підпису (наприклад 'm = {}' або 'фактор = {:.2f}').
        Якщо None – використовуємо просто str(x).
    """
    in_exp = False
    points: List[ExperimentPoint] = []

    current_x: Optional[float] = None
    current_x_label: Optional[str] = None
    F1 = F2 = alpha = beta = None

    for line in lines:
        if f"=== Експеримент {exp_no}" in line:
            in_exp = True
            continue
        if in_exp and next_exp_no is not None and f"=== Експеримент {next_exp_no}" in line:
            # новий експеримент – завершуємо парсинг поточного
            break
        if not in_exp:
            continue

        line = line.rstrip()

        # Початок нового блоку (нове значення фактора)
        if line.startswith(header_prefix):
            # попередню точку завершуємо
            _flush_point(points, current_x, current_x_label, F1, F2, alpha, beta)

            # Парсимо X
            after_colon = line.split(":", 1)[1]
            if x_is_int:
                # приклад: ' Постачальників: 5, товарів: 100 ---'
                raw = after_colon.split(",", 1)[0].strip()
                x_val = int(raw)
            else:
                # приклад: ' Фактор цін: 0.80 ---'
                raw = after_colon.split("---", 1)[0].strip()
                x_val = float(raw)

            current_x = float(x_val)

            if x_label_fmt is not None:
                try:
                    current_x_label = x_label_fmt.format(x_val)
                except Exception:
                    current_x_label = str(x_val)
            else:
                current_x_label = str(x_val)

            # скидаємо накопичені значення критеріїв
            F1 = F2 = alpha = beta = None
            continue

        # Парсимо значення критеріїв
        if "F1 (загальні витрати)" in line:
            F1 = float(line.split(":", 1)[1].split()[0])
        elif "F2 (довіра постачань)" in line:
            F2 = float(line.split(":", 1)[1].split()[0])
        elif "α(F1)" in line:
            alpha = float(line.split(":", 1)[1].split()[0])
        elif "β(F2)" in line:
            beta = float(line.split(":", 1)[1].split()[0])

    # додамо останню точку, якщо вона повна
    _flush_point(points, current_x, current_x_label, F1, F2, alpha, beta)
    return points


# ==========================
#  Парсинг окремих експериментів
# ==========================

def parse_experiment_1(lines: List[str]) -> List[ExperimentPoint]:
    # X – фактор попиту
    return parse_factor_experiment(
        lines,
        exp_no=1,
        next_exp_no=2,
        header_prefix="--- Фактор попиту",
        x_is_int=False,
        x_label_fmt="{:.2f}",
    )


def parse_experiment_2(lines: List[str]) -> List[ExperimentPoint]:
    # X – кількість постачальників m
    return parse_factor_experiment(
        lines,
        exp_no=2,
        next_exp_no=3,
        header_prefix="--- Постачальників",
        x_is_int=True,
        x_label_fmt="m = {}",
    )


def parse_experiment_3(lines: List[str]) -> List[ExperimentPoint]:
    # X – рейтинговий фактор постачальників
    return parse_factor_experiment(
        lines,
        exp_no=3,
        next_exp_no=4,
        header_prefix="--- Рейтинговий фактор постачальників",
        x_is_int=False,
        x_label_fmt="{:.2f}",
    )


def parse_experiment_4(lines: List[str]) -> List[ExperimentPoint]:
    # X – фактор цін
    return parse_factor_experiment(
        lines,
        exp_no=4,
        next_exp_no=5,
        header_prefix="--- Фактор цін",
        x_is_int=False,
        x_label_fmt="{:.2f}",
    )


def parse_experiment_5(lines: List[str]) -> List[ExperimentPoint]:
    # X – фактор транспортних витрат
    return parse_factor_experiment(
        lines,
        exp_no=5,
        next_exp_no=6,
        header_prefix="--- Фактор транспортних витрат",
        x_is_int=False,
        x_label_fmt="{:.2f}",
    )


def parse_experiment_6(lines: List[str]) -> List[ExperimentPoint]:
    # X – фактор потужностей (B_ij)
    return parse_factor_experiment(
        lines,
        exp_no=6,
        next_exp_no=7,
        header_prefix="--- Фактор потужностей",
        x_is_int=False,
        x_label_fmt="{:.2f}",
    )


def parse_experiment_7(lines: List[str]) -> List[ExperimentPoint]:
    # X – спільний рейтинговий фактор (постачальник + товар)
    return parse_factor_experiment(
        lines,
        exp_no=7,
        next_exp_no=None,  # останній експеримент – до кінця файлу
        header_prefix="--- Спільний рейтинговий фактор (постачальник + товар)",
        x_is_int=False,
        x_label_fmt="{:.2f}",
    )


# ==========================
#  Візуалізація
# ==========================

def plot_experiment(
    points: List[ExperimentPoint],
    exp_code: str,
    x_title: str,
) -> None:
    """Побудувати графіки F1, F2, α(F1), β(F2) від X для одного експерименту."""
    if not points:
        return

    xs = [p.x for p in points]
    F1_vals = [p.F1 for p in points]
    F2_vals = [p.F2 for p in points]
    alpha_vals = [p.alpha for p in points]
    beta_vals = [p.beta for p in points]

    metrics = [
        ("F1", F1_vals, "F1 – загальні витрати"),
        ("F2", F2_vals, "F2 – довіра постачань"),
        ("alpha", alpha_vals, "α(F1) – нормалізовані витрати"),
        ("beta", beta_vals, "β(F2) – нормалізована довіра"),
    ]

    for code, values, y_label in metrics:
        plt.figure(figsize=(8, 5))
        plt.plot(xs, values, marker="o")
        plt.xlabel(x_title)
        plt.ylabel(y_label)
        plt.grid(True)
        plt.title(f"{exp_code}: {y_label}")
        filename = f"{exp_code}_{code}.png"
        plt.tight_layout()
        plt.savefig(filename, dpi=200)
        plt.close()
        print(f"[OK] Збережено графік {filename}")


def print_table(exp_name: str, points: List[ExperimentPoint]) -> None:
    """Акуратно роздрукувати таблицю результатів експерименту."""
    if not points:
        print(f"[Увага] Немає даних для {exp_name}")
        return

    print(f"\n=== {exp_name} ===")
    print(
        f"{'X':>8} | {'F1':>12} | {'F2':>12} | {'α(F1)':>10} | {'β(F2)':>10}"
    )
    print("-" * 60)
    for p in points:
        print(
            f"{p.x_label:>8} | {p.F1:12.2f} | {p.F2:12.4f} | "
            f"{p.alpha:10.4f} | {p.beta:10.4f}"
        )


# ==========================
#  main
# ==========================

def main() -> None:
    log_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_LOG_FILE
    print(f"Читаю лог-файл: {log_path}")

    lines = load_log(log_path)

    exp1 = parse_experiment_1(lines)
    exp2 = parse_experiment_2(lines)
    exp3 = parse_experiment_3(lines)
    exp4 = parse_experiment_4(lines)
    exp5 = parse_experiment_5(lines)
    exp6 = parse_experiment_6(lines)
    exp7 = parse_experiment_7(lines)

    # Таблиці
    print_table("Експеримент 1 – зміна загального попиту S_j (фактор попиту)", exp1)
    print_table("Експеримент 2 – зміна кількості постачальників m", exp2)
    print_table("Експеримент 3 – зміна рейтингу постачальників", exp3)
    print_table("Експеримент 4 – зміна рівня цін", exp4)
    print_table("Експеримент 5 – зміна транспортних витрат", exp5)
    print_table("Експеримент 6 – зміна максимально можливих обсягів B_ij", exp6)
    print_table("Експеримент 7 – спільна зміна рейтингів постачальників і товарів", exp7)

    # Графіки (по 4 на експеримент)
    plot_experiment(exp1, "exp1_demand_factor", "Фактор попиту")
    plot_experiment(exp2, "exp2_suppliers", "Кількість постачальників m")
    plot_experiment(exp3, "exp3_supplier_ratings", "Рейтинговий фактор постачальників")
    plot_experiment(exp4, "exp4_price_factor", "Фактор цін")
    plot_experiment(exp5, "exp5_transport_factor", "Фактор транспортних витрат")
    plot_experiment(exp6, "exp6_capacity_factor", "Фактор потужностей B_ij")
    plot_experiment(exp7, "exp7_joint_rating_factor", "Спільний рейтинговий фактор")

    print("\n[Готово] Парсинг та побудова графіків завершені.")


if __name__ == "__main__":
    main()
