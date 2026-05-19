from __future__ import annotations

import argparse
import copy
import csv
import math
import os
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

# matplotlib імпортується ліниво тільки тоді, коли реально будуються графіки.
# Це робить запуск експериментів без --plots стабільнішим і швидшим.
plt = None


def ensure_matplotlib():
    global plt
    if plt is not None:
        return plt
    try:
        import matplotlib.pyplot as _plt
        plt = _plt
        return plt
    except Exception:  # pragma: no cover
        return None


# ============================================================
# 0. UKRAINIAN NAMES FOR REPORTS, TABLES AND PLOTS
# ============================================================

METHOD_BL1 = "БЛ-1: мінімальна ціна"
METHOD_BL2 = "БЛ-2: максимальна надійність"
METHOD_BL3 = "БЛ-3: початкова евристика"
METHOD_BL4 = "БЛ-4: зважена евристика"
METHOD_SA = "Імітація відпалу"
METHOD_TS = "Пошук із заборонами"
METHOD_MILP = "Змішана цілочислова модель"
METHOD_PROPOSED = "Запропонований метод"

METHOD_ORDER = [
    METHOD_BL1,
    METHOD_BL2,
    METHOD_BL3,
    METHOD_BL4,
    METHOD_MILP,
    METHOD_PROPOSED,
    METHOD_SA,
    METHOD_TS,
]

COMPETITIVE_F1_METHODS = [
    METHOD_BL1,
    METHOD_BL4,
    METHOD_MILP,
    METHOD_PROPOSED,
    METHOD_SA,
    METHOD_TS,
]

F1_CLOSE_BASELINES = [METHOD_BL1, METHOD_BL4, METHOD_MILP, METHOD_SA, METHOD_TS]
# Для окремого графіка базових евристик показуємо всі БЛ-методи,
# а не тільки БЛ-2/БЛ-3. Так графік легше пояснити у роботі.
F1_HEURISTIC_BASELINES = [METHOD_BL1, METHOD_BL2, METHOD_BL3, METHOD_BL4]

# Короткі підписи тільки для легенд на графіках.
# У CSV і тексті параметрів залишаються повні українські назви методів.
METHOD_SHORT_LABELS = {
    METHOD_BL1: "БЛ-1",
    METHOD_BL2: "БЛ-2",
    METHOD_BL3: "БЛ-3",
    METHOD_BL4: "БЛ-4",
    METHOD_MILP: "MILP",
    METHOD_PROPOSED: "Запроп.",
    METHOD_SA: "SA",
    METHOD_TS: "TS",
}

CSV_COLUMN_NAMES_UA = {
    "m": "кількість_постачальників_m",
    "n": "кількість_видів_продукції_n",
    "seed": "seed",
    "run_id": "номер_запуску",
    "method": "метод",
    "F1": "витрати_F1",
    "F2": "надійність_F2_norm",
    "F2_raw": "сумарна_надійність_F2_raw",
    "F2_norm": "нормована_надійність_F2_norm",
    "alpha_F1": "нормована_оцінка_витрат_alpha_F1",
    "beta_F2": "нормована_втрата_надійності_beta_F2",
    "product_cost": "вартість_продукції",
    "transport_cost": "транспортні_витрати",
    "active_suppliers": "кількість_активних_постачальників",
    "runtime_sec": "час_виконання_с",
    "is_feasible": "розв’язок_допустимий",
    "demand_violations": "порушення_попиту",
    "capacity_violations": "порушення_потужності",
    "min_order_violations": "порушення_мінімальної_суми_замовлення",
    "min_order_shortfall": "нестача_мінімальної_суми_замовлення",
    "error": "помилка",
    "runs": "кількість_запусків",
    "feasible_runs": "кількість_допустимих_розв’язків",
    "feasibility_rate": "частка_допустимих_розв’язків",
    "mean_F1": "середні_витрати_F1",
    "std_F1": "стандартне_відхилення_F1",
    "mean_F2": "середня_надійність_F2_norm",
    "std_F2": "стандартне_відхилення_F2_norm",
    "mean_F2_raw": "середня_сумарна_надійність_F2_raw",
    "std_F2_raw": "стандартне_відхилення_F2_raw",
    "mean_F2_norm": "середня_нормована_надійність_F2_norm",
    "std_F2_norm": "стандартне_відхилення_F2_norm",
    "mean_alpha_F1": "середня_нормована_оцінка_витрат_alpha_F1",
    "mean_beta_F2": "середня_нормована_втрата_надійності_beta_F2",
    "mean_runtime_sec": "середній_час_виконання_с",
    "median_runtime_sec": "медіанний_час_виконання_с",
    "std_runtime_sec": "стандартне_відхилення_часу_с",
    "mean_active_suppliers": "середня_кількість_активних_постачальників",
    "mean_min_order_violations": "середня_кількість_порушень_мінімальної_суми",
    "mean_min_order_shortfall": "середня_нестача_мінімальної_суми",
    "proposed": "запропонований_метод",
    "baseline": "базовий_метод",
    "pairs": "кількість_пар_порівняння",
    "mean_F1_improvement_percent": "середнє_зменшення_витрат_F1_відсотків",
    "std_F1_improvement_percent": "стандартне_відхилення_зменшення_F1_відсотків",
    "mean_F2_improvement_percent": "середня_зміна_надійності_F2_відсотків",
    "std_F2_improvement_percent": "стандартне_відхилення_зміни_F2_відсотків",
    "mean_runtime_ratio_proposed_to_baseline": "середнє_співвідношення_часу_запропонованого_до_базового",
}

def method_sort_key(method_name: str) -> int:
    try:
        return METHOD_ORDER.index(method_name)
    except ValueError:
        return len(METHOD_ORDER)



# ============================================================
# 1. DATA CLASSES
# ============================================================


@dataclass
class SupplierProduct:
    """Товар, який може постачати конкретний постачальник."""

    product_name: str
    max_quantity: int          # B_ij
    unit_price: int            # C_ij
    product_rating: float      # q_ij або рейтинг товару у постачальника, [0; 1]


@dataclass
class Supplier:
    """Постачальник з рейтингом, транспортними витратами та мінімальною сумою замовлення."""

    name: str
    supplier_rating: float     # рейтинг постачальника, [0; 1]
    transport_cost: int        # t_i
    min_order_amount: int      # M_i
    products: List[SupplierProduct]


@dataclass
class ProductDemand:
    """Попит на товар."""

    product_name: str
    quantity: int              # S_j


@dataclass
class ModelData:
    """Матричне подання задачі."""

    suppliers: List[Supplier]
    product_names: List[str]
    demands: List[int]                  # S_j
    unit_price: List[List[int]]         # C_ij
    capacity: List[List[int]]           # B_ij
    reliability: List[List[float]]      # r_ij
    min_supplier_rating: float          # R_min

    F1_best: float = 0.0
    F1_worst: float = 1.0
    F2_best: float = 1.0
    F2_worst: float = 0.0


@dataclass
class ValidationResult:
    """Результат перевірки допустимості розв'язку."""

    is_feasible: bool
    demand_violations: int
    capacity_violations: int
    min_order_violations: int
    min_order_shortfall: float
    messages: List[str]


@dataclass
class Metrics:
    """Показники якості розв'язку."""

    F1: float
    F2: float              # нормована надійність для графіків і порівнянь між задачами
    F2_raw: float          # точне значення критерію (3): sum_i sum_j x_ij * r_ij
    F2_norm: float         # F2_raw / sum_j S_j
    alpha_F1: float
    beta_F2: float
    active_suppliers: int
    product_cost: float
    transport_cost: float


@dataclass
class MethodResult:
    """Результат запуску одного методу."""

    m: int
    n: int
    seed: int
    run_id: int
    method: str
    F1: float
    F2: float              # нормована надійність; залишено для сумісності з графіками
    F2_raw: float          # критерій (3) у вигляді sum_i sum_j x_ij * r_ij
    F2_norm: float         # нормована форма F2_raw / sum_j S_j
    alpha_F1: float
    beta_F2: float
    product_cost: float
    transport_cost: float
    active_suppliers: int
    runtime_sec: float
    is_feasible: bool
    demand_violations: int
    capacity_violations: int
    min_order_violations: int
    min_order_shortfall: float
    error: str = ""


# ============================================================
# 2. MODEL BUILDING AND RANDOM INSTANCE GENERATION
# ============================================================


def aggregate_demands(required_products: List[ProductDemand]) -> Tuple[List[str], List[int]]:
    """Агрегує попит за назвами товарів."""

    aggregated: Dict[str, int] = {}
    for item in required_products:
        aggregated[item.product_name] = aggregated.get(item.product_name, 0) + int(item.quantity)

    product_names = sorted(aggregated.keys(), key=lambda x: int(x[1:]) if x[1:].isdigit() else x)
    demands = [aggregated[name] for name in product_names]
    return product_names, demands


def fix_capacities_for_demands(
    suppliers: List[Supplier],
    required_products: List[ProductDemand],
    rng: random.Random,
) -> None:
    """
    Гарантує, що для кожного товару сумарна потужність постачальників не менша за попит.
    Це забезпечує базову можливість виконати обмеження попиту.
    """

    product_names, demands = aggregate_demands(required_products)
    product_to_demand = dict(zip(product_names, demands))

    for product_name, demand in product_to_demand.items():
        total_capacity = 0
        for supplier in suppliers:
            for sp in supplier.products:
                if sp.product_name == product_name:
                    total_capacity += sp.max_quantity

        if total_capacity >= demand:
            continue

        deficit = demand - total_capacity
        target_supplier = rng.choice(suppliers)
        existing = next((sp for sp in target_supplier.products if sp.product_name == product_name), None)
        extra_capacity = max(1, math.ceil(deficit * 1.2))

        if existing is not None:
            existing.max_quantity += extra_capacity
        else:
            target_supplier.products.append(
                SupplierProduct(
                    product_name=product_name,
                    max_quantity=extra_capacity,
                    unit_price=rng.randint(10, 100),
                    product_rating=rng.uniform(0.5, 1.0),
                )
            )


def generate_instance(
    num_suppliers: int,
    num_products: int,
    seed: int,
    *,
    demand_range: Tuple[int, int] = (100, 500),
    products_per_supplier_range: Tuple[int, int] = (50, 100),
    price_range: Tuple[int, int] = (10, 100),
    transport_cost_range: Tuple[int, int] = (1000, 10000),
    supplier_rating_range: Tuple[float, float] = (0.5, 1.0),
    product_rating_range: Tuple[float, float] = (0.5, 1.0),
    min_order_amount_range: Tuple[int, int] = (5000, 30000),
    min_supplier_rating: float = 0.5,
) -> Tuple[List[Supplier], List[ProductDemand], float]:
    """
    Генерує один незалежний тестовий набір даних у контрольованих діапазонах.

    Важливо: seed фіксує конкретну задачу. Для одного seed всі методи отримують однакові дані.
    """

    rng = random.Random(seed)

    product_names = [f"A{j + 1}" for j in range(num_products)]
    required_products = [
        ProductDemand(product_name=name, quantity=rng.randint(*demand_range))
        for name in product_names
    ]

    min_pps = min(products_per_supplier_range[0], num_products)
    max_pps = min(products_per_supplier_range[1], num_products)
    if min_pps > max_pps:
        min_pps = max_pps

    suppliers: List[Supplier] = []
    for i in range(num_suppliers):
        product_count = rng.randint(min_pps, max_pps)
        product_indices = rng.sample(range(num_products), product_count)

        products: List[SupplierProduct] = []
        for idx in product_indices:
            demand_j = required_products[idx].quantity
            min_capacity = max(1, int(0.30 * demand_j))
            max_capacity = max(min_capacity, int(1.50 * demand_j))

            products.append(
                SupplierProduct(
                    product_name=product_names[idx],
                    max_quantity=rng.randint(min_capacity, max_capacity),
                    unit_price=rng.randint(*price_range),
                    product_rating=rng.uniform(*product_rating_range),
                )
            )

        suppliers.append(
            Supplier(
                name=f"P{i + 1}",
                supplier_rating=rng.uniform(*supplier_rating_range),
                transport_cost=rng.randint(*transport_cost_range),
                min_order_amount=rng.randint(*min_order_amount_range),
                products=products,
            )
        )

    fix_capacities_for_demands(suppliers, required_products, rng)
    return suppliers, required_products, min_supplier_rating


def build_model_data(
    suppliers: List[Supplier],
    required_products: List[ProductDemand],
    min_supplier_rating: float,
) -> ModelData:
    """Будує матриці C_ij, B_ij, r_ij із сирих даних."""

    filtered_suppliers = [s for s in suppliers if s.supplier_rating >= min_supplier_rating]
    if not filtered_suppliers:
        raise ValueError("Після фільтрації за R_min не залишилося жодного постачальника.")

    product_names, demands = aggregate_demands(required_products)
    product_to_index = {name: idx for idx, name in enumerate(product_names)}

    m = len(filtered_suppliers)
    n = len(product_names)

    unit_price = [[0 for _ in range(n)] for _ in range(m)]
    capacity = [[0 for _ in range(n)] for _ in range(m)]
    reliability = [[0.0 for _ in range(n)] for _ in range(m)]

    for i, supplier in enumerate(filtered_suppliers):
        for sp in supplier.products:
            if sp.product_name not in product_to_index:
                continue
            j = product_to_index[sp.product_name]
            capacity[i][j] = int(sp.max_quantity)
            unit_price[i][j] = int(sp.unit_price)
            reliability[i][j] = supplier.supplier_rating * sp.product_rating

    for j, product_name in enumerate(product_names):
        total_capacity = sum(capacity[i][j] for i in range(m))
        if total_capacity < demands[j]:
            raise ValueError(
                f"Недостатня сумарна потужність для {product_name}: "
                f"B_sum={total_capacity}, S_j={demands[j]}"
            )

    model = ModelData(
        suppliers=filtered_suppliers,
        product_names=product_names,
        demands=demands,
        unit_price=unit_price,
        capacity=capacity,
        reliability=reliability,
        min_supplier_rating=min_supplier_rating,
    )
    model.F1_best, model.F1_worst = compute_F1_bounds(model)
    model.F2_best, model.F2_worst = compute_F2_bounds(model)
    return model


# ============================================================
# 3. OBJECTIVES, NORMALIZATION AND VALIDATION
# ============================================================


def empty_solution(model: ModelData) -> List[List[int]]:
    return [[0 for _ in model.product_names] for _ in model.suppliers]


def clone_solution(x: List[List[int]]) -> List[List[int]]:
    return [row[:] for row in x]


def supplier_quantity(x: List[List[int]], i: int) -> int:
    return sum(x[i])


def supplier_product_cost(model: ModelData, x: List[List[int]], i: int) -> float:
    return sum(x[i][j] * model.unit_price[i][j] for j in range(len(model.product_names)))


def is_supplier_active(x: List[List[int]], i: int) -> bool:
    return supplier_quantity(x, i) > 0


def compute_reliability_raw(model: ModelData, x: List[List[int]]) -> float:
    """
    Обчислює критерій надійності з формули (3):
        F2_raw = sum_i sum_j x_ij * r_ij.

    Окремо у метриках також використовується нормована форма F2_norm,
    щоб графіки для різних випадкових задач були зручними для порівняння.
    """

    return sum(
        x[i][j] * model.reliability[i][j]
        for i in range(len(model.suppliers))
        for j in range(len(model.product_names))
        if x[i][j] > 0
    )


def compute_objectives(model: ModelData, x: List[List[int]]) -> Tuple[float, float, float, float]:
    """
    Обчислює F1 і F2.

    F1 = sum_i sum_j x_ij * C_ij + sum_i t_i * y_i.

    У цьому допоміжному методі F2 повертається у нормованій формі:
        F2_norm = sum_i sum_j x_ij * r_ij / sum_j S_j.

    Точне значення критерію (3) з формули дисертації обчислюється окремо
    функцією compute_reliability_raw(). Для фіксованого попиту F2_raw і
    F2_norm задають однаковий порядок розв'язків.
    """

    product_cost = 0.0
    reliability_total = 0.0
    transport_cost = 0.0

    for i, supplier in enumerate(model.suppliers):
        active = False
        for j in range(len(model.product_names)):
            qty = x[i][j]
            if qty <= 0:
                continue
            active = True
            product_cost += qty * model.unit_price[i][j]
            reliability_total += qty * model.reliability[i][j]
        if active:
            transport_cost += supplier.transport_cost

    total_demand = sum(model.demands)
    F1 = product_cost + transport_cost
    F2 = reliability_total / total_demand if total_demand > 0 else 0.0
    return F1, F2, product_cost, transport_cost


def allocate_product_by_order(model: ModelData, j: int, supplier_order: List[int]) -> List[Tuple[int, int]]:
    """Допоміжна функція: розподіляє попит товару j за заданим порядком постачальників."""

    remaining = model.demands[j]
    allocation: List[Tuple[int, int]] = []
    for i in supplier_order:
        if remaining <= 0:
            break
        cap = model.capacity[i][j]
        if cap <= 0:
            continue
        qty = min(remaining, cap)
        if qty > 0:
            allocation.append((i, qty))
            remaining -= qty

    if remaining > 0:
        raise ValueError(f"Не вдалося покрити попит для товару {model.product_names[j]}.")

    return allocation


def compute_F1_bounds(model: ModelData) -> Tuple[float, float]:
    """Оцінює нижню та верхню межі F1 для нормування."""

    m = len(model.suppliers)
    n = len(model.product_names)

    x_best = empty_solution(model)
    x_worst = empty_solution(model)

    for j in range(n):
        cheap_order = sorted(
            [i for i in range(m) if model.capacity[i][j] > 0],
            key=lambda i: (model.unit_price[i][j], model.suppliers[i].transport_cost),
        )
        expensive_order = sorted(
            [i for i in range(m) if model.capacity[i][j] > 0],
            key=lambda i: (-model.unit_price[i][j], -model.suppliers[i].transport_cost),
        )

        for i, qty in allocate_product_by_order(model, j, cheap_order):
            x_best[i][j] += qty
        for i, qty in allocate_product_by_order(model, j, expensive_order):
            x_worst[i][j] += qty

    F1_best, _, _, _ = compute_objectives(model, x_best)
    F1_worst, _, _, _ = compute_objectives(model, x_worst)

    if F1_worst <= F1_best:
        F1_worst = F1_best + 1.0

    return F1_best, F1_worst


def compute_F2_bounds(model: ModelData) -> Tuple[float, float]:
    """Оцінює найкращу та найгіршу середньозважену надійність для нормування."""

    m = len(model.suppliers)
    n = len(model.product_names)

    x_best = empty_solution(model)
    x_worst = empty_solution(model)

    for j in range(n):
        reliable_order = sorted(
            [i for i in range(m) if model.capacity[i][j] > 0],
            key=lambda i: (-model.reliability[i][j], model.unit_price[i][j]),
        )
        unreliable_order = sorted(
            [i for i in range(m) if model.capacity[i][j] > 0],
            key=lambda i: (model.reliability[i][j], model.unit_price[i][j]),
        )

        for i, qty in allocate_product_by_order(model, j, reliable_order):
            x_best[i][j] += qty
        for i, qty in allocate_product_by_order(model, j, unreliable_order):
            x_worst[i][j] += qty

    _, F2_best, _, _ = compute_objectives(model, x_best)
    _, F2_worst, _, _ = compute_objectives(model, x_worst)

    if F2_best <= F2_worst:
        F2_best = F2_worst + 1.0

    return F2_best, F2_worst


def compute_alpha_beta(model: ModelData, F1: float, F2: float) -> Tuple[float, float]:
    """
    Нормовані оцінки:
      alpha_F1 -> менше краще;
      beta_F2  -> менше краще, бо це відхилення від найкращої надійності.
    """

    F1_clamped = min(max(F1, model.F1_best), model.F1_worst)
    F2_clamped = min(max(F2, model.F2_worst), model.F2_best)

    alpha = (F1_clamped - model.F1_best) / (model.F1_worst - model.F1_best)
    beta = (model.F2_best - F2_clamped) / (model.F2_best - model.F2_worst)

    return min(max(alpha, 0.0), 1.0), min(max(beta, 0.0), 1.0)


def validate_solution(model: ModelData, x: List[List[int]], *, tolerance: float = 1e-9) -> ValidationResult:
    """
    Перевіряє обмеження задачі:
      1) точне виконання попиту sum_i x_ij = S_j;
      2) 0 <= x_ij <= B_ij;
      3) якщо постачальник активний, то sum_j C_ij*x_ij >= M_i.
    """

    m = len(model.suppliers)
    n = len(model.product_names)
    messages: List[str] = []
    demand_violations = 0
    capacity_violations = 0
    min_order_violations = 0
    min_order_shortfall = 0.0

    for j in range(n):
        total = sum(x[i][j] for i in range(m))
        if abs(total - model.demands[j]) > tolerance:
            demand_violations += 1
            messages.append(
                f"Попит для {model.product_names[j]} не виконано: отримано {total}, потрібно {model.demands[j]}."
            )

    for i in range(m):
        for j in range(n):
            if x[i][j] < -tolerance:
                capacity_violations += 1
                messages.append(f"x[{i}][{j}] має від'ємне значення {x[i][j]}.")
            if x[i][j] - model.capacity[i][j] > tolerance:
                capacity_violations += 1
                messages.append(
                    f"Перевищено B_ij для {model.suppliers[i].name}, {model.product_names[j]}: "
                    f"x={x[i][j]}, B={model.capacity[i][j]}."
                )

    for i, supplier in enumerate(model.suppliers):
        if not is_supplier_active(x, i):
            continue
        cost_i = supplier_product_cost(model, x, i)
        if cost_i + tolerance < supplier.min_order_amount:
            min_order_violations += 1
            shortfall = supplier.min_order_amount - cost_i
            min_order_shortfall += shortfall
            messages.append(
                f"{supplier.name}: вартість товарів {cost_i:.2f} < M_i={supplier.min_order_amount:.2f}; "
                f"нестача {shortfall:.2f}."
            )

    return ValidationResult(
        is_feasible=(demand_violations == 0 and capacity_violations == 0 and min_order_violations == 0),
        demand_violations=demand_violations,
        capacity_violations=capacity_violations,
        min_order_violations=min_order_violations,
        min_order_shortfall=min_order_shortfall,
        messages=messages,
    )


def compute_metrics(model: ModelData, x: List[List[int]]) -> Metrics:
    F1, F2_norm, product_cost, transport_cost = compute_objectives(model, x)
    F2_raw = compute_reliability_raw(model, x)
    alpha, beta = compute_alpha_beta(model, F1, F2_norm)
    active = sum(1 for i in range(len(model.suppliers)) if is_supplier_active(x, i))
    return Metrics(
        F1=F1,
        F2=F2_norm,
        F2_raw=F2_raw,
        F2_norm=F2_norm,
        alpha_F1=alpha,
        beta_F2=beta,
        active_suppliers=active,
        product_cost=product_cost,
        transport_cost=transport_cost,
    )


# ============================================================
# 4. BASELINE SOLVERS
# ============================================================


def solve_bl_price_raw(model: ModelData) -> List[List[int]]:
    """BL-1: жадібний розподіл за мінімальною ціною C_ij."""

    m = len(model.suppliers)
    n = len(model.product_names)
    x = empty_solution(model)

    for j in range(n):
        order = sorted(
            [i for i in range(m) if model.capacity[i][j] > 0],
            key=lambda i: (model.unit_price[i][j], model.suppliers[i].transport_cost, -model.reliability[i][j]),
        )
        for i, qty in allocate_product_by_order(model, j, order):
            x[i][j] += qty

    return x


def solve_bl_reliability_raw(model: ModelData) -> List[List[int]]:
    """BL-2: жадібний розподіл за максимальною надійністю r_ij."""

    m = len(model.suppliers)
    n = len(model.product_names)
    x = empty_solution(model)

    for j in range(n):
        order = sorted(
            [i for i in range(m) if model.capacity[i][j] > 0],
            key=lambda i: (-model.reliability[i][j], model.unit_price[i][j], model.suppliers[i].transport_cost),
        )
        for i, qty in allocate_product_by_order(model, j, order):
            x[i][j] += qty

    return x


def solve_initial_overlap_raw(model: ModelData) -> List[List[int]]:
    """
    BL-3: початковий евристичний розв'язок.

    Постачальники ранжуються за кількістю товарів, які вони можуть постачати.
    Це відповідає ідеї етапу A: спочатку віддавати перевагу постачальникам,
    які можуть покрити більшу кількість позицій і потенційно зменшити транспортні витрати.
    """

    m = len(model.suppliers)
    n = len(model.product_names)
    x = empty_solution(model)
    remaining = model.demands[:]

    coverage = [sum(1 for j in range(n) if model.capacity[i][j] > 0) for i in range(m)]
    supplier_order = sorted(
        range(m),
        key=lambda i: (-coverage[i], model.suppliers[i].transport_cost, -model.suppliers[i].supplier_rating),
    )

    for i in supplier_order:
        products = sorted(
            [j for j in range(n) if remaining[j] > 0 and model.capacity[i][j] > 0],
            key=lambda j: (model.unit_price[i][j], -model.reliability[i][j]),
        )
        for j in products:
            if remaining[j] <= 0:
                continue
            qty = min(remaining[j], model.capacity[i][j])
            if qty > 0:
                x[i][j] += qty
                remaining[j] -= qty

    if any(v > 0 for v in remaining):
        missing = [model.product_names[j] for j, v in enumerate(remaining) if v > 0]
        raise ValueError(f"BL-3 не зміг покрити попит для товарів: {missing[:10]}...")

    return x



def solve_bl_weighted_raw(model: ModelData) -> List[List[int]]:
    """
    BL-4: жадібний компромісний метод.

    Для кожного товару постачальники ранжуються за зваженим скором:
      0.70 * нормована ціна
    + 0.20 * втрата надійності
    + 0.10 * нормовані транспортні витрати.

    Це не запропонований метод, а додаткова сильніша базова лінія для порівняння:
    вона не дивиться лише на ціну або лише на надійність, а формує простий компроміс.
    """

    m = len(model.suppliers)
    n = len(model.product_names)
    x = empty_solution(model)

    transport_values = [s.transport_cost for s in model.suppliers]
    t_min, t_max = min(transport_values), max(transport_values)
    t_den = max(t_max - t_min, 1)

    for j in range(n):
        candidates = [i for i in range(m) if model.capacity[i][j] > 0]
        prices = [model.unit_price[i][j] for i in candidates]
        rels = [model.reliability[i][j] for i in candidates]
        p_min, p_max = min(prices), max(prices)
        r_min, r_max = min(rels), max(rels)
        p_den = max(p_max - p_min, 1)
        r_den = max(r_max - r_min, 1e-12)

        def score(i: int) -> Tuple[float, int, float]:
            price_norm = (model.unit_price[i][j] - p_min) / p_den
            reliability_loss = (r_max - model.reliability[i][j]) / r_den
            transport_norm = (model.suppliers[i].transport_cost - t_min) / t_den
            value = 0.70 * price_norm + 0.20 * reliability_loss + 0.10 * transport_norm
            return (value, model.unit_price[i][j], -model.reliability[i][j])

        order = sorted(candidates, key=score)
        for i, qty in allocate_product_by_order(model, j, order):
            x[i][j] += qty

    return x


# ============================================================
# 5. MINIMUM ORDER REPAIR
# ============================================================


def min_order_violators(model: ModelData, x: List[List[int]]) -> List[int]:
    """Повертає індекси активних постачальників, які порушують M_i."""

    result = []
    for i, supplier in enumerate(model.suppliers):
        if is_supplier_active(x, i) and supplier_product_cost(model, x, i) < supplier.min_order_amount:
            result.append(i)
    return result


def try_remove_supplier(model: ModelData, x: List[List[int]], i_remove: int) -> Optional[List[List[int]]]:
    """
    Пробує повністю прибрати постачальника i_remove, перерозподіливши його обсяги іншим.
    Попит залишається точним, бо обсяги тільки переносяться між постачальниками.
    """

    m = len(model.suppliers)
    n = len(model.product_names)
    candidate = clone_solution(x)

    for j in range(n):
        qty_to_move = candidate[i_remove][j]
        if qty_to_move <= 0:
            continue

        candidate[i_remove][j] = 0
        remaining = qty_to_move

        receivers = [
            i for i in range(m)
            if i != i_remove and model.capacity[i][j] - candidate[i][j] > 0
        ]
        receivers.sort(
            key=lambda i: (
                0 if is_supplier_active(candidate, i) else 1,
                model.unit_price[i][j],
                -model.reliability[i][j],
                model.suppliers[i].transport_cost,
            )
        )

        for i_to in receivers:
            free_capacity = model.capacity[i_to][j] - candidate[i_to][j]
            delta = min(remaining, free_capacity)
            if delta <= 0:
                continue
            candidate[i_to][j] += delta
            remaining -= delta
            if remaining <= 0:
                break

        if remaining > 0:
            return None

    return candidate


def try_fill_supplier_to_minimum(model: ModelData, x: List[List[int]], i_target: int) -> Optional[List[List[int]]]:
    """
    Пробує збільшити вартість замовлення у постачальника i_target до M_i
    за рахунок перенесення частини обсягів від інших постачальників.
    """

    m = len(model.suppliers)
    n = len(model.product_names)
    candidate = clone_solution(x)

    current_cost = supplier_product_cost(model, candidate, i_target)
    required_cost = model.suppliers[i_target].min_order_amount
    if current_cost >= required_cost:
        return candidate

    # Потенційні перенесення: обираємо ті, де збільшення F1 найменше.
    moves: List[Tuple[float, int, int]] = []
    for j in range(n):
        if model.capacity[i_target][j] - candidate[i_target][j] <= 0:
            continue
        if model.unit_price[i_target][j] <= 0:
            continue
        for i_from in range(m):
            if i_from == i_target or candidate[i_from][j] <= 0:
                continue
            unit_cost_delta = model.unit_price[i_target][j] - model.unit_price[i_from][j]
            # Спочатку дешевші/менш болючі перенесення, потім ті, що швидше закривають M_i.
            moves.append((unit_cost_delta, -model.unit_price[i_target][j], i_from, j))

    moves.sort()

    for _, __, i_from, j in moves:
        if current_cost >= required_cost:
            break
        donor_qty = candidate[i_from][j]
        free_capacity = model.capacity[i_target][j] - candidate[i_target][j]
        if donor_qty <= 0 or free_capacity <= 0:
            continue

        # Скільки одиниць треба, щоб закрити нестачу за M_i.
        price_target = model.unit_price[i_target][j]
        needed_by_cost = math.ceil((required_cost - current_cost) / price_target)
        delta = min(donor_qty, free_capacity, needed_by_cost)
        if delta <= 0:
            continue

        candidate[i_from][j] -= delta
        candidate[i_target][j] += delta
        current_cost += delta * price_target

    if current_cost >= required_cost:
        return candidate

    return None


def repair_min_order_constraints(model: ModelData, x: List[List[int]], max_iterations: int = 40) -> List[List[int]]:
    """
    Швидке евристичне виправлення порушень мінімальної суми замовлення M_i.

    Ідея проста і стабільна для експериментів:
      1) знаходимо активних постачальників, у яких вартість товарів < M_i;
      2) спочатку пробуємо "донаповнити" такого постачальника перенесенням обсягів;
      3) якщо це не допомогло, пробуємо повністю прибрати постачальника;
      4) приймаємо першу зміну, яка зменшує кількість порушень або сумарну нестачу.

    Цей repair застосовується до всіх методів, щоб BL-1/BL-2/BL-3 і Proposed
    порівнювалися за однаковими обмеженнями задачі.
    """

    current = clone_solution(x)

    for _ in range(max_iterations):
        current_validation = validate_solution(model, current)
        if current_validation.min_order_violations == 0:
            return current

        violators = min_order_violators(model, current)
        if not violators:
            return current

        violators.sort(
            key=lambda i: (
                supplier_product_cost(model, current, i) / max(model.suppliers[i].min_order_amount, 1),
                supplier_product_cost(model, current, i),
            )
        )

        progress = False
        current_score = (current_validation.min_order_violations, current_validation.min_order_shortfall)

        for i in violators:
            attempts = [
                try_fill_supplier_to_minimum(model, current, i),
                try_remove_supplier(model, current, i),
            ]

            best_local: Optional[List[List[int]]] = None
            best_local_score = current_score

            for candidate in attempts:
                if candidate is None:
                    continue
                candidate_validation = validate_solution(model, candidate)
                # demand/capacity must stay valid; min-order may still need later iterations.
                if candidate_validation.demand_violations > 0 or candidate_validation.capacity_violations > 0:
                    continue
                candidate_score = (
                    candidate_validation.min_order_violations,
                    candidate_validation.min_order_shortfall,
                )
                if candidate_score < best_local_score:
                    best_local = candidate
                    best_local_score = candidate_score

            if best_local is not None:
                current = best_local
                progress = True
                break

        if not progress:
            break

    return current

# ============================================================
# 6. PROPOSED METHOD: LOCAL IMPROVEMENT
# ============================================================


def is_better_lexicographic(model: ModelData, candidate: List[List[int]], current: List[List[int]]) -> bool:
    """
    Порівняння розв'язків з пріоритетом F1 над F2.

    Кращим є розв'язок, який:
      1) має менші витрати F1;
      2) за однакового F1 має більшу надійність F2;
      3) за однакових F1 та F2 використовує менше активних постачальників.
    """

    eps = 1e-9
    cand_val = validate_solution(model, candidate)
    if not cand_val.is_feasible:
        return False

    cur_metrics = compute_metrics(model, current)
    cand_metrics = compute_metrics(model, candidate)

    if cand_metrics.F1 < cur_metrics.F1 - eps:
        return True
    if abs(cand_metrics.F1 - cur_metrics.F1) <= eps and cand_metrics.F2 > cur_metrics.F2 + eps:
        return True
    if (
        abs(cand_metrics.F1 - cur_metrics.F1) <= eps
        and abs(cand_metrics.F2 - cur_metrics.F2) <= eps
        and cand_metrics.active_suppliers < cur_metrics.active_suppliers
    ):
        return True
    return False


def improve_solution(model: ModelData, x: List[List[int]], max_iterations: int = 6) -> List[List[int]]:
    """
    Етап B: швидка локальна оптимізація.

    На відміну від початкової чернетки, тут не запускається дорогий repair після
    кожного дрібного перенесення. Кандидат приймається тільки тоді, коли він одразу
    зберігає всі обмеження задачі: попит, потужності та M_i.

    Перевіряються два типи переходів:
      1) повне вилучення активного постачальника;
      2) перенесення частини товару від дорожчого/менш надійного постачальника
         до дешевшого/надійнішого постачальника.

    Порівняння лексикографічне: спершу мінімізуємо F1, а за однакового F1
    максимізуємо F2.
    """

    current = repair_min_order_constraints(model, x)
    if not validate_solution(model, current).is_feasible:
        return current

    m = len(model.suppliers)
    n = len(model.product_names)
    eps = 1e-9

    for _ in range(max_iterations):
        changed = False

        # ------------------------------------------------------------
        # 1) Правило скорочення кількості активних постачальників:
        #    пробуємо прибрати постачальника повністю.
        # ------------------------------------------------------------
        active_suppliers = [i for i in range(m) if is_supplier_active(current, i)]
        active_suppliers.sort(
            key=lambda i: (
                supplier_product_cost(model, current, i),
                -model.suppliers[i].transport_cost,
            )
        )

        for i_remove in active_suppliers:
            candidate = try_remove_supplier(model, current, i_remove)
            if candidate is None:
                continue
            candidate = repair_min_order_constraints(model, candidate, max_iterations=20)
            if is_better_lexicographic(model, candidate, current):
                current = candidate
                changed = True
                break

        if changed:
            continue

        # ------------------------------------------------------------
        # 2) Локальні перенесення в межах одного товару.
        # ------------------------------------------------------------
        best_candidate: Optional[List[List[int]]] = None
        best_metrics = compute_metrics(model, current)

        for j in range(n):
            donors = [i for i in range(m) if current[i][j] > 0]
            receivers = [i for i in range(m) if model.capacity[i][j] > current[i][j]]

            # Донори: спочатку дорожчі та менш надійні.
            donors.sort(key=lambda i: (-model.unit_price[i][j], model.reliability[i][j]))
            donors = donors[:3]
            # Приймачі: спочатку дешевші та надійніші.
            receivers.sort(key=lambda i: (model.unit_price[i][j], -model.reliability[i][j]))
            receivers = receivers[:3]

            for i_from in donors:
                qty_from = current[i_from][j]
                if qty_from <= 0:
                    continue

                for i_to in receivers:
                    if i_to == i_from:
                        continue
                    free_capacity = model.capacity[i_to][j] - current[i_to][j]
                    if free_capacity <= 0:
                        continue

                    # Якщо приймач і дорожчий, і не надійніший, такий рух не має сенсу.
                    cheaper = model.unit_price[i_to][j] < model.unit_price[i_from][j]
                    same_price_more_reliable = (
                        model.unit_price[i_to][j] == model.unit_price[i_from][j]
                        and model.reliability[i_to][j] > model.reliability[i_from][j]
                    )
                    if not cheaper and not same_price_more_reliable:
                        continue

                    # Пробуємо найбільший можливий перенос. Це зменшує кількість перевірок.
                    delta = min(qty_from, free_capacity)
                    if delta <= 0:
                        continue

                    candidate = clone_solution(current)
                    candidate[i_from][j] -= delta
                    candidate[i_to][j] += delta

                    validation = validate_solution(model, candidate)
                    if not validation.is_feasible:
                        # Якщо максимальний перенос порушив M_i, пробуємо менший перенос,
                        # який залишає донора вище M_i або повністю його вимикає.
                        donor_cost_before = supplier_product_cost(model, current, i_from)
                        donor_min = model.suppliers[i_from].min_order_amount
                        donor_unit_price = model.unit_price[i_from][j]

                        possible_deltas = []
                        # Варіант: не зламати мінімальну суму донора.
                        if donor_unit_price > 0:
                            max_without_breaking = math.floor((donor_cost_before - donor_min) / donor_unit_price)
                            if max_without_breaking > 0:
                                possible_deltas.append(min(delta, max_without_breaking))
                        # Варіант: повністю забрати цей товар у донора.
                        possible_deltas.append(delta)

                        candidate = None
                        for d in sorted(set(possible_deltas), reverse=True):
                            if d <= 0:
                                continue
                            tmp = clone_solution(current)
                            tmp[i_from][j] -= d
                            tmp[i_to][j] += d
                            if validate_solution(model, tmp).is_feasible:
                                candidate = tmp
                                break
                        if candidate is None:
                            continue

                    candidate_metrics = compute_metrics(model, candidate)
                    better = False
                    if candidate_metrics.F1 < best_metrics.F1 - eps:
                        better = True
                    elif abs(candidate_metrics.F1 - best_metrics.F1) <= eps and candidate_metrics.F2 > best_metrics.F2 + eps:
                        better = True
                    elif (
                        abs(candidate_metrics.F1 - best_metrics.F1) <= eps
                        and abs(candidate_metrics.F2 - best_metrics.F2) <= eps
                        and candidate_metrics.active_suppliers < best_metrics.active_suppliers
                    ):
                        better = True

                    if better:
                        best_candidate = candidate
                        best_metrics = candidate_metrics

        if best_candidate is not None and is_better_lexicographic(model, best_candidate, current):
            current = best_candidate
            changed = True

        if not changed:
            break

    return current

# Public solver wrappers. Усі baseline-методи теж проходять repair,
# щоб порівняння було чесним щодо мінімальної суми замовлення M_i.


def solve_bl_price(model: ModelData) -> List[List[int]]:
    return repair_min_order_constraints(model, solve_bl_price_raw(model))


def solve_bl_reliability(model: ModelData) -> List[List[int]]:
    return repair_min_order_constraints(model, solve_bl_reliability_raw(model))


def solve_bl_initial(model: ModelData) -> List[List[int]]:
    return repair_min_order_constraints(model, solve_initial_overlap_raw(model))


def solve_bl_weighted(model: ModelData) -> List[List[int]]:
    return repair_min_order_constraints(model, solve_bl_weighted_raw(model))


def select_best_lexicographic(model: ModelData, candidates: List[List[int]]) -> List[List[int]]:
    """
    Обирає найкращий допустимий розв'язок за пріоритетом задачі:
      1) мінімальні загальні витрати F1;
      2) за однакового F1 — максимальна надійність F2;
      3) за однакових F1 і F2 — менше активних постачальників.
    """

    feasible_candidates = [candidate for candidate in candidates if validate_solution(model, candidate).is_feasible]
    if not feasible_candidates:
        raise ValueError("Немає жодного допустимого кандидата для Proposed method.")

    def sort_key(candidate: List[List[int]]) -> Tuple[float, float, int]:
        metrics = compute_metrics(model, candidate)
        return (metrics.F1, -metrics.F2, metrics.active_suppliers)

    return clone_solution(min(feasible_candidates, key=sort_key))


def solve_proposed_ab(model: ModelData) -> List[List[int]]:
    """
    Proposed A+B: варіант, який найближче відповідає опису методу в роботі.

    Етап A: початковий евристичний розв'язок за покриттям асортименту.
    Етап B: виправлення обмеження M_i та локальне покращення розв'язку.
    """

    start = solve_initial_overlap_raw(model)
    repaired = repair_min_order_constraints(model, start)
    return improve_solution(model, repaired)


def solve_proposed_ms(model: ModelData) -> List[List[int]]:
    """
    Proposed MS: розширений multi-start варіант.

    Щоб не створювати враження, що це просто BL-1, multi-start розділений явно:
    це окремий розширений варіант запропонованого методу. Він бере декілька
    початкових наближень, обирає найкраще за пріоритетом F1 -> F2, і тільки
    після цього виконує локальне покращення.

    Така версія корисна для окремого експерименту як модифікація методу.
    """

    raw_solvers = [
        solve_bl_price_raw,
        solve_bl_reliability_raw,
        solve_initial_overlap_raw,
        solve_bl_weighted_raw,
    ]

    starts: List[List[int]] = []
    for raw_solver in raw_solvers:
        try:
            start = raw_solver(model)
            repaired = repair_min_order_constraints(model, start)
            if validate_solution(model, repaired).is_feasible:
                starts.append(repaired)
        except Exception:
            continue

    best_start = select_best_lexicographic(model, starts)
    improved = improve_solution(model, best_start)
    return select_best_lexicographic(model, [best_start, improved])



# ============================================================
# 6.1. NON-GREEDY COMPARISON METHODS: SA AND MILP
# ============================================================

SA_ITERATIONS = 1200
SA_TIME_LIMIT_SEC = 1.5
SA_INITIAL_TEMPERATURE = 0.08
SA_COOLING_RATE = 0.995
SA_RELIABILITY_WEIGHT = 0.15

TS_ITERATIONS = 900
TS_TIME_LIMIT_SEC = 1.5
TS_TENURE = 25
TS_CANDIDATES_PER_ITERATION = 35

MILP_TIME_LIMIT_SEC = 2.0
MILP_RELATIVE_GAP = 0.03
MILP_WORKERS = 8


def scalar_score_for_metaheuristic(model: ModelData, x: List[List[int]]) -> float:
    """
    Скалярна оцінка для метаевристики SA.

    Використовується нормована форма:
        score = alpha_F1 + w * beta_F2,
    де alpha_F1 мінімізує витрати, а beta_F2 мінімізує втрату надійності.

    Це не змінює основну постановку задачі, але дозволяє SA порівнювати сусідні
    розв'язки не лише за ціною, а й за якістю компромісу.
    """
    metrics = compute_metrics(model, x)
    return metrics.alpha_F1 + SA_RELIABILITY_WEIGHT * metrics.beta_F2


def random_neighbor(model: ModelData, x: List[List[int]], rng: random.Random) -> Optional[List[List[int]]]:
    """Генерує сусідній допустимий розв'язок перенесенням частини одного товару."""

    m = len(model.suppliers)
    n = len(model.product_names)

    for _ in range(50):
        j = rng.randrange(n)
        donors = [i for i in range(m) if x[i][j] > 0]
        receivers = [i for i in range(m) if model.capacity[i][j] > x[i][j]]
        if not donors or not receivers:
            continue

        i_from = rng.choice(donors)
        possible_receivers = [i for i in receivers if i != i_from]
        if not possible_receivers:
            continue
        i_to = rng.choice(possible_receivers)

        max_delta = min(x[i_from][j], model.capacity[i_to][j] - x[i_to][j])
        if max_delta <= 0:
            continue

        # Обираємо не завжди максимальний перенос, щоб SA мав різноманітні сусіди.
        if max_delta <= 5:
            delta = rng.randint(1, max_delta)
        else:
            delta = rng.randint(1, max(1, int(max_delta * 0.35)))

        candidate = clone_solution(x)
        candidate[i_from][j] -= delta
        candidate[i_to][j] += delta

        validation = validate_solution(model, candidate)
        if validation.is_feasible:
            return candidate

        # Якщо порушено M_i, пробуємо швидкий repair. Це дозволяє SA рухатись
        # у складнішому просторі, але фінальний кандидат все одно перевіряється.
        repaired = repair_min_order_constraints(model, candidate, max_iterations=10)
        if validate_solution(model, repaired).is_feasible:
            return repaired

    return None


def solve_simulated_annealing(model: ModelData) -> List[List[int]]:
    """
    SA — алгоритм імітації відпалу.

    Це не жадібний алгоритм: він може тимчасово приймати гірші розв'язки,
    щоб вийти з локального мінімуму. Для старту використовується найкращий
    допустимий розв'язок серед простих евристик, після чого виконується
    стохастичний локальний пошук.
    """

    rng = random.Random(10_000 + len(model.suppliers) * 100 + len(model.product_names))

    starts: List[List[int]] = []
    for raw_solver in [solve_bl_price_raw, solve_bl_reliability_raw, solve_initial_overlap_raw, solve_bl_weighted_raw]:
        try:
            start = repair_min_order_constraints(model, raw_solver(model))
            if validate_solution(model, start).is_feasible:
                starts.append(start)
        except Exception:
            continue

    if not starts:
        raise ValueError("SA не зміг отримати жодного допустимого стартового розв'язку.")

    current = min(starts, key=lambda x: scalar_score_for_metaheuristic(model, x))
    best = clone_solution(current)
    current_score = scalar_score_for_metaheuristic(model, current)
    best_score = current_score

    temperature = SA_INITIAL_TEMPERATURE
    started = time.perf_counter()

    for _ in range(SA_ITERATIONS):
        if time.perf_counter() - started >= SA_TIME_LIMIT_SEC:
            break

        candidate = random_neighbor(model, current, rng)
        if candidate is None:
            temperature *= SA_COOLING_RATE
            continue

        candidate_score = scalar_score_for_metaheuristic(model, candidate)
        delta = candidate_score - current_score

        if delta < 0:
            accept = True
        else:
            accept_probability = math.exp(-delta / max(temperature, 1e-12))
            accept = rng.random() < accept_probability

        if accept:
            current = candidate
            current_score = candidate_score

        if candidate_score < best_score:
            best = candidate
            best_score = candidate_score

        temperature *= SA_COOLING_RATE

    return best



def random_neighbor_with_move(
    model: ModelData,
    x: List[List[int]],
    rng: random.Random,
) -> Optional[Tuple[List[List[int]], Tuple[int, int, int]]]:
    """
    Генерує сусідній допустимий розв'язок і повертає ключ переходу.

    Перехід описується трійкою (j, i_from, i_to): частина товару j
    переноситься від постачальника i_from до постачальника i_to.
    """

    m = len(model.suppliers)
    n = len(model.product_names)

    for _ in range(60):
        j = rng.randrange(n)
        donors = [i for i in range(m) if x[i][j] > 0]
        receivers = [i for i in range(m) if model.capacity[i][j] > x[i][j]]
        if not donors or not receivers:
            continue

        i_from = rng.choice(donors)
        possible_receivers = [i for i in receivers if i != i_from]
        if not possible_receivers:
            continue
        i_to = rng.choice(possible_receivers)

        max_delta = min(x[i_from][j], model.capacity[i_to][j] - x[i_to][j])
        if max_delta <= 0:
            continue

        if max_delta <= 5:
            delta = rng.randint(1, max_delta)
        else:
            delta = rng.randint(1, max(1, int(max_delta * 0.40)))

        candidate = clone_solution(x)
        candidate[i_from][j] -= delta
        candidate[i_to][j] += delta

        if validate_solution(model, candidate).is_feasible:
            return candidate, (j, i_from, i_to)

        repaired = repair_min_order_constraints(model, candidate, max_iterations=10)
        if validate_solution(model, repaired).is_feasible:
            return repaired, (j, i_from, i_to)

    return None


def solve_tabu_search(model: ModelData) -> List[List[int]]:
    """
    TS — Tabu Search, метаевристика локального пошуку з пам'яттю.

    На відміну від жадібних алгоритмів, TS не обмежується першим локальним
    покращенням. На кожній ітерації генерується множина сусідів, вибирається
    найкращий дозволений перехід, а зворотній перехід тимчасово додається до
    tabu-list. Це зменшує ризик циклів і дозволяє виходити з локальних мінімумів.
    """

    rng = random.Random(20_000 + len(model.suppliers) * 100 + len(model.product_names))

    starts: List[List[int]] = []
    for raw_solver in [solve_bl_price_raw, solve_bl_reliability_raw, solve_initial_overlap_raw, solve_bl_weighted_raw]:
        try:
            start = repair_min_order_constraints(model, raw_solver(model))
            if validate_solution(model, start).is_feasible:
                starts.append(start)
        except Exception:
            continue

    if not starts:
        raise ValueError("TS не зміг отримати жодного допустимого стартового розв'язку.")

    current = min(starts, key=lambda x: scalar_score_for_metaheuristic(model, x))
    best = clone_solution(current)
    best_score = scalar_score_for_metaheuristic(model, best)

    tabu_until: Dict[Tuple[int, int, int], int] = {}
    started = time.perf_counter()

    for iteration in range(1, TS_ITERATIONS + 1):
        if time.perf_counter() - started >= TS_TIME_LIMIT_SEC:
            break

        best_candidate: Optional[List[List[int]]] = None
        best_candidate_score = float("inf")
        best_move: Optional[Tuple[int, int, int]] = None

        for _ in range(TS_CANDIDATES_PER_ITERATION):
            generated = random_neighbor_with_move(model, current, rng)
            if generated is None:
                continue
            candidate, move = generated
            candidate_score = scalar_score_for_metaheuristic(model, candidate)

            is_tabu = tabu_until.get(move, 0) > iteration
            aspiration = candidate_score < best_score
            if is_tabu and not aspiration:
                continue

            if candidate_score < best_candidate_score:
                best_candidate = candidate
                best_candidate_score = candidate_score
                best_move = move

        if best_candidate is None or best_move is None:
            break

        current = best_candidate

        # Забороняємо швидкий зворотній перехід.
        j, i_from, i_to = best_move
        reverse_move = (j, i_to, i_from)
        tabu_until[reverse_move] = iteration + TS_TENURE

        if best_candidate_score < best_score:
            best = clone_solution(best_candidate)
            best_score = best_candidate_score

    return best

def solve_milp(model: ModelData) -> List[List[int]]:
    """
    MILP/CP-SAT — оптимізаційний метод для всієї серії експериментів.

    Реалізовано двоетапну лексикографічну оптимізацію, що відповідає
    постановці задачі: спочатку мінімізується F1, а потім серед знайденого
    рівня F1 максимізується F2. Для великих задач використовується ліміт часу;
    якщо оптимальність не доведена, повертається найкращий знайдений допустимий
    розв'язок.
    """

    try:
        from ortools.sat.python import cp_model
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(
            "Для MILP потрібно встановити OR-Tools: pip install ortools"
        ) from exc

    m = len(model.suppliers)
    n = len(model.product_names)
    reliability_scale = 10_000

    def build_cp_model(
        *,
        objective: str,
        f1_upper_bound: Optional[int] = None,
        hint_solution: Optional[List[List[int]]] = None,
    ):
        cp = cp_model.CpModel()

        x_vars: List[List[object]] = []
        for i in range(m):
            row = []
            for j in range(n):
                ub = int(model.capacity[i][j])
                row.append(cp.NewIntVar(0, ub, f"x_{i}_{j}"))
            x_vars.append(row)

        y_vars = [cp.NewBoolVar(f"y_{i}") for i in range(m)]

        # (5) Виконання заданих обсягів: sum_i x_ij = S_j.
        for j in range(n):
            cp.Add(sum(x_vars[i][j] for i in range(m)) == int(model.demands[j]))

        # (4) Обмеження запасів і зв'язок із активністю: 0 <= x_ij <= B_ij * y_i.
        for i in range(m):
            for j in range(n):
                cp.Add(x_vars[i][j] <= int(model.capacity[i][j]) * y_vars[i])

        # (6) Мінімальна сума замовлення для активного постачальника.
        for i, supplier in enumerate(model.suppliers):
            cp.Add(
                sum(int(model.unit_price[i][j]) * x_vars[i][j] for j in range(n))
                >= int(supplier.min_order_amount) * y_vars[i]
            )

        f1_expr = (
            sum(int(model.unit_price[i][j]) * x_vars[i][j] for i in range(m) for j in range(n))
            + sum(int(model.suppliers[i].transport_cost) * y_vars[i] for i in range(m))
        )

        # F2_raw = sum_i sum_j x_ij * r_ij. Для CP-SAT коефіцієнти масштабуємо до int.
        reliability_expr = sum(
            int(round(model.reliability[i][j] * reliability_scale)) * x_vars[i][j]
            for i in range(m)
            for j in range(n)
        )

        if f1_upper_bound is not None:
            cp.Add(f1_expr <= int(f1_upper_bound))

        if hint_solution is not None:
            for i in range(m):
                row_sum = sum(hint_solution[i][j] for j in range(n))
                cp.AddHint(y_vars[i], 1 if row_sum > 0 else 0)
                for j in range(n):
                    cp.AddHint(x_vars[i][j], int(hint_solution[i][j]))

        if objective == "min_f1":
            cp.Minimize(f1_expr)
        elif objective == "max_f2":
            cp.Maximize(reliability_expr)
        else:
            raise ValueError(f"Невідомий objective для MILP: {objective}")

        return cp, x_vars, f1_expr

    def make_solver(time_limit: float):
        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = max(float(time_limit), 0.05)
        solver.parameters.relative_gap_limit = float(MILP_RELATIVE_GAP)
        solver.parameters.num_search_workers = int(MILP_WORKERS)
        solver.parameters.log_search_progress = False
        return solver

    # Евристична підказка для першого етапу.
    initial_hint: Optional[List[List[int]]] = None
    try:
        initial_hint = select_best_lexicographic(
            model,
            [
                solve_bl_price(model),
                solve_bl_weighted(model),
                solve_bl_reliability(model),
            ],
        )
    except Exception:
        initial_hint = None

    # Етап 1: мінімізуємо F1.
    phase1_time = max(0.1, MILP_TIME_LIMIT_SEC * 0.65)
    cp1, x1, f1_expr1 = build_cp_model(objective="min_f1", hint_solution=initial_hint)
    solver1 = make_solver(phase1_time)
    status1 = solver1.Solve(cp1)
    if status1 not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise ValueError("MILP solver не знайшов допустимого розв'язку за заданий час.")

    phase1_solution = empty_solution(model)
    for i in range(m):
        for j in range(n):
            phase1_solution[i][j] = int(solver1.Value(x1[i][j]))

    best_f1 = int(round(solver1.Value(f1_expr1)))

    # Етап 2: за знайденого рівня F1 максимізуємо F2.
    # Якщо часу мало або другий етап не встиг — повертаємо результат етапу 1.
    phase2_time = max(0.05, MILP_TIME_LIMIT_SEC - phase1_time)
    cp2, x2, _ = build_cp_model(
        objective="max_f2",
        f1_upper_bound=best_f1,
        hint_solution=phase1_solution,
    )
    solver2 = make_solver(phase2_time)
    status2 = solver2.Solve(cp2)

    if status2 in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        x_solution = empty_solution(model)
        for i in range(m):
            for j in range(n):
                x_solution[i][j] = int(solver2.Value(x2[i][j]))
    else:
        x_solution = phase1_solution

    validation = validate_solution(model, x_solution)
    if not validation.is_feasible:
        raise ValueError("MILP повернув недопустимий розв'язок: " + " | ".join(validation.messages[:3]))

    return x_solution
METHODS: Dict[str, Callable[[ModelData], List[List[int]]]] = {
    METHOD_BL1: solve_bl_price,
    METHOD_BL2: solve_bl_reliability,
    METHOD_BL3: solve_bl_initial,
    METHOD_BL4: solve_bl_weighted,
    METHOD_SA: solve_simulated_annealing,
    METHOD_TS: solve_tabu_search,
    METHOD_MILP: solve_milp,
    METHOD_PROPOSED: solve_proposed_ms,
}


# ============================================================
# 7. METHOD EVALUATION AND EXPERIMENT LOOP
# ============================================================


def evaluate_method(
    model: ModelData,
    method_name: str,
    solver: Callable[[ModelData], List[List[int]]],
    *,
    m: int,
    n: int,
    seed: int,
    run_id: int,
) -> MethodResult:
    """Запускає один метод на одній задачі та повертає всі метрики."""

    started = time.perf_counter()
    try:
        x = solver(model)
        runtime = time.perf_counter() - started
        validation = validate_solution(model, x)
        metrics = compute_metrics(model, x)
        return MethodResult(
            m=m,
            n=n,
            seed=seed,
            run_id=run_id,
            method=method_name,
            F1=metrics.F1,
            F2=metrics.F2,
            F2_raw=metrics.F2_raw,
            F2_norm=metrics.F2_norm,
            alpha_F1=metrics.alpha_F1,
            beta_F2=metrics.beta_F2,
            product_cost=metrics.product_cost,
            transport_cost=metrics.transport_cost,
            active_suppliers=metrics.active_suppliers,
            runtime_sec=runtime,
            is_feasible=validation.is_feasible,
            demand_violations=validation.demand_violations,
            capacity_violations=validation.capacity_violations,
            min_order_violations=validation.min_order_violations,
            min_order_shortfall=validation.min_order_shortfall,
            error="" if validation.is_feasible else " | ".join(validation.messages[:3]),
        )
    except Exception as exc:
        runtime = time.perf_counter() - started
        return MethodResult(
            m=m,
            n=n,
            seed=seed,
            run_id=run_id,
            method=method_name,
            F1=float("nan"),
            F2=float("nan"),
            F2_raw=float("nan"),
            F2_norm=float("nan"),
            alpha_F1=float("nan"),
            beta_F2=float("nan"),
            product_cost=float("nan"),
            transport_cost=float("nan"),
            active_suppliers=0,
            runtime_sec=runtime,
            is_feasible=False,
            demand_violations=0,
            capacity_violations=0,
            min_order_violations=0,
            min_order_shortfall=0.0,
            error=str(exc),
        )


def run_experiments(
    *,
    m_values: List[int],
    num_products: int,
    runs_per_m: int,
    base_seed: int,
    output_dir: Path,
    make_plots: bool = True,
) -> None:
    """Основний цикл експериментів."""

    output_dir.mkdir(parents=True, exist_ok=True)
    raw_results: List[MethodResult] = []

    for m in m_values:
        print(f"\n=== m = {m}, n = {num_products} ===")
        for run_id in range(1, runs_per_m + 1):
            # Один seed = одна задача. На цій задачі запускаються всі методи.
            seed = base_seed + m * 10_000 + run_id
            suppliers, demands, min_rating = generate_instance(
                num_suppliers=m,
                num_products=num_products,
                seed=seed,
            )
            model = build_model_data(suppliers, demands, min_rating)

            print(f"  run {run_id}/{runs_per_m}, seed={seed}")
            for method_name, solver in METHODS.items():
                result = evaluate_method(
                    model,
                    method_name,
                    solver,
                    m=m,
                    n=num_products,
                    seed=seed,
                    run_id=run_id,
                )
                raw_results.append(result)
                status = "OK" if result.is_feasible else "NOT FEASIBLE"
                print(
                    f"    {method_name:<18} {status:<12} "
                    f"F1={result.F1:.2f} F2={result.F2:.4f} "
                    f"active={result.active_suppliers} time={result.runtime_sec:.4f}s"
                )

    raw_path = output_dir / "syri_rezultaty.csv"
    summary_path = output_dir / "zvedeni_rezultaty.csv"
    improvement_path = output_dir / "pokrashchennia.csv"
    params_path = output_dir / "parametry_eksperymentu.txt"

    write_raw_results(raw_results, raw_path)
    summary_rows = build_summary(raw_results)
    write_dict_rows(summary_rows, summary_path)
    improvement_rows = build_improvements(raw_results)
    write_dict_rows(improvement_rows, improvement_path)
    write_experiment_parameters(params_path, m_values, num_products, runs_per_m, base_seed)

    if make_plots:
        plot_summary(summary_rows, output_dir)
        plot_improvements(improvement_rows, output_dir)

    print("\n[Готово]")
    print(f"  Raw results:      {raw_path}")
    print(f"  Summary results:  {summary_path}")
    print(f"  Improvements:     {improvement_path}")
    print(f"  Parameters:       {params_path}")


def finite_values(values: Iterable[float]) -> List[float]:
    return [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]


def mean(values: Iterable[float]) -> float:
    vals = finite_values(values)
    return sum(vals) / len(vals) if vals else float("nan")


def median(values: Iterable[float]) -> float:
    vals = sorted(finite_values(values))
    if not vals:
        return float("nan")
    mid = len(vals) // 2
    if len(vals) % 2 == 1:
        return vals[mid]
    return (vals[mid - 1] + vals[mid]) / 2


def std(values: Iterable[float]) -> float:
    vals = finite_values(values)
    if len(vals) < 2:
        return 0.0 if vals else float("nan")
    avg = mean(vals)
    return math.sqrt(sum((v - avg) ** 2 for v in vals) / (len(vals) - 1))


def build_summary(results: List[MethodResult]) -> List[Dict[str, object]]:
    """Агрегує сирі результати за m та method."""

    groups: Dict[Tuple[int, str], List[MethodResult]] = defaultdict(list)
    for r in results:
        groups[(r.m, r.method)].append(r)

    rows: List[Dict[str, object]] = []
    for (m, method), items in sorted(groups.items(), key=lambda x: (x[0][0], x[0][1])):
        feasible_items = [r for r in items if r.is_feasible]
        rows.append(
            {
                "m": m,
                "method": method,
                "runs": len(items),
                "feasible_runs": len(feasible_items),
                "feasibility_rate": len(feasible_items) / len(items) if items else 0.0,
                "mean_F1": mean(r.F1 for r in feasible_items),
                "std_F1": std(r.F1 for r in feasible_items),
                "mean_F2": mean(r.F2 for r in feasible_items),
                "std_F2": std(r.F2 for r in feasible_items),
                "mean_F2_raw": mean(r.F2_raw for r in feasible_items),
                "std_F2_raw": std(r.F2_raw for r in feasible_items),
                "mean_F2_norm": mean(r.F2_norm for r in feasible_items),
                "std_F2_norm": std(r.F2_norm for r in feasible_items),
                "mean_alpha_F1": mean(r.alpha_F1 for r in feasible_items),
                "mean_beta_F2": mean(r.beta_F2 for r in feasible_items),
                "mean_runtime_sec": mean(r.runtime_sec for r in items),
                "median_runtime_sec": median(r.runtime_sec for r in items),
                "std_runtime_sec": std(r.runtime_sec for r in items),
                "mean_active_suppliers": mean(r.active_suppliers for r in feasible_items),
                "mean_min_order_violations": mean(r.min_order_violations for r in items),
                "mean_min_order_shortfall": mean(r.min_order_shortfall for r in items),
            }
        )

    return rows


def build_improvements(results: List[MethodResult]) -> List[Dict[str, object]]:
    """
    Рахує покращення запропонованого методу відносно базових методів для кожної
    однакової задачі (m, seed), а потім усереднює значення для кожного m.

    Для F1 додатне значення означає зменшення витрат запропонованим методом.
    Для F2 додатне значення означає більшу нормовану надійність запропонованого методу.
    """

    by_instance: Dict[Tuple[int, int], Dict[str, MethodResult]] = defaultdict(dict)
    for r in results:
        by_instance[(r.m, r.seed)][r.method] = r

    baseline_names = [
        METHOD_BL1,
        METHOD_BL2,
        METHOD_BL3,
        METHOD_BL4,
        METHOD_SA,
        METHOD_TS,
        METHOD_MILP,
    ]

    instance_rows: List[Dict[str, object]] = []
    for (m, seed), methods in by_instance.items():
        proposed = methods.get(METHOD_PROPOSED)
        if proposed is None or not proposed.is_feasible:
            continue

        for baseline_name in baseline_names:
            baseline = methods.get(baseline_name)
            if baseline is None or not baseline.is_feasible:
                continue
            F1_improvement = ((baseline.F1 - proposed.F1) / baseline.F1 * 100.0) if baseline.F1 else float("nan")
            F2_improvement = ((proposed.F2 - baseline.F2) / baseline.F2 * 100.0) if baseline.F2 else float("nan")
            instance_rows.append(
                {
                    "m": m,
                    "seed": seed,
                    "proposed": METHOD_PROPOSED,
                    "baseline": baseline_name,
                    "F1_improvement_percent": F1_improvement,
                    "F2_improvement_percent": F2_improvement,
                    "runtime_ratio_proposed_to_baseline": proposed.runtime_sec / baseline.runtime_sec if baseline.runtime_sec else float("nan"),
                }
            )

    groups: Dict[Tuple[int, str, str], List[Dict[str, object]]] = defaultdict(list)
    for row in instance_rows:
        groups[(int(row["m"]), str(row["proposed"]), str(row["baseline"]))].append(row)

    rows: List[Dict[str, object]] = []
    for (m, proposed, baseline), items in sorted(groups.items(), key=lambda x: (x[0][0], method_sort_key(x[0][2]))):
        rows.append(
            {
                "m": m,
                "proposed": proposed,
                "baseline": baseline,
                "pairs": len(items),
                "mean_F1_improvement_percent": mean(float(r["F1_improvement_percent"]) for r in items),
                "std_F1_improvement_percent": std(float(r["F1_improvement_percent"]) for r in items),
                "mean_F2_improvement_percent": mean(float(r["F2_improvement_percent"]) for r in items),
                "std_F2_improvement_percent": std(float(r["F2_improvement_percent"]) for r in items),
                "mean_runtime_ratio_proposed_to_baseline": mean(float(r["runtime_ratio_proposed_to_baseline"]) for r in items),
            }
        )

    return rows


# ============================================================
# 8. OUTPUT
# ============================================================


def translated_row(row: Dict[str, object]) -> Dict[str, object]:
    """Повертає рядок із українськими заголовками для CSV."""
    return {CSV_COLUMN_NAMES_UA.get(key, key): value for key, value in row.items()}


def write_raw_results(results: List[MethodResult], path: Path) -> None:
    fieldnames = list(MethodResult.__dataclass_fields__.keys())
    translated_fieldnames = [CSV_COLUMN_NAMES_UA.get(field, field) for field in fieldnames]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=translated_fieldnames)
        writer.writeheader()
        for r in results:
            raw_row = {key: getattr(r, key) for key in fieldnames}
            writer.writerow(translated_row(raw_row))


def write_dict_rows(rows: List[Dict[str, object]], path: Path) -> None:
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    fieldnames = list(rows[0].keys())
    translated_fieldnames = [CSV_COLUMN_NAMES_UA.get(field, field) for field in fieldnames]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=translated_fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(translated_row(row))


def write_experiment_parameters(
    path: Path,
    m_values: List[int],
    num_products: int,
    runs_per_m: int,
    base_seed: int,
) -> None:
    text = f"""Базові параметри генерації тестових задач

- Кількість постачальників (m): {', '.join(map(str, m_values))}
- Кількість видів продукції (n): {num_products}
- Кількість незалежних задач для кожного m: {runs_per_m}
- Базовий seed: {base_seed}
- Попит на кожен товар S_j: цілі значення в діапазоні [100; 500]
- Кожен постачальник може постачати від 50 до 100 товарів
- Ціна одиниці продукції C_ij: цілі значення в діапазоні [10; 100]
- Максимальна кількість B_ij: цілі значення, сформовані відносно попиту на товар
- Транспортні витрати t_i: цілі значення в діапазоні [1000; 10000]
- Рейтинг постачальника: значення в діапазоні [0.5; 1.0]
- Рейтинг товару в постачальника: значення в діапазоні [0.5; 1.0]
- Надійність r_ij: добуток рейтингу постачальника та рейтингу товару
- Критерій F1: сума вартості замовленої продукції та транспортних витрат активних постачальників
- Критерій F2_raw: сума x_ij * r_ij відповідно до формули (3)
- Для графіків F2 використовується нормована форма F2_norm = F2_raw / sum(S_j)
- Мінімальна сума замовлення M_i: цілі значення в діапазоні [5000; 30000]
- Мінімально допустимий рейтинг постачальника R_min = 0.5

Порівнювані методи

- {METHOD_BL1}: жадібний розподіл за мінімальною ціною C_ij
- {METHOD_BL2}: жадібний розподіл за максимальною надійністю r_ij
- {METHOD_BL3}: початковий евристичний розв'язок за покриттям асортименту
- {METHOD_BL4}: жадібний компромісний розподіл за ціною, надійністю та транспортними витратами
- {METHOD_SA}: метаевристичний алгоритм імітації відпалу
- {METHOD_TS}: метаевристичний алгоритм пошуку із заборонами
- {METHOD_MILP}: оптимізаційний метод на основі змішаної цілочислової моделі з обмеженням часу
- {METHOD_PROPOSED}: запропонований метод із декількома початковими наближеннями, repair-етапом і локальною оптимізацією

Для одного seed всі методи запускаються на однаковій задачі. Після цього результати усереднюються за всіма seed для кожного значення m.
"""
    path.write_text(text, encoding="utf-8")


def _apply_integer_m_ticks(rows: List[Dict[str, object]]) -> None:
    """Показує на осі X тільки реальні цілі значення m: 10, 12, 14, ..."""

    ticks = sorted({int(row["m"]) for row in rows})
    if ticks:
        plt.xticks(ticks, [str(tick) for tick in ticks])
        plt.xlim(min(ticks) - 0.5, max(ticks) + 0.5)


def _ordered_methods(rows: List[Dict[str, object]], allowed_methods: Optional[List[str]] = None) -> List[str]:
    methods = {str(row["method"]) for row in rows}
    if allowed_methods is not None:
        methods = methods.intersection(allowed_methods)
    return sorted(methods, key=method_sort_key)


def plot_method_label(method: str) -> str:
    """Короткий підпис методу для легенди на графіку."""
    return METHOD_SHORT_LABELS.get(method, method)


def _place_legend_outside() -> None:
    """Виносить умовні позначення за межі області побудови графіка."""
    plt.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), borderaxespad=0.0, frameon=True)


def _save_plot(filename: Path) -> None:
    plt.tight_layout(rect=[0, 0, 0.84, 1])
    plt.savefig(filename, dpi=220, bbox_inches="tight")
    plt.close()


def plot_line_by_method(
    rows: List[Dict[str, object]],
    *,
    y_key: str,
    y_label: str,
    title: str,
    filename: Path,
    methods_to_show: Optional[List[str]] = None,
) -> None:
    local_plt = ensure_matplotlib()
    if local_plt is None:
        print("[Увага] matplotlib не встановлено, графіки не побудовано.")
        return

    methods = _ordered_methods(rows, methods_to_show)
    if not methods:
        return

    plt.figure(figsize=(15, 7))
    for method in methods:
        method_rows = sorted([row for row in rows if row["method"] == method], key=lambda r: int(r["m"]))
        xs = [int(row["m"]) for row in method_rows]
        ys = [float(row[y_key]) for row in method_rows]
        plt.plot(xs, ys, marker="o", linewidth=2, label=plot_method_label(method))

    _apply_integer_m_ticks(rows)

    if y_key in {"mean_F1", "mean_runtime_sec", "median_runtime_sec"}:
        plt.ticklabel_format(axis="y", style="plain", useOffset=False)

    plt.xlabel("Кількість постачальників m")
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True, alpha=0.60)
    _place_legend_outside()
    _save_plot(filename)


def plot_summary(summary_rows: List[Dict[str, object]], output_dir: Path) -> None:
    plot_line_by_method(
        summary_rows,
        y_key="mean_F1",
        y_label="Середні витрати F1, ум. од.",
        title="Середні загальні витрати F1\n(вартість продукції + транспортні витрати активних постачальників)",
        filename=output_dir / "01_mean_F1_all_methods.png",
    )

    plot_line_by_method(
        summary_rows,
        y_key="mean_F1",
        y_label="Середні витрати F1, ум. од.",
        title="Середні загальні витрати F1 для конкурентних методів\n(вартість продукції + транспортні витрати активних постачальників)",
        filename=output_dir / "02_mean_F1_competitive_methods.png",
        methods_to_show=COMPETITIVE_F1_METHODS,
    )

    plot_line_by_method(
        summary_rows,
        y_key="mean_F2",
        y_label="Середня надійність F2_norm",
        title="Середня надійність F2\n(нормована сумарна надійність постачання: F2_raw / ΣS_j)",
        filename=output_dir / "03_mean_F2_reliability.png",
    )

    plot_line_by_method(
        summary_rows,
        y_key="mean_active_suppliers",
        y_label="Середня кількість активних постачальників",
        title="Середня кількість активних постачальників",
        filename=output_dir / "04_active_suppliers.png",
    )

    plot_line_by_method(
        summary_rows,
        y_key="median_runtime_sec",
        y_label="Медіанний час виконання, с",
        title="Медіанний час виконання методів",
        filename=output_dir / "05_median_runtime.png",
    )

    plot_line_by_method(
        summary_rows,
        y_key="mean_runtime_sec",
        y_label="Середній час виконання, с",
        title="Середній час виконання методів",
        filename=output_dir / "06_mean_runtime.png",
    )

    # Графік допустимості не будуємо, якщо всі методи мають 100% допустимих розв'язків.
    feasibility_values = [float(row.get("feasibility_rate", 0.0)) for row in summary_rows]
    if any(value < 1.0 for value in feasibility_values):
        plot_line_by_method(
            summary_rows,
            y_key="feasibility_rate",
            y_label="Частка допустимих розв'язків",
            title="Частка допустимих розв'язків",
            filename=output_dir / "07_feasibility_rate.png",
        )


def plot_improvement_metric(
    rows: List[Dict[str, object]],
    *,
    y_key: str,
    y_label: str,
    title: str,
    filename: Path,
    baselines_to_show: Optional[List[str]] = None,
) -> None:
    local_plt = ensure_matplotlib()
    if local_plt is None:
        return

    series = sorted({str(row["baseline"]) for row in rows}, key=method_sort_key)
    if baselines_to_show is not None:
        series = [baseline for baseline in series if baseline in baselines_to_show]
    if not series:
        return

    plt.figure(figsize=(15, 7))
    for baseline in series:
        baseline_rows = sorted([row for row in rows if row["baseline"] == baseline], key=lambda r: int(r["m"]))
        xs = [int(row["m"]) for row in baseline_rows]
        ys = [float(row[y_key]) for row in baseline_rows]
        plt.plot(xs, ys, marker="o", linewidth=2, label=f"до {plot_method_label(baseline)}")

    _apply_integer_m_ticks(rows)
    plt.axhline(0, linestyle="--", linewidth=1)
    plt.xlabel("Кількість постачальників m")
    plt.ylabel(y_label)
    plt.title(title)
    plt.grid(True, alpha=0.60)
    _place_legend_outside()
    _save_plot(filename)


def plot_improvements(improvement_rows: List[Dict[str, object]], output_dir: Path) -> None:
    if not improvement_rows:
        return

    plot_improvement_metric(
        improvement_rows,
        y_key="mean_F1_improvement_percent",
        y_label="Зменшення витрат F1, %",
        title="Зменшення витрат F1 запропонованого методу\nвідносно конкурентних методів",
        filename=output_dir / "08_F1_improvement_competitive_methods.png",
        baselines_to_show=F1_CLOSE_BASELINES,
    )

    plot_improvement_metric(
        improvement_rows,
        y_key="mean_F1_improvement_percent",
        y_label="Зменшення витрат F1, %",
        title="Зменшення витрат F1 запропонованого методу\nвідносно базових евристик БЛ-1–БЛ-4",
        filename=output_dir / "09_F1_improvement_baseline_heuristics.png",
        baselines_to_show=F1_HEURISTIC_BASELINES,
    )

    plot_improvement_metric(
        improvement_rows,
        y_key="mean_F2_improvement_percent",
        y_label="Зміна надійності F2_norm, %",
        title="Зміна нормованої надійності F2 запропонованого методу\nвідносно методів порівняння",
        filename=output_dir / "10_F2_reliability_change.png",
    )


# ============================================================
# 9. CLI
# ============================================================


def parse_m_values(raw: str) -> List[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Експериментальне порівняння методів формування замовлень."
    )
    parser.add_argument(
        "--m-values",
        default="10,12,14,16,18,20,22,24,26,28,30",
        help="Список значень кількості постачальників через кому.",
    )
    parser.add_argument("--products", type=int, default=100, help="Кількість видів продукції n.")
    parser.add_argument("--runs", type=int, default=10, help="Кількість незалежних задач для кожного m.")
    parser.add_argument("--base-seed", type=int, default=123, help="Базовий seed для відтворюваності.")
    parser.add_argument("--output-dir", default="experiment_results", help="Папка для результатів.")
    parser.add_argument("--no-plots", action="store_true", help="Не будувати графіки.")
    parser.add_argument("--sa-iterations", type=int, default=1200, help="Максимальна кількість ітерацій SA.")
    parser.add_argument("--sa-time-limit", type=float, default=1.5, help="Ліміт часу SA на одну задачу, с.")
    parser.add_argument("--ts-iterations", type=int, default=900, help="Максимальна кількість ітерацій Tabu Search.")
    parser.add_argument("--ts-time-limit", type=float, default=1.5, help="Ліміт часу Tabu Search на одну задачу, с.")
    parser.add_argument("--ts-tenure", type=int, default=25, help="Довжина tabu-list для Tabu Search.")
    parser.add_argument("--milp-time-limit", type=float, default=2.0, help="Ліміт часу MILP/CP-SAT на одну задачу, с.")
    parser.add_argument("--milp-gap", type=float, default=0.03, help="Допустимий відносний gap для MILP/CP-SAT.")

    args = parser.parse_args()

    global SA_ITERATIONS, SA_TIME_LIMIT_SEC, TS_ITERATIONS, TS_TIME_LIMIT_SEC, TS_TENURE, MILP_TIME_LIMIT_SEC, MILP_RELATIVE_GAP
    SA_ITERATIONS = args.sa_iterations
    SA_TIME_LIMIT_SEC = args.sa_time_limit
    TS_ITERATIONS = args.ts_iterations
    TS_TIME_LIMIT_SEC = args.ts_time_limit
    TS_TENURE = args.ts_tenure
    MILP_TIME_LIMIT_SEC = args.milp_time_limit
    MILP_RELATIVE_GAP = args.milp_gap

    run_experiments(
        m_values=parse_m_values(args.m_values),
        num_products=args.products,
        runs_per_m=args.runs,
        base_seed=args.base_seed,
        output_dir=Path(args.output_dir),
        make_plots=not args.no_plots,
    )


if __name__ == "__main__":
    main()
    # У деяких середовищах Python може довго завершувати процес після імпорту
    # графічних/наукових бібліотек. Файли вже записані, тому завершуємо явно.
    import sys as _sys
    _sys.stdout.flush()
    _sys.stderr.flush()
    os._exit(0)
