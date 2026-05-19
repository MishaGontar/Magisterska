from __future__ import annotations

import copy
import logging
import random
import time
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Tuple, Optional

# === Налаштування логування у файл {date}.txt + в консоль ===
current_date = datetime.now().strftime("%Y-%m-%d")  # наприклад, 2025-12-10
log_filename = f"{current_date}.txt"

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
    handlers=[
        logging.FileHandler(log_filename, encoding="utf-8"),  # пишемо у файл
        logging.StreamHandler(),  # і в консоль
    ],
)

# Перехоплюємо вбудований print, щоб він логувався
_builtin_print = print  # якщо раптом знадобиться старий print


def print(*args, sep=" ", end="\n", flush=False):
    """Замінений print: імітує стандартний, але пише в лог."""
    text = sep.join(str(a) for a in args)
    logging.info(text)  # піде і у файл, і в консоль
    if flush:
        for handler in logging.getLogger().handlers:
            handler.flush()


# ============================================================
# 1. DATA CLASSES
# ============================================================


@dataclass
class SupplierProduct:
    """Product sold by a supplier."""
    product_name: str
    max_quantity: float  # B_ij
    unit_price: float  # C_ij
    product_rating: float  # in [0, 1]


@dataclass
class Supplier:
    """Supplier with rating, transport cost and product list."""
    name: str
    supplier_rating: float  # in [0, 1]
    transport_cost: float  # t_i
    products: List[SupplierProduct] = field(default_factory=list)


@dataclass
class ProductDemand:
    """Demand for a product (ціла кількість одиниць)."""
    product_name: str
    quantity: int  # S_j


@dataclass
class ModelData:
    """
    Internal representation of the optimization model.

    Includes matrices C_ij, B_ij, R_ij and pre-computed bounds for F1 and F2.
    """
    suppliers: List[Supplier]
    product_names: List[str]
    demands: List[float]  # S_j
    unit_price: List[List[float]]  # C_ij
    capacity: List[List[float]]  # B_ij
    reliability: List[List[float]]  # R_ij

    F1_best: float
    F1_worst: float
    F2_best: float
    F2_worst: float


# ============================================================
# 2. HELPER FUNCTIONS TO BUILD MODEL
# ============================================================


def aggregate_demands(required_products: List[ProductDemand]) -> Tuple[List[str], List[float]]:
    """
    Aggregate demands by product_name and return ordered lists.

    Returns:
        product_names: list of product names (columns j)
        demands: corresponding list of S_j
    """
    aggregated: Dict[str, float] = {}
    for rp in required_products:
        aggregated[rp.product_name] = aggregated.get(rp.product_name, 0.0) + rp.quantity

    product_names = sorted(aggregated.keys())
    demands = [aggregated[name] for name in product_names]
    return product_names, demands


def filter_suppliers_by_rating(
        suppliers: List[Supplier],
        min_supplier_rating: float
) -> List[Supplier]:
    """
    Filter out suppliers with supplier_rating < min_supplier_rating.

    If no suppliers remain, return an empty list (later checks will fail).
    """
    return [s for s in suppliers if s.supplier_rating >= min_supplier_rating]


def build_model_data(
        suppliers: List[Supplier],
        required_products: List[ProductDemand],
        min_supplier_rating: float
) -> ModelData:
    """
    Build ModelData from raw suppliers and demanded products.

    - Filters suppliers by rating.
    - Builds matrices C_ij, B_ij, R_ij.
    - Computes F1 and F2 bounds.

    Raises:
        Exception if demands cannot be satisfied after filtering suppliers.
    """
    # 1) Filter suppliers
    filtered_suppliers = filter_suppliers_by_rating(suppliers, min_supplier_rating)
    if not filtered_suppliers:
        raise Exception("All suppliers were filtered out by min_supplier_rating. No feasible solution.")

    # 2) Aggregate demands and create product index mapping
    product_names, demands = aggregate_demands(required_products)
    name_to_index: Dict[str, int] = {name: idx for idx, name in enumerate(product_names)}

    m = len(filtered_suppliers)
    n = len(product_names)

    # Initialize matrices with zeros
    unit_price = [[0.0 for _ in range(n)] for _ in range(m)]
    capacity = [[0.0 for _ in range(n)] for _ in range(m)]
    reliability = [[0.0 for _ in range(n)] for _ in range(m)]

    # 3) Fill matrices from suppliers/products
    for i, supplier in enumerate(filtered_suppliers):
        for sp in supplier.products:
            if sp.product_name not in name_to_index:
                # Supplier sells products that are not demanded – ignore them.
                continue
            j = name_to_index[sp.product_name]
            capacity[i][j] = sp.max_quantity
            unit_price[i][j] = sp.unit_price
            # Reliability formula (explicitly in a comment for easy modification):
            # R_ij = supplier_rating * product_rating
            reliability[i][j] = supplier.supplier_rating * sp.product_rating

    # 4) Check feasibility: capacity must be enough for each product j
    for j in range(n):
        total_capacity = sum(capacity[i][j] for i in range(m))
        if total_capacity + 1e-9 < demands[j]:
            raise Exception(
                f"Insufficient capacity for product '{product_names[j]}': "
                f"total capacity = {total_capacity}, demand = {demands[j]}"
            )

    # 5) Compute bounds for F1 and F2 based on current suppliers and products
    F1_best, F1_worst = compute_F1_bounds(filtered_suppliers, product_names, demands, unit_price, capacity)
    F2_best, F2_worst = compute_F2_bounds(product_names, reliability, capacity)

    return ModelData(
        suppliers=filtered_suppliers,
        product_names=product_names,
        demands=demands,
        unit_price=unit_price,
        capacity=capacity,
        reliability=reliability,
        F1_best=F1_best,
        F1_worst=F1_worst,
        F2_best=F2_best,
        F2_worst=F2_worst,
    )


# ============================================================
# 3. BOUNDS FOR F1 AND F2
# ============================================================


def compute_F1_bounds(
        suppliers: List[Supplier],
        product_names: List[str],
        demands: List[float],
        unit_price: List[List[float]],
        capacity: List[List[float]],
) -> Tuple[float, float]:
    """
    Compute ideal and worst bounds for F1:

    For each product j:
        Cj_min = min_i C_ij over suppliers that can actually supply j (B_ij > 0)
        Cj_max = max_i C_ij over suppliers that can actually supply j (B_ij > 0)

    Transport:
        t_min = min_i t_i
        t_sum = sum_i t_i

    Then:
        F1_best = sum_j (Cj_min * S_j) + t_min
        F1_worst = sum_j (Cj_max * S_j) + t_sum
    """
    m = len(suppliers)
    n = len(product_names)

    Cj_min_list: List[float] = []
    Cj_max_list: List[float] = []

    for j in range(n):
        candidate_prices = [
            unit_price[i][j]
            for i in range(m)
            if capacity[i][j] > 0.0
        ]
        if not candidate_prices:
            # This should not happen due to earlier feasibility check
            raise Exception(f"No supplier can provide product '{product_names[j]}' when computing F1 bounds.")
        Cj_min = min(candidate_prices)
        Cj_max = max(candidate_prices)
        Cj_min_list.append(Cj_min)
        Cj_max_list.append(Cj_max)

    t_values = [s.transport_cost for s in suppliers]
    t_min = min(t_values)
    t_sum = sum(t_values)

    F1_best = sum(Cj_min_list[j] * demands[j] for j in range(n)) + t_min
    F1_worst = sum(Cj_max_list[j] * demands[j] for j in range(n)) + t_sum

    return F1_best, F1_worst


def compute_F2_bounds(
        product_names: List[str],
        reliability: List[List[float]],
        capacity: List[List[float]],
) -> Tuple[float, float]:
    """
    Compute ideal and worst bounds for F2:

    Best:
        F2_best = sum_j max_i R_ij  (over suppliers with B_ij > 0)
    Worst:
        F2_worst = sum_j min_i R_ij (over suppliers with B_ij > 0)
    """
    m = len(reliability)
    n = len(product_names)

    F2_best = 0.0
    F2_worst = 0.0

    for j in range(n):
        candidate_reliabilities = [
            reliability[i][j]
            for i in range(m)
            if capacity[i][j] > 0.0
        ]
        if not candidate_reliabilities:
            # Should not happen given earlier checks
            raise Exception(f"No supplier can provide product '{product_names[j]}' when computing F2 bounds.")
        F2_best += max(candidate_reliabilities)
        F2_worst += min(candidate_reliabilities)

    return F2_best, F2_worst


# ============================================================
# 4. OBJECTIVE FUNCTIONS AND EVALUATION
# ============================================================


def compute_objectives(model: ModelData, x: List[List[float]]) -> Tuple[float, float]:
    """
    Обчислює F1(X) та F2(X) для заданої матриці x_ij.

    F1(X) = sum_{i,j} x_ij * C_ij
            + sum_i t_i * I[sum_j x_ij > 0]

    F2(X) = sum_{j} max_{i: x_ij > 0} R_ij

    Тобто для кожного товару j беремо максимальну надійність серед
    тих постачальників, у яких реально щось замовили (x_ij > 0).
    Це забезпечує:
      - F2 ∈ [F2_worst, F2_best]
      - F2 ∈ [0, кількість_товарів], бо R_ij ∈ [0, 1]
    """
    m = len(model.suppliers)
    n = len(model.product_names)

    # --- F1: вартість продукції + транспорт ---
    product_cost = 0.0
    for i in range(m):
        for j in range(n):
            if x[i][j] > 0.0:
                product_cost += x[i][j] * model.unit_price[i][j]

    transport_cost = 0.0
    for i, supplier in enumerate(model.suppliers):
        total_qty_from_supplier = sum(x[i][j] for j in range(n))
        if total_qty_from_supplier > 0.0:
            transport_cost += supplier.transport_cost

    F1 = product_cost + transport_cost

    # --- F2: по кожному товару беремо max R_ij серед реально використаних постачальників ---
    F2 = 0.0
    for j in range(n):
        best_r_for_product = 0.0
        for i in range(m):
            if x[i][j] > 0.0:
                r_ij = model.reliability[i][j]
                if r_ij > best_r_for_product:
                    best_r_for_product = r_ij
        F2 += best_r_for_product

    return F1, F2


def compute_alpha_beta(model: ModelData, F1: float, F2: float) -> Tuple[float, float]:
    """
    Compute normalized evaluations:

    alpha_F1(X) = (F1_clamped - F1_best) / (F1_worst - F1_best)  (we minimize F1)
    beta_F2(X)  = (F2_best - F2_clamped) / (F2_best - F2_worst)  (we maximize F2)

    де:
      F1_clamped ∈ [F1_best, F1_worst]
      F2_clamped ∈ [F2_worst, F2_best]

    Це гарантує, що alpha_F1 і beta_F2 ∈ [0, 1], навіть якщо фактичні F1/F2
    виходять за теоретичні "best/worst" межі.
    """
    # Насичуємо F1 і F2 в межах відповідних інтервалів
    F1_clamped = min(max(F1, model.F1_best), model.F1_worst)
    F2_clamped = min(max(F2, model.F2_worst), model.F2_best)

    # Alpha для F1 (витрати, мінімізуємо)
    if abs(model.F1_worst - model.F1_best) < 1e-12:
        alpha_F1 = 0.0
    else:
        alpha_F1 = (F1_clamped - model.F1_best) / (model.F1_worst - model.F1_best)

    # Beta для F2 (надійність, максимізуємо)
    if abs(model.F2_best - model.F2_worst) < 1e-12:
        beta_F2 = 0.0
    else:
        beta_F2 = (model.F2_best - F2_clamped) / (model.F2_best - model.F2_worst)

    # На всяк випадок ще раз підрізаємо в [0, 1] з урахуванням числової похибки
    alpha_F1 = min(max(alpha_F1, 0.0), 1.0)
    beta_F2 = min(max(beta_F2, 0.0), 1.0)

    return alpha_F1, beta_F2


def validate_solution(model: ModelData, x: List[List[float]]) -> None:
    """
    Validate that:
        - For every product j:  sum_i x_ij >= S_j
        - For every (i, j):  0 <= x_ij <= B_ij

    Raises:
        Exception if any assertion fails.
    """
    m = len(model.suppliers)
    n = len(model.product_names)

    # Demand satisfaction
    for j in range(n):
        total_qty = sum(x[i][j] for i in range(m))
        if total_qty + 1e-6 < model.demands[j]:
            raise Exception(
                f"Demand not satisfied for product '{model.product_names[j]}': "
                f"total ordered = {total_qty}, demand = {model.demands[j]}"
            )

    # Capacity constraints
    for i in range(m):
        for j in range(n):
            if x[i][j] < -1e-9:
                raise Exception(
                    f"Negative quantity x[{i}][{j}] = {x[i][j]} for supplier "
                    f"'{model.suppliers[i].name}', product '{model.product_names[j]}'."
                )
            if x[i][j] - model.capacity[i][j] > 1e-6:
                raise Exception(
                    f"Capacity exceeded for supplier '{model.suppliers[i].name}', "
                    f"product '{model.product_names[j]}': x_ij = {x[i][j]}, "
                    f"capacity B_ij = {model.capacity[i][j]}."
                )


def evaluate_solution(
        model: ModelData,
        x: List[List[float]]
) -> Tuple[float, float, float, float, int]:
    """
    Compute F1, F2, alpha_F1, beta_F2 and number of suppliers used, for solution x.
    """
    F1, F2 = compute_objectives(model, x)
    alpha_F1, beta_F2 = compute_alpha_beta(model, F1, F2)
    num_suppliers_used = sum(
        1 for i in range(len(model.suppliers)) if any(x[i][j] > 0.0 for j in range(len(model.product_names)))
    )
    return F1, F2, alpha_F1, beta_F2, num_suppliers_used


# ============================================================
# 5. INITIAL GREEDY SOLUTION (MAXIMUM PRODUCT OVERLAP)
# ============================================================


def build_initial_solution(model: ModelData) -> List[List[float]]:
    """
    Build an initial feasible solution X using the greedy procedure:

    - Compute product overlap for each supplier: number of demanded products they can deliver.
    - Process suppliers in descending overlap order.
    - For each supplier and each demanded product:
        assign min(remaining_demand, supplier_capacity).
    """
    m = len(model.suppliers)
    n = len(model.product_names)

    # Compute overlap for each supplier (how many demanded products they can deliver)
    overlaps: List[int] = []
    for i in range(m):
        count = 0
        for j in range(n):
            if model.capacity[i][j] > 0.0 and model.demands[j] > 0.0:
                count += 1
        overlaps.append(count)

    # Supplier indices sorted by overlap (descending)
    supplier_order = sorted(range(m), key=lambda idx: overlaps[idx], reverse=True)

    # Initialize X with zeros
    x = [[0.0 for _ in range(n)] for _ in range(m)]
    remaining = model.demands[:]

    # Greedy allocation
    for i in supplier_order:
        for j in range(n):
            if remaining[j] <= 0.0:
                continue
            if model.capacity[i][j] <= 0.0:
                continue
            qty = min(remaining[j], model.capacity[i][j])
            if qty <= 0.0:
                continue
            x[i][j] += qty
            remaining[j] -= qty

    # Check all demands are satisfied
    for j in range(n):
        if remaining[j] > 1e-6:
            raise Exception(
                f"Greedy initialization failed to satisfy demand for product "
                f"'{model.product_names[j]}'. Remaining = {remaining[j]}"
            )

    # Final validation (capacity & demand)
    validate_solution(model, x)

    return x


# ============================================================
# 6. IMPROVEMENT / REALLOCATION PHASE (LOCAL SEARCH)
# ============================================================


def improve_solution(model: ModelData, x: List[List[float]]) -> List[List[float]]:
    """
    Виконує локальний пошук для покращення розв'язку x.

    Ідея збережена:
      - Для кожного продукту переносимо кількість від "гірших" постачальників
        до "кращих" (дешевші / надійніші), якщо це покращує alpha_F1 або beta_F2.
      - Потім пробуємо повністю викинути постачальника, якщо всі його обсяги
        можна перерозподілити без погіршення alpha_F1/beta_F2, і тим самим
        зменшити кількість постачальників (економимо транспорт).

    Оптимізації:
      - Для кожного продукту наперед будуємо список "кандидатів-приймачів",
        відсортований за (ціна зростає, надійність спадає).
      - Для кожного "донора" (i_from) дивимось тільки на перші K кращих приймачів.
      - Обмежуємо кількість ітерацій локального пошуку.
    """
    m = len(model.suppliers)
    n = len(model.product_names)

    # Поточні значення критеріїв для вихідного розв'язку
    F1, F2, alpha, beta, num_suppliers_used = evaluate_solution(model, x)
    eps = 1e-9
    max_iterations = 60  # достатньо для покращень, але не дасть зависнути

    # Наперед рахуємо кандидатів-приймачів для кожного продукту:
    # відсортовані за (нижча ціна, вища надійність).
    receiver_candidates_per_product: List[List[int]] = []
    for j in range(n):
        candidates = [i for i in range(m) if model.capacity[i][j] > 0.0]
        candidates.sort(key=lambda i: (model.unit_price[i][j], -model.reliability[i][j]))
        receiver_candidates_per_product.append(candidates)

    TOP_K_RECEIVERS = 5  # для кожного донора розглядаємо не більше K кращих приймачів

    iteration = 0
    while iteration < max_iterations:
        iteration += 1
        improved = False

        # --------------------------------------------------------
        # 1) RE-ALLOCATION PHASE: переносимо обсяги між постачальниками
        # --------------------------------------------------------
        for j in range(n):
            # Донори для продукту j: ті постачальники, які реально щось постачають
            donors = [i for i in range(m) if x[i][j] > 1e-9]
            if not donors:
                continue

            # Донорів сортуємо від "гірших" до "кращих":
            # вища ціна, нижча надійність ─ гірший
            donors.sort(
                key=lambda i: (-model.unit_price[i][j], model.reliability[i][j])
            )

            for i_from in donors:
                qty_from = x[i_from][j]
                if qty_from <= 1e-9:
                    continue

                # Кандидати-приймачі: перші TOP_K_RECEIVERS найкращих (за ціною/надійністю),
                # окрім самого i_from
                receivers = [
                    i for i in receiver_candidates_per_product[j]
                    if i != i_from
                ][:TOP_K_RECEIVERS]

                for i_to in receivers:
                    # Скільки ще може прийняти i_to по продукту j
                    cap_remaining = model.capacity[i_to][j] - x[i_to][j]
                    if cap_remaining <= 1e-9:
                        continue

                    # Переносимо максимум, що можливо (можна зробити й часткові переносим)
                    delta = min(qty_from, cap_remaining)
                    if delta <= 1e-9:
                        continue

                    candidate_x = [row[:] for row in x]
                    candidate_x[i_from][j] -= delta
                    candidate_x[i_to][j] += delta

                    F1_c, F2_c, alpha_c, beta_c, num_suppliers_c = evaluate_solution(model, candidate_x)

                    better = False
                    # Покращення по хоча б одному нормованому критерію
                    if alpha_c < alpha - eps or beta_c < beta - eps:
                        better = True
                    # Або ті ж alpha/beta, але менше постачальників
                    elif (
                            abs(alpha_c - alpha) <= eps
                            and abs(beta_c - beta) <= eps
                            and num_suppliers_c < num_suppliers_used
                    ):
                        better = True

                    if better:
                        x = candidate_x
                        F1, F2, alpha, beta, num_suppliers_used = (
                            F1_c,
                            F2_c,
                            alpha_c,
                            beta_c,
                            num_suppliers_c,
                        )
                        improved = True
                        break  # виходимо з receivers
                if improved:
                    break  # виходимо з donors
            if improved:
                break  # виходимо з продукту j

        # --------------------------------------------------------
        # 2) TRY TO REMOVE "WEAK" SUPPLIERS
        # --------------------------------------------------------
        if not improved:
            for i_remove in range(m):
                # Якщо постачальник i_remove вже нічого не постачає ─ пропускаємо
                if sum(x[i_remove][j] for j in range(n)) <= 1e-9:
                    continue

                candidate_x = [row[:] for row in x]
                success = True

                # Пробуємо перекинути всі його обсяги на інших постачальників
                for j in range(n):
                    qty = candidate_x[i_remove][j]
                    if qty <= 1e-9:
                        continue

                    remaining_to_move = qty

                    # Ті ж кандидати-приймачі, що і вище, але без i_remove
                    receivers = [
                        i for i in receiver_candidates_per_product[j]
                        if i != i_remove
                    ]

                    for k in receivers:
                        cap_rem = model.capacity[k][j] - candidate_x[k][j]
                        if cap_rem <= 1e-9:
                            continue
                        move_delta = min(cap_rem, remaining_to_move)
                        if move_delta <= 1e-9:
                            continue
                        candidate_x[k][j] += move_delta
                        remaining_to_move -= move_delta
                        if remaining_to_move <= 1e-9:
                            break

                    candidate_x[i_remove][j] = 0.0
                    if remaining_to_move > 1e-6:
                        # Не змогли повністю перекинути цей продукт
                        success = False
                        break

                if not success:
                    continue

                F1_c, F2_c, alpha_c, beta_c, num_suppliers_c = evaluate_solution(model, candidate_x)

                # Приймаємо, якщо alpha_F1 та beta_F2 не гірші, а постачальників менше
                if (
                        alpha_c <= alpha + eps
                        and beta_c <= beta + eps
                        and num_suppliers_c < num_suppliers_used
                ):
                    x = candidate_x
                    F1, F2, alpha, beta, num_suppliers_used = (
                        F1_c,
                        F2_c,
                        alpha_c,
                        beta_c,
                        num_suppliers_c,
                    )
                    improved = True
                    break  # виходимо з циклу по i_remove

        # Якщо жодних покращуючих рухів не знайшли ─ локальний пошук завершено
        if not improved:
            break

    # Перевіряємо коректність фінального розв'язку
    validate_solution(model, x)

    return x


# ============================================================
# 7. MAIN SOLVER AND OUTPUT STRUCTURE
# ============================================================


def build_orders_output(model: ModelData, x: List[List[float]], F1: float, F2: float) -> Dict:
    """
    Build the output structure as required:

    {
      "total_cost": <float>,                # total F1 cost (including transport)
      "F1": <float>,
      "F2": <float>,
      "alpha_F1": <float>,
      "beta_F2": <float>,
      "orders": [
          {
            "supplier_name": str,
            "transport_cost": float,
            "items": [
                {
                  "product_name": str,
                  "quantity": float,
                  "unit_price": float,
                  "line_cost": float
                }
            ],
            "supplier_products_cost": float,
            "supplier_total_cost": float
          },
          ...
      ]
    }
    """
    alpha_F1, beta_F2 = compute_alpha_beta(model, F1, F2)

    m = len(model.suppliers)
    n = len(model.product_names)

    orders: List[Dict] = []
    total_cost = 0.0

    for i in range(m):
        # Collect items ordered from supplier i
        items: List[Dict] = []
        supplier_product_cost = 0.0
        for j in range(n):
            qty = x[i][j]
            if qty <= 0.0:
                continue
            price = model.unit_price[i][j]
            line_cost = qty * price
            supplier_product_cost += line_cost
            items.append(
                {
                    "product_name": model.product_names[j],
                    "quantity": qty,
                    "unit_price": price,
                    "line_cost": line_cost,
                }
            )

        if not items:
            continue  # Supplier not used

        transport_cost = model.suppliers[i].transport_cost
        supplier_total_cost = supplier_product_cost + transport_cost
        total_cost += supplier_total_cost

        order_entry = {
            "supplier_name": model.suppliers[i].name,
            "transport_cost": transport_cost,
            "items": items,
            "supplier_products_cost": supplier_product_cost,
            "supplier_total_cost": supplier_total_cost,
        }
        orders.append(order_entry)

    # Sanity check: F1 should match total_cost (up to numerical tolerance)
    if abs(F1 - total_cost) > 1e-6:
        raise Exception(
            f"Inconsistent F1 and total_cost: F1 = {F1}, total_cost from orders = {total_cost}"
        )

    return {
        "total_cost": total_cost,
        "F1": F1,
        "F2": F2,
        "alpha_F1": alpha_F1,
        "beta_F2": beta_F2,
        "orders": orders,
    }


def solve_order_optimization(
        suppliers: List[Supplier],
        required_products: List[ProductDemand],
        min_supplier_rating: float,
) -> Dict:
    """
    Main function to:

    - Build ModelData.
    - Construct initial greedy solution.
    - Improve it via local search.
    - Evaluate and build final output object.
    """
    model = build_model_data(suppliers, required_products, min_supplier_rating)
    x_initial = build_initial_solution(model)
    x_final = improve_solution(model, x_initial)
    F1, F2 = compute_objectives(model, x_final)
    validate_solution(model, x_final)
    result = build_orders_output(model, x_final, F1, F2)
    return result


# ============================================================
# 8. RANDOM DATA GENERATOR FOR STATIC BASE MODEL
# ============================================================


def fix_capacities_for_demands(
        suppliers: List[Supplier],
        required_products: List[ProductDemand],
) -> None:
    """
    Ensure that for each demanded product, the sum of max_quantity across suppliers
    is at least the demand.

    Працюємо з ЦІЛИМИ потужностями: якщо не вистачає, додаємо цілу кількість.
    """
    product_names, demands = aggregate_demands(required_products)
    name_to_index = {name: idx for idx, name in enumerate(product_names)}

    m = len(suppliers)
    n = len(product_names)
    capacity = [[0.0 for _ in range(n)] for _ in range(m)]

    for i, supplier in enumerate(suppliers):
        for sp in supplier.products:
            if sp.product_name in name_to_index:
                j = name_to_index[sp.product_name]
                capacity[i][j] += sp.max_quantity

    for j, pname in enumerate(product_names):
        total_cap = sum(capacity[i][j] for i in range(m))
        demand_j = demands[j]
        if total_cap + 1e-9 >= demand_j:
            continue

        deficit = demand_j - total_cap  # скільки не вистачає
        # Вибираємо випадкового постачальника, якому збільшимо потужність
        idx = random.randrange(m)
        existing = None
        for sp in suppliers[idx].products:
            if sp.product_name == pname:
                existing = sp
                break

        # Додаємо запас (20%) і округлюємо вгору до цілого
        extra = int(deficit * 1.2 + 0.9999)
        if extra <= 0:
            extra = 1

        if existing is not None:
            existing.max_quantity += extra
        else:
            suppliers[idx].products.append(
                SupplierProduct(
                    product_name=pname,
                    max_quantity=extra,
                    unit_price=random.uniform(10.0, 100.0),
                    product_rating=random.uniform(0.5, 1.0),
                )
            )


def generate_base_dataset(
        num_suppliers: int = 30,
        num_products: int = 100,
        seed: Optional[int] = None,
) -> Tuple[List[Supplier], List[ProductDemand], float]:
    """
    Generate static base model for experiments:

    - Exactly `num_suppliers` suppliers.
    - Exactly `num_products` demanded products (fixed set).
    - ЦІЛІ попити S_j та потужності B_ij (max_quantity).
    """
    if seed is not None:
        random.seed(seed)

    product_names = [f"A{j + 1}" for j in range(num_products)]

    # === Попит S_j: цілі числа ===
    required_products: List[ProductDemand] = []
    for pname in product_names:
        quantity = random.randint(100, 500)  # ціла кількість
        required_products.append(ProductDemand(product_name=pname, quantity=quantity))

    # === Постачальники ===
    suppliers: List[Supplier] = []
    for i in range(num_suppliers):
        name = f"P{i + 1}"
        supplier_rating = random.uniform(0.5, 1.0)
        transport_cost = random.uniform(1000.0, 10000.0)

        # К-сть різних товарів у постачальника
        min_products = min(50, num_products)
        max_products = min(300, num_products)
        num_supplier_products = random.randint(min_products, max_products)
        product_indices = random.sample(range(num_products), num_supplier_products)

        products: List[SupplierProduct] = []
        for idx in product_indices:
            demand_j = required_products[idx].quantity  # вже ціле
            # Діапазон потужності у цілих
            min_cap = max(1, int(0.3 * demand_j))
            max_cap = max(min_cap, int(1.5 * demand_j))
            max_quantity = random.randint(min_cap, max_cap)  # ЦІЛА потужність

            unit_price = random.uniform(10.0, 100.0)
            product_rating = random.uniform(0.5, 1.0)
            products.append(
                SupplierProduct(
                    product_name=product_names[idx],
                    max_quantity=max_quantity,
                    unit_price=unit_price,
                    product_rating=product_rating,
                )
            )

        suppliers.append(
            Supplier(
                name=name,
                supplier_rating=supplier_rating,
                transport_cost=transport_cost,
                products=products,
            )
        )

    # Догарантовуємо, що сумарна потужність по кожному товару ≥ попиту
    fix_capacities_for_demands(suppliers, required_products)

    min_supplier_rating = 0.5
    return suppliers, required_products, min_supplier_rating


# ============================================================
# 9. EXPERIMENTS
# ============================================================


def print_solution_summary(result: Dict, label: str = "") -> None:
    """
    Короткий підсумок знайденого розв’язку (українською) +
    детальна структура замовлень по кожному постачальнику.
    """
    if label:
        print(label)

    print(f"  F1 (загальні витрати):         {result['F1']:.2f}")
    print(f"  F2 (довіра постачань):         {result['F2']:.4f}")
    print(f"  α(F1) – відносне значення:     {result['alpha_F1']:.4f}")
    print(f"  β(F2) – відносне значення:     {result['beta_F2']:.4f}")
    print(f"  Витрати загалом (F1):          {result['total_cost']:.2f}")

    suppliers_used = len(result["orders"])
    print(f"  Кількість задіяних постачальників: {suppliers_used}")

    if suppliers_used == 0:
        print("  📌 Жоден постачальник не використаний (усі x_ij = 0).")
        return

    print("  📌 Структура замовлень по постачальниках:")

    for order in result["orders"]:
        supplier_name = order["supplier_name"]
        items = order["items"]
        products_cost = order["supplier_products_cost"]
        transport = order["transport_cost"]
        total_supplier_cost = order["supplier_total_cost"]

        print(
            f"    ▸ Постачальник {supplier_name}: "
            f"{len(items)} товарів, "
            f"вартість товарів = {products_cost:.2f}, "
            f"перевезення = {transport:.2f}, "
            f"разом = {total_supplier_cost:.2f}"
        )

        if not items:
            print("        (для цього постачальника немає жодного товару)")
            continue

        # Деталізація по товарах цього постачальника
        print("        Замовлені товари:")
        for item in items:
            pname = item["product_name"]
            qty = item["quantity"]
            price = item["unit_price"]
            line_cost = item["line_cost"]

            qty_int = int(round(qty))

            print(
                f"          - {pname}: "
                f"кількість = {qty_int}, "
                f"ціна = {price:.2f}, "
                f"вартість = {line_cost:.2f}"
            )


def experiment_change_demands(
        base_suppliers: List[Supplier],
        base_demands: List[ProductDemand],
        min_supplier_rating: float,
) -> None:
    """Експеримент 1: змінюємо загальний попит S_j."""
    print("\n=== Експеримент 1: Зміна загального попиту S_j ===")

    # 10 рівнів масштабу попиту для графіків
    factors = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9, 2.1, 2.3]

    for factor in factors:
        # ❗ тут була помилка: d.demand → d.quantity
        demands_scaled = [
            ProductDemand(d.product_name, int(round(d.quantity * factor)))
            for d in base_demands
        ]
        print(f"\n--- Фактор попиту: {factor:.2f} ---")
        print(f"  Постачальників: {len(base_suppliers)}, товарів: {len(demands_scaled)}")
        t0 = time.perf_counter()
        try:
            result = solve_order_optimization(base_suppliers, demands_scaled, min_supplier_rating)
        except Exception as e:
            t1 = time.perf_counter()
            print(f"  [Неможливо задовольнити попит / помилка] {e} (Час роботи процесора: {t1 - t0:.4f}s)")
            continue
        t1 = time.perf_counter()
        print_solution_summary(result, label=f"  Час роботи процесора: {t1 - t0:.4f}s")


def experiment_change_number_of_suppliers(
        base_suppliers: List[Supplier],
        base_demands: List[ProductDemand],
        min_supplier_rating: float,
) -> None:
    """Експеримент 2: змінюємо кількість постачальників m."""
    print("\n=== Експеримент 2: Зміна кількості постачальників m ===")

    # 10 різних значень кількості постачальників для графіків
    m_values = [5, 8, 11, 14, 17, 20, 23, 26, 28, 30]

    for m_cur in m_values:
        if m_cur > len(base_suppliers):
            continue
        suppliers_sub = base_suppliers[:m_cur]
        print(f"\n--- Постачальників: {m_cur}, товарів: {len(base_demands)} ---")
        t0 = time.perf_counter()
        try:
            result = solve_order_optimization(suppliers_sub, base_demands, min_supplier_rating)
        except Exception as e:
            t1 = time.perf_counter()
            print(f"  [Неможливо / помилка] {e} (Час роботи процесора: {t1 - t0:.4f}s)")
            continue
        t1 = time.perf_counter()
        print_solution_summary(result, label=f"  Час роботи процесора: {t1 - t0:.4f}s")


def experiment_change_supplier_ratings(
        base_suppliers: List[Supplier],
        base_demands: List[ProductDemand],
        min_supplier_rating: float,
) -> None:
    """Експеримент 3: систематична зміна рейтингів постачальників."""
    print("\n=== Експеримент 3: Зміна рейтингів постачальників ===")
    # 10 рівнів масштабування інтегрального рейтингу постачальника
    # (< 1.0 — погіршуємо репутацію, > 1.0 — покращуємо)
    factors = [0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2]

    for factor in factors:
        suppliers_mod = copy.deepcopy(base_suppliers)
        for s in suppliers_mod:
            new_rating = s.supplier_rating * factor
            # обрізаємо в межах [min_supplier_rating, 1.0]
            if new_rating < min_supplier_rating:
                new_rating = min_supplier_rating
            if new_rating > 1.0:
                new_rating = 1.0
            s.supplier_rating = new_rating

        print(f"\n--- Рейтинговий фактор постачальників: {factor:.2f} ---")
        t0 = time.perf_counter()
        try:
            result = solve_order_optimization(suppliers_mod, base_demands, min_supplier_rating)
        except Exception as e:
            t1 = time.perf_counter()
            print(f"  [Неможливо / помилка] {e} (Час роботи процесора: {t1 - t0:.4f}s)")
            continue
        t1 = time.perf_counter()
        print_solution_summary(result, label=f"  Час роботи процесора: {t1 - t0:.4f}s")


def experiment_change_unit_prices(
        base_suppliers: List[Supplier],
        base_demands: List[ProductDemand],
        min_supplier_rating: float,
) -> None:
    """Експеримент 4: зміна цін C_ij."""
    print("\n=== Експеримент 4: Зміна цін C_ij ===")

    # 10 рівнів масштабування цін для графіків
    factors = [0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3, 1.4]

    for factor in factors:
        suppliers_mod = copy.deepcopy(base_suppliers)
        for s in suppliers_mod:
            for p in s.products:
                p.unit_price = int(round(p.unit_price * factor))

        print(f"\n--- Фактор цін: {factor:.2f} ---")
        t0 = time.perf_counter()
        try:
            result = solve_order_optimization(suppliers_mod, base_demands, min_supplier_rating)
        except Exception as e:
            t1 = time.perf_counter()
            print(f"  [Неможливо / помилка] {e} (Час роботи процесора: {t1 - t0:.4f}s)")
            continue
        t1 = time.perf_counter()
        print_solution_summary(result, label=f"  Час роботи процесора: {t1 - t0:.4f}s")


def experiment_change_transport_costs(
        base_suppliers: List[Supplier],
        base_demands: List[ProductDemand],
        min_supplier_rating: float,
) -> None:
    """Експеримент 5: зміна транспортних витрат t_i."""
    print("\n=== Експеримент 5: Зміна транспортних витрат t_i ===")

    # 10 рівнів масштабування транспортних витрат для графіків
    factors = [0.4, 0.6, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.6]

    for factor in factors:
        suppliers_mod = copy.deepcopy(base_suppliers)
        for s in suppliers_mod:
            s.transport_cost = int(round(s.transport_cost * factor))

        print(f"\n--- Фактор транспортних витрат: {factor:.2f} ---")
        t0 = time.perf_counter()
        try:
            result = solve_order_optimization(suppliers_mod, base_demands, min_supplier_rating)
        except Exception as e:
            t1 = time.perf_counter()
            print(f"  [Неможливо / помилка] {e} (Час роботи процесора: {t1 - t0:.4f}s)")
            continue
        t1 = time.perf_counter()
        print_solution_summary(result, label=f"  Час роботи процесора: {t1 - t0:.4f}s")


def experiment_change_capacities(
        base_suppliers: List[Supplier],
        base_demands: List[ProductDemand],
        min_supplier_rating: float,
) -> None:
    """Експеримент 6: зміна максимальних кількостей B_ij."""
    print("\n=== Експеримент 6: Зміна максимально можливих кількостей B_ij ===")

    # 10 рівнів масштабування потужностей для графіків
    factors = [0.6, 0.75, 0.85, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.6]

    for factor in factors:
        suppliers_mod = copy.deepcopy(base_suppliers)
        for s in suppliers_mod:
            for p in s.products:
                p.max_quantity = int(round(p.max_quantity * factor))

        print(f"\n--- Фактор потужностей: {factor:.2f} ---")
        t0 = time.perf_counter()
        try:
            result = solve_order_optimization(suppliers_mod, base_demands, min_supplier_rating)
        except Exception as e:
            t1 = time.perf_counter()
            print(f"  [Неможливо / помилка] {e} (Час роботи процесора: {t1 - t0:.4f}s)")
            continue
        t1 = time.perf_counter()
        print_solution_summary(result, label=f"  Час роботи процесора: {t1 - t0:.4f}s")


def experiment_joint_ratings(
        base_suppliers: List[Supplier],
        base_demands: List[ProductDemand],
        min_supplier_rating: float,
) -> None:
    """Експеримент 7: одночасна зміна інтегральних рейтингів постачальників і рейтингів товарів."""
    print("\n=== Експеримент 7: Спільна зміна рейтингів постачальника та товару ===")

    # 10 рівнів одночасної зміни рейтингів постачальника й товару для графіків
    factors = [0.6, 0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2]

    for factor in factors:
        suppliers_mod = copy.deepcopy(base_suppliers)
        for s in suppliers_mod:
            new_rating = s.supplier_rating * factor
            if new_rating < min_supplier_rating:
                new_rating = min_supplier_rating
            if new_rating > 1.0:
                new_rating = 1.0
            s.supplier_rating = new_rating

            for p in s.products:
                new_pr = p.product_rating * factor
                if new_pr < 0.0:
                    new_pr = 0.0
                if new_pr > 1.0:
                    new_pr = 1.0
                p.product_rating = new_pr

        print(f"\n--- Спільний рейтинговий фактор (постачальник + товар): {factor:.2f} ---")
        t0 = time.perf_counter()
        try:
            result = solve_order_optimization(suppliers_mod, base_demands, min_supplier_rating)
        except Exception as e:
            t1 = time.perf_counter()
            print(f"  [Неможливо / помилка] {e} (Час роботи процесора: {t1 - t0:.4f}s)")
            continue
        t1 = time.perf_counter()
        print_solution_summary(result, label=f"  Час роботи процесора: {t1 - t0:.4f}s")


def print_base_dataset_info(base_suppliers: List[Supplier], base_demands: List[ProductDemand]) -> None:
    """
    Детальна характеристика згенерованої бази (українською):

    - скільки постачальників і скільки затребуваних товарів;
    - діапазони попиту, цін, потужностей, транспортних витрат, рейтингів;
    - ПОВНИЙ список усіх затребуваних товарів:
        • попит S_j;
        • які постачальники його продають;
        • ціна, max кількість, рейтинг постачальника, рейтинг товару.
    """

    num_suppliers = len(base_suppliers)
    num_products = len(base_demands)

    # Діапазони попиту
    demand_values = [p.quantity for p in base_demands]
    min_demand = min(demand_values)
    max_demand = max(demand_values)

    # Кількість різних товарів у постачальників
    products_per_supplier = [len(s.products) for s in base_suppliers]
    min_pps = min(products_per_supplier)
    max_pps = max(products_per_supplier)

    prices: List[float] = []
    capacities: List[float] = []
    s_ratings: List[float] = []
    p_ratings: List[float] = []
    t_costs: List[float] = []

    for s in base_suppliers:
        s_ratings.append(s.supplier_rating)
        t_costs.append(s.transport_cost)
        for sp in s.products:
            prices.append(sp.unit_price)
            capacities.append(sp.max_quantity)
            p_ratings.append(sp.product_rating)
    print("\n=== Базовий набір даних для експериментів ===")
    print(f"Постачальників:                  {num_suppliers}")
    print(f"Запитуваних товарів:             {num_products}")
    print(f"  Попит на товар S_j:            {int(min_demand)} .. {int(max_demand)} од.")
    print(f"  Асортимент постачальника:      {min_pps} .. {max_pps} різних товарів")

    print("\n  Реальні діапазони параметрів моделі:")
    print(f"    Ціни C_ij:                   {min(prices):.2f} .. {max(prices):.2f}")
    print(f"    Потужності B_ij:             {min(capacities):.1f} .. {max(capacities):.1f}")
    print(f"    Транспортні витрати t_i:     {min(t_costs):.2f} .. {max(t_costs):.2f}")
    print(f"    Рейтинг постачальника:       {min(s_ratings):.2f} .. {max(s_ratings):.2f}")
    print(f"    Рейтинг товару:              {min(p_ratings):.2f} .. {max(p_ratings):.2f}")

    print("\n  Детальна інформація про всі затребувані товари:")

    for pd in base_demands:
        # Шукаємо, хто продає цей товар
        supplier_options = []
        for s in base_suppliers:
            for sp in s.products:
                if sp.product_name == pd.product_name:
                    supplier_options.append(
                        (
                            s.name,
                            sp.unit_price,
                            sp.max_quantity,
                            s.supplier_rating,
                            sp.product_rating,
                        )
                    )

        supplier_count = len(supplier_options)
        print(
            f"\n    ▸ Товар {pd.product_name}: "
            f"попит = {int(pd.quantity)} од., "
            f"продають {supplier_count} постачальників"
        )

        if supplier_count == 0:
            print("       (жоден постачальник не продає цей товар — це аномалія)")
            continue

        # Відсортуємо постачальників за ціною (зростання), потім за рейтингом (спадання)
        supplier_options.sort(key=lambda x: (x[1], -x[3], -x[4]))

        print("       Постачальники, що продають цей товар:")
        for (s_name, price, max_q, s_rating, p_rating) in supplier_options:
            print(
                f"         - {s_name}: "
                f"ціна = {price:.2f}, "
                f"макс. кількість = {int(round(max_q))} од., "
                f"рейтинг постачальника = {s_rating:.2f}, "
                f"рейтинг товару = {p_rating:.2f}"
            )


def run_experiments() -> None:
    """
    Run all experiment families on a static base dataset.
    """
    base_suppliers, base_demands, min_supplier_rating = generate_base_dataset(
        num_suppliers=30,
        num_products=100,
        seed=123,
    )

    print_base_dataset_info(base_suppliers, base_demands)

    experiment_change_demands(base_suppliers, base_demands, min_supplier_rating)
    experiment_change_number_of_suppliers(base_suppliers, base_demands, min_supplier_rating)
    experiment_change_supplier_ratings(base_suppliers, base_demands, min_supplier_rating)
    experiment_change_unit_prices(base_suppliers, base_demands, min_supplier_rating)
    experiment_change_transport_costs(base_suppliers, base_demands, min_supplier_rating)
    experiment_change_capacities(base_suppliers, base_demands, min_supplier_rating)
    experiment_joint_ratings(base_suppliers, base_demands, min_supplier_rating)


# ============================================================
# 10. VERIFICATION EXAMPLE FROM EXCEL
# ============================================================


def verify_example_instance() -> None:
    """
    Verification function for the Excel-based example.

    Builds the given data set and X_test, and checks that:

        product_cost  == 163260
        transport_cost == 22800
        F1_total      == 186060

    Raises AssertionError if any value differs.
    """
    # Demands S_j
    demands = [650, 740, 920, 480]  # A1, A2, A3, A4

    # Transport costs t_i
    t = [5000, 8000, 6500, 10000, 4000, 3500, 4800, 2500]

    # Unit prices C_ij (rows = suppliers P1..P8, columns = A1..A4)
    C = [
        [45, 80, 0, 0],
        [50, 0, 0, 85],
        [0, 79, 38, 84],
        [0, 76, 40, 0],
        [52, 79, 38, 78],
        [0, 71, 0, 78],
        [51, 77, 37, 0],
        [54, 74, 39, 80],
    ]

    # Capacities B_ij
    B = [
        [120, 250, 0, 0],
        [200, 0, 0, 110],
        [0, 300, 400, 200],
        [0, 150, 500, 0],
        [350, 70, 300, 250],
        [0, 200, 0, 50],
        [100, 280, 120, 0],
        [90, 220, 260, 80],
    ]

    # Reliabilities R_ij (not essential for F1 verification but constructed anyway)
    R = [
        [0.68, 0.51, 0.00, 0.00],
        [0.71, 0.00, 0.00, 0.74],
        [0.00, 0.70, 0.73, 0.65],
        [0.00, 0.82, 0.62, 0.00],
        [0.83, 0.40, 0.52, 0.78],
        [0.00, 0.97, 0.00, 0.91],
        [0.85, 0.91, 0.94, 0.00],
        [0.76, 0.59, 0.74, 0.65],
    ]

    # Fixed solution X_test
    X_test = [
        [120, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 240, 400, 150],
        [0, 0, 0, 0],
        [350, 0, 300, 250],
        [0, 0, 0, 0],
        [100, 280, 120, 0],
        [80, 220, 100, 80],
    ]

    # 1) product_cost = sum_i sum_j x_ij * C_ij
    product_cost = 0
    for i in range(8):
        for j in range(4):
            product_cost += X_test[i][j] * C[i][j]

    # 2) transport_cost = sum_i t_i * I[sum_j x_ij > 0]
    transport_cost = 0
    for i in range(8):
        if sum(X_test[i]) > 0:
            transport_cost += t[i]

    F1_total = product_cost + transport_cost

    # 3) Assertions
    assert product_cost == 163260, f"product_cost = {product_cost}, expected 163260"
    assert transport_cost == 22800, f"transport_cost = {transport_cost}, expected 22800"
    assert F1_total == 186060, f"F1_total = {F1_total}, expected 186060"


# ============================================================
# 11. MAIN ENTRY POINT
# ============================================================

if __name__ == "__main__":
    # 1) Run verification example BEFORE any demos/experiments
    try:
        verify_example_instance()
        print("[OK] Excel verification example passed.")
    except AssertionError as e:
        print("[ERROR] Verification example failed:", e)
        raise SystemExit(1)
    except Exception as e:
        print("[ERROR] Verification example raised an unexpected exception:", e)
        raise SystemExit(1)

    # 2) Build a small random demo dataset and run the algorithm once
    print("\n=== Демонстрація на невеликому випадковому наборі даних ===")
    demo_suppliers, demo_demands, demo_min_rating = generate_base_dataset(
        num_suppliers=10,
        num_products=20,
        seed=42,
    )
    t0_demo = time.perf_counter()
    demo_result = solve_order_optimization(demo_suppliers, demo_demands, demo_min_rating)
    t1_demo = time.perf_counter()
    print_solution_summary(demo_result, label=f"  Час роботи процесора: {t1_demo - t0_demo:.4f}s")
    print("\n  Деталі замовлення (демо):")
    for order in demo_result["orders"]:
        print(f"    Постачальник {order['supplier_name']}: "
              f"вартість продукції={order['supplier_products_cost']:.2f}, "
              f"транспорт={order['transport_cost']:.2f}, "
              f"загальний={order['supplier_total_cost']:.2f}")

    # 3) Run experiment families on static base model
    run_experiments()
