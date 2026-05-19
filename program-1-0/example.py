def objectives(C, B, t, R, x):
    """
    C[i][j] — ціна, B[i][j] — ліміт, t[i] — фіксована вартість замовлення,
    R[i][j] — надійність, x[i][j] — обсяг замовлення.
    """
    m, n = len(C), len(C[0])

    # y_i = 1, якщо постачальник використаний (є хоча б один x_ij > 0)
    y = [1 if any(x[i][j] > 0 for j in range(n)) else 0 for i in range(m)]

    # F1(x) = ΣΣ(C_ij * x_ij) + Σ(t_i * y_i)
    F1 = sum(C[i][j] * x[i][j] for i in range(m) for j in range(n)) + sum(t[i] * y[i] for i in range(m))

    # F2(x) = Σ_j max_{i: x_ij>0}(R_ij)
    F2 = 0.0
    for j in range(n):
        best = 0.0
        for i in range(m):
            if x[i][j] > 0 and R[i][j] > best:
                best = R[i][j]
        F2 += best

    return F1, F2
