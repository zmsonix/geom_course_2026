def bisection(f, a, b, eps):
    if f(a) == 0:
        return a

    if f(b) == 0:
        return b

    if f(a) * f(b) >= 0:
        print("Условие f(a)*f(b) < 0 не выполнено")
        return None

    while (b - a) >= eps:
        c = (a + b) / 2.0

        if f(c) == 0:
            return c
        elif f(a) * f(c) < 0:
            b = c
        else:
            a = c

    return (a + b) / 2.0


def main():
    def f(x):
        return x**2 - 4

    a = 0
    b = 5
    eps = 1e-4

    root = bisection(f, a, b, eps)

    if root is not None:
        print(f"Корень: {root}")
        print(f"f(x) = {f(root)}")


if __name__ == "__main__":
    main()