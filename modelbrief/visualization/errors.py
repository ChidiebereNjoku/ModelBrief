from ..metrics.shapes import align_target


def largest_errors(y, pred, n=10):
    y, pred = align_target(y, pred)
    return sorted(
        [
            {"index": i, "actual": float(a), "predicted": float(b), "absolute_error": float(abs(a - b))}
            for i, (a, b) in enumerate(zip(y, pred))
        ],
        key=lambda x: x["absolute_error"],
        reverse=True,
    )[:n]
