def calc_total(items):
    """Sum price * qty."""
    return sum(price * qty for price, qty in items)
