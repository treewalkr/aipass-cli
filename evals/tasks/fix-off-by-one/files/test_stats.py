from stats import mean, total


def test_mean():
    assert mean([1, 2, 3]) == 2
    assert mean([10]) == 10


def test_total():
    assert total([1, 2, 3]) == 6


if __name__ == "__main__":
    test_mean()
    test_total()
    print("ok")
