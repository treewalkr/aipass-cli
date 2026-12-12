def slugify(title: str) -> str:
    """Turn a title into a URL slug.

    - lowercase
    - every run of characters that are not a-z or 0-9 becomes a single "-"
    - no leading or trailing "-"

    >>> slugify("Hello, World!")
    'hello-world'
    """
    raise NotImplementedError
