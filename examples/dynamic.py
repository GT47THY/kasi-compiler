"""Unknown values fall back to the tagged runtime instead of failing compilation."""


def inspect(value):
    # `value` has no call-site type information, so it stays dynamic.
    return value


print(inspect(unknown_api()))
print(1 + 2)
