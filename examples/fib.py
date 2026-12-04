"""Integer recursion: everything is inferred as int, so no boxed objects."""


def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)


print(fib(30))
