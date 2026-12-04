"""Classes/methods plus keyword arguments, *args and **kwargs."""

class Greeter:
    def __init__(self, name):
        self.name = name

    def greet(self):
        return "Hello, " + self.name

g = Greeter("Mike")
print(g.greet())

def total(a, *rest, **options):
    result = a
    for value in rest:
        result = result + value
    return result

print(total(1, 2, 3, extra=4))

def describe(name, *, prefix="Value: "):
    return prefix + name

print(describe("score", prefix="Result: "))
print(describe("score"))
