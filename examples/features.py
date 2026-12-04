"""Dynamic runtime features: dicts, comprehensions, imports and degraded statements."""

scores = {"Mike": 10, "Lerato": 20}
scores["Sipho"] = 30
print(scores["Lerato"])
print(len(scores))
print("Mike" in scores)

values = [x * 2 for x in range(5) if x % 2 == 0]
print(values)

lookup = {str(i): i * i for i in range(3)}
print(lookup["2"])

try:
    print("safe")
except Exception:
    print("bad")

import math

print(math.sqrt)
