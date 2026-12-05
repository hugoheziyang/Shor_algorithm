"""Exact, cached orders using a single factorization of N and phi(N)."""

import math

import numpy as np

from .common import _integer


ORDER_FILTERS = ("all", "non-power-of-two")


def prime_factorization(number):
    """Trial division for the moderate-size classical simulation instances."""
    number = _integer(number, "number")
    factors = {}
    divisor = 2
    while divisor * divisor <= number:
        while number % divisor == 0:
            factors[divisor] = factors.get(divisor, 0) + 1
            number //= divisor
        divisor = 3 if divisor == 2 else divisor + 2
    if number > 1:
        factors[number] = factors.get(number, 0) + 1
    return factors


class ExactOrderOracle:
    def __init__(self, N):
        self.N = _integer(N, "N", 4)
        self.factors = prime_factorization(self.N)
        self.phi = self.N
        for prime in self.factors:
            self.phi = self.phi // prime * (prime - 1)
        self.eligible_base_count = self.phi - 2  # Exclude 1 and N-1.
        if self.eligible_base_count < 1:
            raise ValueError(f"N={N} has no eligible coprime bases in 2 <= a <= N-2")
        self.phi_factors = prime_factorization(self.phi)
        prime_power_exponents = []
        for prime, power in self.factors.items():
            if prime == 2 and power >= 3:
                prime_power_exponents.append(2 ** (power - 2))
            else:
                prime_power_exponents.append((prime - 1) * prime ** (power - 1))
        self.group_exponent = math.lcm(*prime_power_exponents)
        self.group_exponent_factors = prime_factorization(self.group_exponent)
        self.cache = {}
        self.cache_hits = 0

    def order(self, a):
        a = _integer(a, "a", 2)
        if a > self.N - 2 or math.gcd(a, self.N) != 1:
            raise ValueError("a must be coprime to N and satisfy 2 <= a <= N-2")
        if a in self.cache:
            self.cache_hits += 1
            return self.cache[a]
        order = self.group_exponent
        for prime in self.group_exponent_factors:
            while order % prime == 0 and pow(a, order // prime, self.N) == 1:
                order //= prime
        self.cache[a] = order
        return order


def sample_coprime_bases(N, size, rng):
    """Uniform rejection sampling with replacement, without listing all bases."""
    N = _integer(N, "N", 4)
    size = _integer(size, "sample count", 0)
    if N in (4, 6):
        raise ValueError("N has no eligible coprime bases in 2 <= a <= N-2")
    accepted = []
    remaining = size
    while remaining:
        candidates = rng.integers(2, N - 1, size=remaining)
        selected = candidates[np.gcd(candidates, N) == 1]
        accepted.append(selected)
        remaining -= len(selected)
    return np.concatenate(accepted) if accepted else np.empty(0, dtype=np.int64)


def validate_order_filter(value):
    if value not in ORDER_FILTERS:
        raise ValueError("order_filter must be all or non-power-of-two")
    return value


def eligible_base_count(oracle, order_filter="all"):
    validate_order_filter(order_filter)
    if order_filter == "all":
        return oracle.eligible_base_count
    # The Sylow-2 subgroup contains all power-of-two orders, including 1 and N-1.
    return oracle.phi - (oracle.phi & -oracle.phi)


def sample_filtered_bases(oracle, size, rng):
    """Draw uniformly with replacement from bases with non-power-of-two orders."""
    if eligible_base_count(oracle, "non-power-of-two") == 0:
        raise ValueError(
            f"N={oracle.N} has no eligible coprime bases with non-power-of-two order"
        )
    pieces = []
    remaining = size
    while remaining:
        candidates = sample_coprime_bases(oracle.N, remaining, rng)
        orders = np.fromiter((oracle.order(int(a)) for a in candidates), dtype=np.int64)
        selected = candidates[(orders & (orders - 1)) != 0]
        pieces.append(selected)
        remaining -= len(selected)
    return np.concatenate(pieces) if pieces else np.empty(0, dtype=np.int64)
