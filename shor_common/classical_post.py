import math
from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING, localcontext
from fractions import Fraction
from functools import lru_cache
from math import gcd


DEFAULT_EKERA_FREQUENCY_SEARCH_BOUND = 10
DEFAULT_EKERA_SMOOTHNESS_MULTIPLIER = 10.0
DEFAULT_EKERA_CUTOFF_EXPONENT = 0.5


@dataclass(frozen=True)
class EkeraPostprocessingConfig:
    """Parameters for Ekera's continued-fraction post-processing."""

    frequency_search_bound: int = DEFAULT_EKERA_FREQUENCY_SEARCH_BOUND
    smoothness_multiplier: float = DEFAULT_EKERA_SMOOTHNESS_MULTIPLIER
    order_bit_bound: int | None = None
    cutoff_exponent: float = DEFAULT_EKERA_CUTOFF_EXPONENT

    def to_dict(self) -> dict:
        return {
            "frequency_search_bound": self.frequency_search_bound,
            "smoothness_multiplier": self.smoothness_multiplier,
            "order_bit_bound": self.order_bit_bound,
            "cutoff_exponent": self.cutoff_exponent,
        }


def _validate_ekera_cutoff_exponent(value: float) -> float:
    """Normalize the exponent alpha in the strict cutoff q < 2**(alpha*t)."""
    message = "Ekera cutoff_exponent must be finite and between 0 and 1"
    if isinstance(value, bool):
        raise ValueError(message)
    try:
        exponent = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if not math.isfinite(exponent) or not 0 <= exponent <= 1:
        raise ValueError(message)
    return exponent


def validate_ekera_postprocessing_config(
    config: EkeraPostprocessingConfig | None,
) -> EkeraPostprocessingConfig:
    """Return a normalized, validated Ekera post-processing configuration."""
    if config is None:
        config = EkeraPostprocessingConfig()
    if not isinstance(config, EkeraPostprocessingConfig):
        raise TypeError("ekera_config must be an EkeraPostprocessingConfig")

    frequency_search_bound = config.frequency_search_bound
    if isinstance(frequency_search_bound, bool) or not isinstance(
        frequency_search_bound, int
    ):
        raise ValueError("Ekera frequency_search_bound must be an integer")
    if frequency_search_bound < 0:
        raise ValueError("Ekera frequency_search_bound must be >= 0")

    smoothness_multiplier = float(config.smoothness_multiplier)
    if not math.isfinite(smoothness_multiplier) or smoothness_multiplier < 1.0:
        raise ValueError("Ekera smoothness_multiplier must be finite and >= 1")

    order_bit_bound = config.order_bit_bound
    if order_bit_bound is not None:
        if isinstance(order_bit_bound, bool) or not isinstance(order_bit_bound, int):
            raise ValueError("Ekera order_bit_bound must be an integer")
        if order_bit_bound < 1:
            raise ValueError("Ekera order_bit_bound must be >= 1")

    return EkeraPostprocessingConfig(
        frequency_search_bound=frequency_search_bound,
        smoothness_multiplier=smoothness_multiplier,
        order_bit_bound=order_bit_bound,
        cutoff_exponent=_validate_ekera_cutoff_exponent(config.cutoff_exponent),
    )


def bits_to_fraction(bits: list[int]) -> Fraction:
    '''
    Convert a list of bits [b1, b2, ..., b_t] to the corresponding binary
    fraction sum_j b_j / 2^j.
    '''
    numerator = 0
    for bit in bits:
        numerator = numerator * 2 + int(bit) 

    denominator = 2 ** len(bits) 
    return Fraction(numerator, denominator)


def continued_fraction_expansion(x: Fraction) -> list[int]:
    '''
    Return the continued fraction expansion of a rational number x.

    The expansion is returned as a list of integers [a0, a1, a2, ...] such that
    x = a0 + 1/(a1 + 1/(a2 + ...)))
    '''
    if x < 0:
        raise ValueError("x must be nonnegative")

    cf = []
    n = x.numerator
    d = x.denominator

    while d != 0:
        a = n // d
        cf.append(a)
        n, d = d, n - a * d

    return cf


def convergents_from_cf(cf: list[int]) -> list[Fraction]:
    '''
    Given a continued fraction expansion, return the list of convergents.

    The k-th convergent is the rational number obtained by truncating the 
    continued fraction expansion after k terms.
    '''
    convs = []

    p_minus_2, p_minus_1 = 0, 1
    q_minus_2, q_minus_1 = 1, 0

    for a in cf:
        p = a * p_minus_1 + p_minus_2
        q = a * q_minus_1 + q_minus_2
        convs.append(Fraction(p, q))

        p_minus_2, p_minus_1 = p_minus_1, p
        q_minus_2, q_minus_1 = q_minus_1, q

    return convs


def convergents(x: Fraction) -> list[Fraction]:
    '''
    Return the list of convergents for a rational number x.
    '''
    return convergents_from_cf(continued_fraction_expansion(x))


def _bits_to_integer(bits: list[int]) -> int:
    """Return the integer represented by a most-significant-bit-first list."""
    value = 0
    for bit in bits:
        bit = int(bit)
        if bit not in (0, 1):
            raise ValueError("bits must contain only 0 and 1")
        value = (value << 1) | bit
    return value


def _ekera_order_bit_bound(
    N: int,
    config: EkeraPostprocessingConfig,
) -> int:
    """Return the default or explicitly supplied upper-bound exponent m."""
    if N < 2:
        raise ValueError("N must be >= 2")

    m = config.order_bit_bound
    if m is None:
        # The multiplicative order is strictly below N, so 2**m >= N suffices.
        return max(1, (N - 1).bit_length())
    # An explicit m is a caller-supplied promise that r < 2**m.  It need not
    # satisfy 2**m >= N when the caller has a tighter bound on the order.
    return m


@lru_cache(maxsize=None)
def _primes_up_to(limit: int) -> tuple[int, ...]:
    """Return all primes up to and including limit."""
    if limit < 2:
        return ()

    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[0:2] = b"\x00\x00"
    for candidate in range(2, math.isqrt(limit) + 1):
        if sieve[candidate]:
            start = candidate * candidate
            sieve[start : limit + 1 : candidate] = b"\x00" * (
                ((limit - start) // candidate) + 1
            )
    return tuple(index for index, is_prime in enumerate(sieve) if is_prime)


@lru_cache(maxsize=None)
def _ekera_prime_powers(
    order_bit_bound: int,
    smoothness_multiplier: float,
) -> tuple[tuple[int, int, int], ...]:
    """Return (prime, exponent, prime**exponent) for Ekera's cm bound."""
    smoothness_bound = smoothness_multiplier * order_bit_bound
    prime_powers = []
    for prime in _primes_up_to(math.floor(smoothness_bound)):
        exponent = 0
        power = 1
        while power * prime <= smoothness_bound:
            exponent += 1
            power *= prime
        prime_powers.append((prime, exponent, power))
    return tuple(prime_powers)


@lru_cache(maxsize=256)
def _ekera_denominator_limit(num_phase_bits: int, cutoff_exponent: float) -> int:
    """Return ceil(2**(alpha*t)), an exclusive integer denominator bound.

    Preserve the original exact square-root comparison at alpha=0.5. Other
    exponents use decimal guard digits so large t cannot overflow binary
    floats or round denominators at a power-of-two boundary.
    """
    if cutoff_exponent == 0.5:
        root = math.isqrt(1 << num_phase_bits)
        return root if num_phase_bits % 2 == 0 else root + 1
    with localcontext() as context:
        context.prec = num_phase_bits // 3 + 32
        exponent = Decimal(str(cutoff_exponent)) * num_phase_bits
        if exponent == exponent.to_integral_value():
            return 1 << int(exponent)
        return int((Decimal(2) ** exponent).to_integral_value(rounding=ROUND_CEILING))


def ekera_reduced_order_candidates(
    measured_frequency: int,
    num_phase_bits: int,
    frequency_search_bound: int = DEFAULT_EKERA_FREQUENCY_SEARCH_BOUND,
    cutoff_exponent: float = DEFAULT_EKERA_CUTOFF_EXPONENT,
) -> set[int]:
    """
    Build Ekera's set of candidates for r / gcd(r, z).

    Each frequency in the B-neighborhood of the measured frequency is solved
    by taking the last continued-fraction convergent whose denominator is
    strictly below 2**(cutoff_exponent*num_phase_bits). The default 0.5 is
    Ekera's original square-root cutoff. Other values are experimental.
    """
    if isinstance(num_phase_bits, bool) or not isinstance(num_phase_bits, int):
        raise ValueError("num_phase_bits must be an integer")
    if num_phase_bits < 1:
        raise ValueError("num_phase_bits must be >= 1")
    if isinstance(frequency_search_bound, bool) or not isinstance(
        frequency_search_bound, int
    ):
        raise ValueError("frequency_search_bound must be an integer")
    if frequency_search_bound < 0:
        raise ValueError("frequency_search_bound must be >= 0")
    cutoff_exponent = _validate_ekera_cutoff_exponent(cutoff_exponent)

    Q = 1 << num_phase_bits
    if isinstance(measured_frequency, bool) or not isinstance(
        measured_frequency, int
    ):
        raise ValueError("measured_frequency must be an integer")
    if not (0 <= measured_frequency < Q):
        raise ValueError("measured_frequency must satisfy 0 <= j < 2**t")

    denominator_limit = _ekera_denominator_limit(num_phase_bits, cutoff_exponent)
    candidates = set()
    for offset in range(-frequency_search_bound, frequency_search_bound + 1):
        frequency = (measured_frequency + offset) % Q
        last_denominator = None
        for approximation in convergents(Fraction(frequency, Q)):
            denominator = approximation.denominator
            if denominator >= denominator_limit:
                break
            last_denominator = denominator
        if last_denominator is not None:
            candidates.add(last_denominator)
    return candidates


def recover_order_from_reduced_candidate_ekera(
    reduced_order: int,
    a: int,
    N: int,
    order_bit_bound: int,
    smoothness_multiplier: float = DEFAULT_EKERA_SMOOTHNESS_MULTIPLIER,
) -> int | None:
    """Recover the exact order using Algorithm 2 in Ekera (2022)."""
    config = validate_ekera_postprocessing_config(
        EkeraPostprocessingConfig(
            smoothness_multiplier=smoothness_multiplier,
            order_bit_bound=order_bit_bound,
        )
    )
    if config.order_bit_bound is None:
        raise ValueError("order_bit_bound must be specified")
    if N < 2:
        raise ValueError("N must be >= 2")
    order_bit_bound = config.order_bit_bound
    smoothness_multiplier = config.smoothness_multiplier
    if not (1 <= reduced_order < (1 << order_bit_bound)):
        return None

    x = pow(a, reduced_order, N)
    if x == 1:
        return reduced_order

    stack = []
    for prime, exponent, prime_power in _ekera_prime_powers(
        order_bit_bound,
        smoothness_multiplier,
    ):
        stack.append((x, prime, exponent))
        x = pow(x, prime_power, N)
        if x == 1:
            break
    if x != 1:
        return None

    missing_factor = 1
    while stack:
        x, prime, exponent = stack.pop()
        x = pow(x, missing_factor, N)
        for _ in range(exponent):
            if x == 1:
                break
            x = pow(x, prime, N)
            missing_factor *= prime

    recovered_order = missing_factor * reduced_order
    if pow(a, recovered_order, N) != 1:
        raise RuntimeError("Ekera order completion produced an invalid exponent")
    return recovered_order


def recover_order_from_frequency_ekera(
    measured_frequency: int,
    num_phase_bits: int,
    a: int,
    N: int,
    config: EkeraPostprocessingConfig | None = None,
) -> int | None:
    """
    Recover an order using Ekera's continued-fraction post-processing.

    This implements the frequency-neighborhood search, candidate filter, and
    exact cm-smooth order completion from Sections 4 and 4.1 of Ekera (2022).
    """
    config = validate_ekera_postprocessing_config(config)
    m = _ekera_order_bit_bound(N, config)
    reduced_candidates = ekera_reduced_order_candidates(
        measured_frequency,
        num_phase_bits,
        frequency_search_bound=config.frequency_search_bound,
        cutoff_exponent=config.cutoff_exponent,
    )

    filter_base = a % N
    for _, _, prime_power in _ekera_prime_powers(
        m,
        config.smoothness_multiplier,
    ):
        filter_base = pow(filter_base, prime_power, N)

    filtered_candidates = (
        candidate
        for candidate in reduced_candidates
        if candidate < (1 << m) and pow(filter_base, candidate, N) == 1
    )
    recovered_orders = []
    for candidate in filtered_candidates:
        recovered_order = recover_order_from_reduced_candidate_ekera(
            candidate,
            a=a,
            N=N,
            order_bit_bound=m,
            smoothness_multiplier=config.smoothness_multiplier,
        )
        if recovered_order is not None:
            recovered_orders.append(recovered_order)

    return min(recovered_orders, default=None)


def recover_order_from_bits_ekera(
    bits: list[int],
    a: int,
    N: int,
    config: EkeraPostprocessingConfig | None = None,
) -> int | None:
    """Recover an order from measured phase bits using Ekera post-processing."""
    if not bits:
        raise ValueError("bits must contain at least one phase-estimation bit")
    return recover_order_from_frequency_ekera(
        _bits_to_integer(bits),
        num_phase_bits=len(bits),
        a=a,
        N=N,
        config=config,
    )


def recover_order_from_fraction_one_shot(phase_frac: Fraction, a: int, N: int) -> int | None:
    '''
    Recover a verified candidate exponent from one phase-estimation shot
    without any multiplier search or factor-stripping loops.

    This models a hardware-like workflow: inspect the continued-fraction
    convergents with denominator bounded by the expected order scale and return
    the first denominator q satisfying a**q = 1 mod N. The returned q is not
    reduced and can therefore be a multiple of the true multiplicative order.
    If no denominator verifies, return None
    and rely on another quantum run.
    '''
    if not (0 <= phase_frac < 1):
        raise ValueError("phase_frac must satisfy 0 <= phase_frac < 1")

    for frac in convergents(phase_frac):
        q = frac.denominator
        if q <= 0:
            continue
        if q >= N:
            break
        if pow(a, q, N) == 1:
            return q

    return None


def recover_order_from_bits_one_shot(bits: list[int], a: int, N: int) -> int | None:
    '''
    Recover the order from one measured bit string without simulator-side
    rescue loops.
    '''
    phase_frac = bits_to_fraction(bits)
    return recover_order_from_fraction_one_shot(phase_frac, a, N)


def reduce_to_order(a: int, candidate_r: int, N: int) -> int:
    '''
    Reduce a candidate exponent to the actual order by removing prime factors.
    '''
    if candidate_r <= 0:
        raise ValueError("candidate_r must be positive")

    if pow(a, candidate_r, N) != 1:
        raise ValueError("candidate_r is not a valid exponent")

    r = candidate_r
    factor = 2

    # Only need to check prime factors up to sqrt(r) since if 
    # r = x * y and x > sqrt(r) then y < sqrt(r)
    while factor * factor <= r:
        while r % factor == 0 and pow(a, r // factor, N) == 1:
            r //= factor
        factor += 1

    return r


def recover_order_from_fraction(phase_frac: Fraction, a: int, N: int, 
                                max_multiple: int | None = None) -> int | None:
    '''
    Recover the order r from the estimated phase fraction.
    '''
    if not (0 <= phase_frac < 1):
        raise ValueError("phase_frac must satisfy 0 <= phase_frac < 1")
    
    # Constrain order r to be at most max_multiple * q, where q is the denominator of the convergent.
    if max_multiple is None:
        max_multiple = N

    for frac in convergents(phase_frac):
        q = frac.denominator

        if q <= 0:
            continue

        if pow(a, q, N) == 1:
            return reduce_to_order(a, q, N)

        for k in range(2, max_multiple + 1):
            candidate_r = k * q
            if pow(a, candidate_r, N) == 1:
                return reduce_to_order(a, candidate_r, N)

    return None


def recover_order_from_bits(bits: list[int], a: int, N: int, 
                            max_multiple: int | None = None) -> int | None:
    '''
    Recover the order r from the measured bits of the phase.
    '''
    phase_frac = bits_to_fraction(bits)
    return recover_order_from_fraction(phase_frac, a, N, max_multiple=max_multiple)


def shor_factors_from_order(a: int, r: int | None, N: int) -> tuple[int, int] | None:
    '''
    Given a candidate order r, attempt to recover the factors of N.

    If r is even and a^(r/2) is not congruent to ±1 mod N, then we can compute
    the factors as gcd(a^(r/2) ± 1, N). If these factors are nontrivial, 
    return them as a tuple (p, q). Otherwise, return None.
    '''
    if r is None or r % 2 != 0:
        return None

    x = pow(a, r // 2, N)

    if x == 1 or x == N - 1:
        return None

    p = gcd(x - 1, N)
    q = gcd(x + 1, N)

    if 1 < p < N:
        return (p, N // p)

    if 1 < q < N:
        return (q, N // q)

    return None
