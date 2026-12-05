"""Uniform coprime-base populations conditioned on multiplicative order."""

from graphs.control_error.order_oracle import (
    ExactOrderOracle,
    ORDER_FILTERS as ORDER_FILTERS,
    eligible_base_count as eligible_base_count,
    sample_filtered_bases as sample_filtered_bases,
    validate_order_filter as validate_order_filter,
)


def validate_filtered_population(N, a, order_filter):
    validate_order_filter(order_filter)
    if order_filter == "all":
        return
    oracle = ExactOrderOracle(N)
    if a is not None:
        order = oracle.order(a)
        if order & (order - 1) == 0:
            raise ValueError(
                f"a={a} has power-of-two order {order} modulo N={N}; choose another base or --order-filter all"
            )
    elif eligible_base_count(oracle, order_filter) == 0:
        raise ValueError(
            f"N={N} has no eligible coprime bases with non-power-of-two order"
        )


def order_filter_suffix(order_filter):
    validate_order_filter(order_filter)
    return "" if order_filter == "all" else "_orders_non_power_of_two"
