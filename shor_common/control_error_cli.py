"""Identical control-fault arguments and location reports for both CLIs."""

import argparse

from .control_errors import (
    ControlError,
    control_error_location,
    validate_control_errors,
)


class _ControlErrorAction(argparse.Action):
    def __call__(self, parser, namespace, values, option_string=None):
        try:
            error = ControlError(
                case=self.const,
                k=int(values[0]),
                pauli=values[-1],
                l=int(values[1]) if self.const == 3 else None,
            )
        except ValueError as exc:
            raise argparse.ArgumentError(self, str(exc)) from exc
        previous = getattr(namespace, self.dest, ())
        setattr(namespace, self.dest, previous + (error,))


def add_control_error_arguments(parser):
    for case in (1, 2, 3):
        parser.add_argument(
            f"--control-error-case{case}",
            dest="control_errors",
            action=_ControlErrorAction,
            const=case,
            default=(),
            nargs=3 if case == 3 else 2,
            metavar=("K", "L", "PAULI") if case == 3 else ("K", "PAULI"),
            help=(
                "Insert a deterministic X/Y/Z fault using 1-based standard-circuit "
                "indices. Repeat to add faults; cases may be combined. "
                + {
                    1: "K is the pre-SWAP wire, immediately before its CU.",
                    2: "K is the pre-SWAP wire, before the SWAP sequence.",
                    3: "K is the post-SWAP wire; L counts every IQFT gate touching it.",
                }[case]
            ),
        )


def print_control_error_report(errors, num_bits):
    errors = validate_control_errors(errors, num_bits)
    locations = [control_error_location(error, num_bits) for error in errors]
    print(
        f"Configured control error locations (1-based standard numbering; t={num_bits}):"
    )
    for region in ("1", "2", "3A", "3B"):
        selected = [item for item in locations if item["region"] == region]
        print(f"  Case {region}:" + ("" if selected else " none"))
        # Sorting is stable: duplicate faults at an original site retain input order.
        for item in sorted(selected, key=lambda item: item["site_label"]):
            print(
                f"    site {item['site_label']}: {item['pauli']} on "
                f"{item['standard_location']}; Kitaev round {item['kitaev_round']}, "
                f"{item['kitaev_position']}"
            )
