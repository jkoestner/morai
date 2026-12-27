"""Provide cli for morai."""

from __future__ import annotations

import argparse
from argparse import ArgumentDefaultsHelpFormatter

from morai.dashboard import app

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _create_argparser() -> argparse.ArgumentParser:
    description = """Morai CLI."""
    _parser = argparse.ArgumentParser(
        description=description,
        formatter_class=ArgumentDefaultsHelpFormatter,
    )

    # creating subparsers for separate commands
    _subparsers = _parser.add_subparsers(dest="command", help="command to choose")

    # subparser: dashboard
    _dashboard_parser = _subparsers.add_parser("dashboard", help="dashboard command")
    _dashboard_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Host interface to bind the dashboard server to",
    )
    _dashboard_parser.add_argument(
        "--port",
        type=int,
        default=8050,
        help="Port to bind the dashboard server to",
    )
    _dashboard_parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="Enable Dash/Werkzeug debug mode (loopback hosts only)",
    )

    return _parser


parser = _create_argparser()


def cli(argv: list[str] | None = None) -> None:
    """Command line interface."""
    args = parser.parse_args(argv)

    if args.command == "dashboard":
        if args.debug and args.host not in _LOOPBACK_HOSTS:
            parser.error(
                "--debug cannot be used with a non-loopback --host "
                f"({args.host!r}); bind to 127.0.0.1/localhost instead."
            )
        app.app.run(debug=args.debug, host=args.host, port=args.port)


if __name__ == "__main__":
    cli()
