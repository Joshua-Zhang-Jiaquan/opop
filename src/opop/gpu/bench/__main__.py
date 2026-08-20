from __future__ import annotations

import argparse

from .laces_cli import main as laces_main


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="opop.gpu.bench")
    parser.add_argument("command", choices=("laces",))
    arguments, remainder = parser.parse_known_args(argv)
    if arguments.command == "laces":
        return laces_main(remainder)
    raise AssertionError(arguments.command)


if __name__ == "__main__":
    raise SystemExit(main())
