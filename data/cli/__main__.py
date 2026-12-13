"""Execute the data pipeline command line with ``python -m data.cli``."""

from .entrypoint import main


if __name__ == "__main__":
    raise SystemExit(main())
