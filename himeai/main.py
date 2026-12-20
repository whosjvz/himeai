"""Entry point for HimeAI: python -m himeai.main"""

from __future__ import annotations


def main() -> None:
    from .ui.terminal import HimeApp

    app = HimeApp()
    app.run()


if __name__ == "__main__":
    main()
