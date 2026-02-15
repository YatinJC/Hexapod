"""Hexapod static simulation — entry point."""

import sys


def main():
    examples = {
        "flat": "examples.flat_ground",
        "tripod": "examples.tripod_stance",
    }

    if len(sys.argv) < 2 or sys.argv[1] not in examples:
        print("Usage: python main.py <example>")
        print(f"  Available: {', '.join(examples.keys())}")
        print("\nRunning 'flat' by default...\n")
        name = "flat"
    else:
        name = sys.argv[1]

    import importlib
    mod = importlib.import_module(examples[name])
    mod.run()


if __name__ == "__main__":
    main()
