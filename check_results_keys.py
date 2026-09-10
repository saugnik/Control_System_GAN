"""
Cross-check the \\Rv{} keys used in the manuscript against those results.tex
defines.

A key the paper asks for but the pipeline never writes renders as a red TBD --
which is intended for genuinely unmeasured quantities, but is a silent typo
otherwise. This tells the two cases apart.

    python check_results_keys.py
"""

import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
TEX_FILES = [os.path.join(ROOT, "paper", "main.tex")]
RESULTS = os.path.join(ROOT, "results.tex")

# Keys that are expected to stay TBD until the corresponding run happens.
EXPECTED_TBD = set()


def main():
    if not os.path.exists(RESULTS):
        print("results.tex not found -- run: python run_experiments.py")
        return 1

    with open(RESULTS, encoding="utf-8") as fh:
        defined = set(re.findall(r"\\csname R@([^\\]+?)\\endcsname", fh.read()))

    used = set()
    for path in TEX_FILES:
        if not os.path.exists(path):
            print(f"missing tex file: {path}")
            return 1
        with open(path, encoding="utf-8") as fh:
            # Strip comments first: the definition of \Rv is documented with a
            # literal \Rv{key} that is not a real citation.
            body = "\n".join(re.sub(r"(?<!\\)%.*$", "", line)
                             for line in fh.read().splitlines())
        used |= set(re.findall(r"\\Rv\{([^}]+)\}", body))

    missing = sorted(used - defined - EXPECTED_TBD)
    unused = sorted(defined - used)

    print(f"keys used in paper : {len(used)}")
    print(f"keys in results.tex: {len(defined)}")

    if missing:
        print(f"\nWILL RENDER AS TBD ({len(missing)}):")
        for k in missing:
            print(f"  {k}")
    else:
        print("\nevery key the paper uses is measured.")

    if unused:
        print(f"\nmeasured but never cited ({len(unused)}):")
        for k in unused:
            print(f"  {k}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
