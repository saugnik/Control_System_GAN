"""
Produce a single self-contained .tex with measured values substituted inline.

Springer submission usually wants one file. This replaces every \\Rv{key} in
paper/main.tex with the value results.tex defines for it, so the output needs
no companion file.

    python flatten_paper.py            -> paper/main_flat.tex

A key with no measured value is left as \\TBD, printed in red, and listed on
stdout. Nothing is invented: if the pipeline did not measure it, the flattened
paper says so as loudly as the original would have.
"""

import os
import re
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "paper", "main.tex")
DST = os.path.join(ROOT, "paper", "main_flat.tex")
RESULTS = os.path.join(ROOT, "results.tex")

# Keys with no value because the quantity does not exist, as opposed to keys
# not yet measured. A red TBD reads as an oversight; these are results.
EXPLICIT_ABSENT = {
    "delay.drift.td": r"\emph{not detected}",
    "delay.drift.delay": r"\emph{not detected}",
    # Settling time is NaN when the error never re-enters the band before the
    # run ends. With the corrected band (closedloop.control_metrics) that is a
    # genuine result, not the measurement artefact it used to be.
    "cl.healthy.settle": r"\emph{not settled}",
    "cl.fault.settle": r"\emph{not settled}",
    "cl.gan.settle": r"\emph{not settled}",
    "cl.model.settle": r"\emph{not settled}",
}


def load_values():
    with open(RESULTS, encoding="utf-8") as fh:
        text = fh.read()
    pattern = r"\\expandafter\\gdef\\csname R@([^\\]+?)\\endcsname\{(.*)\}"
    return {m.group(1): m.group(2) for m in re.finditer(pattern, text)}


def main():
    if not os.path.exists(RESULTS):
        print("results.tex not found -- run: python run_experiments.py")
        return 1

    values = load_values()
    provisional = "meta.provisional" in values

    with open(SRC, encoding="utf-8") as fh:
        text = fh.read()

    missing = []

    explained = []

    # In a provisional run the settling times were NaN because of the old,
    # too-tight band -- an artefact, not a result. Only a full run has earned
    # the right to say "not settled".
    fallbacks = dict(EXPLICIT_ABSENT)
    if provisional:
        for k in [k for k in fallbacks if k.endswith(".settle")]:
            del fallbacks[k]

    def sub(match):
        key = match.group(1)
        if key in values:
            return values[key]
        if key in fallbacks:
            explained.append(key)
            return fallbacks[key]
        missing.append(key)
        return r"\TBD"

    # Substitute per line, skipping comments: the definition of \Rv is
    # documented with a literal \Rv{key} that is not a real citation.
    out = "\n".join(
        line if re.match(r"\s*%", line) else re.sub(r"\\Rv\{([^}]+)\}", sub, line)
        for line in text.splitlines()
    ) + "\n"

    # The companion file is no longer read, so drop the \InputIfFileExists line
    # rather than leave a dangling reference in a submitted source file.
    out = re.sub(r"\\InputIfFileExists\{\.\./results\.tex\}.*\n", "", out)

    banner = (
        "% Flattened by flatten_paper.py -- values substituted inline.\n"
        f"% Source of values: results.tex ({'PROVISIONAL' if provisional else 'full run'}).\n"
        "% Edit paper/main.tex, not this file; regenerate after each run.\n\n"
    )

    with open(DST, "w", encoding="utf-8") as fh:
        fh.write(banner + out)

    filled = len(re.findall(r"\\Rv\{", text)) - len(missing)
    print(f"substituted {filled} measured values")
    print(f"wrote {DST}")

    if provisional:
        print("\n*** values are from a PROVISIONAL run; the banner remains in the PDF ***")

    if explained:
        print(f"\nrendered as an explicit result, not TBD ({len(set(explained))}):")
        for k in sorted(set(explained)):
            print(f"  {k} -> {EXPLICIT_ABSENT[k]}")

    if missing:
        print(f"\nleft as TBD -- not yet measured ({len(set(missing))}):")
        for k in sorted(set(missing)):
            print(f"  {k}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
