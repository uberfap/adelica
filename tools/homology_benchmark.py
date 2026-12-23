#!/usr/bin/env python3
"""Collect repeatable matrix statistics and local timings (stdout TSV)."""
import argparse
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", help="built release example executable")
    parser.add_argument("--repetitions", type=int, default=7, choices=range(1, 31))
    args = parser.parse_args()
    print("grid\ttrial\tfixture\tboundary\trows\tcolumns\tnonzeros\trank\toperations"
          "\treduction_us\treplay_us\treduction_work\treplay_work"
          "\treduction_bytes\treplay_bytes")
    for n in (3, 5, 8):
        command = [args.binary, "--grid", str(n)]
        # Exclude one untimed process execution as a simple warm-up.
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
        baseline = {}
        for trial in range(1, args.repetitions + 1):
            lines = subprocess.check_output(command, text=True).splitlines()
            rows = [line.split("\t")[1:] for line in lines if line.startswith("matrix\t")]
            if len(rows) != 10 or any(len(row) != 13 for row in rows):
                raise ValueError(f"unexpected matrix output at grid {n}")
            for row in rows:
                key = tuple(row[:2])
                # All exact/statistical work counters except elapsed times must
                # agree across repeated invocations on this build.
                deterministic = row[2:7] + row[9:]
                if key in baseline and baseline[key] != deterministic:
                    raise ValueError(f"non-repeatable matrix counts at grid {n}: {key}")
                baseline[key] = deterministic
                print(n, trial, *row, sep="\t")


if __name__ == "__main__":
    main()

