import argparse
import os
import re
import sys
import time

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(
        description="Apply greedy n-gram filters to a large CSV, streaming it in chunks, "
                    "and write a single reduced CSV containing only the matching rows."
    )
    parser.add_argument("filter_path", help="CSV with an 'ngram' column (e.g. results/optimal_greedy_filters.csv)")
    parser.add_argument("csv_path", help="Large input CSV with 'title' and 'abstract' columns")
    parser.add_argument(
        "-o", "--output",
        help="Output CSV path (default: results/<input name>_reduced.csv)",
    )
    parser.add_argument(
        "--chunksize", type=int, default=200_000,
        help="Rows per chunk (default: 200000). Lower this if you run out of memory.",
    )
    parser.add_argument(
        "--substring", action="store_true",
        help="Match n-grams anywhere inside words (old behaviour). "
             "By default n-grams must match whole words, as in the n-gram extraction step.",
    )
    args = parser.parse_args()

    for p in (args.filter_path, args.csv_path):
        if not os.path.isfile(p):
            parser.error(f"File not found: {p}")
    if args.output is None:
        base = os.path.splitext(os.path.basename(args.csv_path))[0]
        args.output = os.path.join("results", f"{base}_reduced.csv")
    return args


def build_pattern(keywords, substring=False):
    """Compile all n-grams into one case-insensitive regex.

    Spaces inside multi-word n-grams match any run of whitespace (so line breaks
    and double spaces in abstracts don't cause misses). Unless substring=True,
    n-grams must start and end on word boundaries.
    """
    parts = []
    for k in keywords:
        tokens = k.split()
        if tokens:
            parts.append(r"\s+".join(re.escape(t) for t in tokens))
    if not parts:
        sys.exit("No usable n-grams found in the filter file.")
    body = "|".join(parts)
    if not substring:
        body = rf"\b(?:{body})\b"
    return re.compile(body, re.IGNORECASE)


def main():
    args = parse_args()

    df_filter = pd.read_csv(args.filter_path)
    if "ngram" not in df_filter.columns:
        sys.exit(f"'ngram' column not found in {args.filter_path}")
    keywords = df_filter["ngram"].dropna().astype(str).unique().tolist()
    pattern = build_pattern(keywords, substring=args.substring)
    print(f"Loaded {len(keywords)} filters from {args.filter_path}", flush=True)
    print(f"Input:  {args.csv_path}", flush=True)
    print(f"Output: {args.output}", flush=True)

    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    # Write to a temporary file and rename at the end, so a crashed or
    # timed-out job never leaves a half-written file under the final name.
    tmp_output = args.output + ".tmp"
    if os.path.exists(tmp_output):
        os.remove(tmp_output)

    total_rows = 0
    total_kept = 0
    start = time.time()

    reader = pd.read_csv(args.csv_path, dtype=str, chunksize=args.chunksize)
    for i, chunk in enumerate(reader):
        if i == 0:
            missing = [c for c in ("title", "abstract") if c not in chunk.columns]
            if missing:
                sys.exit(f"Missing required column(s) in input CSV: {missing}")

        text = chunk["title"].fillna("") + " " + chunk["abstract"].fillna("")
        mask = text.str.contains(pattern, regex=True)

        kept = chunk[mask]
        kept.to_csv(tmp_output, mode="a", header=(i == 0), index=False)

        total_rows += len(chunk)
        total_kept += len(kept)
        print(
            f"  Chunk {i:04d}: {len(chunk):,} rows, {len(kept):,} kept "
            f"(cumulative {total_kept:,}/{total_rows:,}, {time.time() - start:.0f}s)",
            flush=True,
        )

    if total_rows == 0:
        sys.exit("Input CSV contained no rows.")

    if not os.path.exists(tmp_output):
        # No row matched in any chunk: still write a header-only file
        pd.read_csv(args.csv_path, dtype=str, nrows=0).to_csv(tmp_output, index=False)

    os.replace(tmp_output, args.output)

    reduction = 100.0 * (1 - total_kept / total_rows)
    print(
        f"Done. Kept {total_kept:,} of {total_rows:,} rows "
        f"({100.0 - reduction:.1f}% kept, {reduction:.1f}% reduction). "
        f"Saved to {args.output}",
        flush=True,
    )


if __name__ == "__main__":
    main()
