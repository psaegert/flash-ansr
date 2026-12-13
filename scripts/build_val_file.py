"""Build a fixed validation set from a dataset recipe and print the config block that serves it.

    python scripts/build_val_file.py --config configs/<model>/dataset_val.yaml --output data/val/<name>.npz \
        --size 8192 --seed 0 --max-seq-len 512 --num-workers 8

Writes the file and its build log (``<name>.build.json``: the seed, the draws, every dropped draw with its skeleton and
reason, counts by reason, the catalog and the files it names by sha256, the package versions, the checks). A
``fixed_set`` block already in the config is ignored: the recipe is everything else. Build the file once and copy it;
a rebuild writes a new sha256 (see flash_ansr.data.fixed_set_build).
"""
import argparse
import json

from flash_ansr.data.fixed_set_build import build_fixed_set


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--config", required=True, help="the dataset config (the recipe)")
    parser.add_argument("--output", required=True, help="the .npz to write")
    parser.add_argument("--size", type=int, required=True, help="the number of entries")
    parser.add_argument("--seed", type=int, required=True, help="the seed of the draws and the per-example generators")
    parser.add_argument("--max-seq-len", type=int, required=True, help="the decoder's max_seq_len, for the checks")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-draws", type=int, default=None, help="give up after this many draws")
    args = parser.parse_args()

    log = build_fixed_set(args.config, args.output, size=args.size, seed=args.seed, max_seq_len=args.max_seq_len,
                          batch_size=args.batch_size, num_workers=args.num_workers, max_draws=args.max_draws)
    print(json.dumps({key: log[key] for key in ("file", "sha256", "size", "seed", "n_drawn")}, indent=1))
    print("drops by reason:", json.dumps(log["drops"]["by_reason"]))
    print(f"\nfixed_set:\n  path: '<path to {log['file']}>'\n  sha256: '{log['sha256']}'")


if __name__ == "__main__":
    main()
