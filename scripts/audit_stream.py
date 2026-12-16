"""Audit a training config's data stream before a run and write the record as JSON.

    python scripts/audit_stream.py --config configs/<model>/train.yaml --output <name>.audit.json \
        --n-problems 20000 --num-workers 8

The record holds the stream counters over the problems drawn (for example ``n_overlong_redrawn``), the batches a
``length_split`` block would take in pieces, quantiles of the target lengths, the problems whose target holds
``np.pi`` or ``np.e`` and fixed expressions holding them written by the stream, sha256 digests of the first batches of
the seeded one-worker stream, and the environment (``PYTHONHASHSEED``, package versions and install sources). Set
``PYTHONHASHSEED`` to compare digests between runs. See flash_ansr.data.stream_audit.
"""
import argparse
import json

from flash_ansr.data.stream_audit import audit_stream


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n", 1)[0])
    parser.add_argument("--config", required=True, help="the training config (train.yaml)")
    parser.add_argument("--output", required=True, help="the JSON record to write")
    parser.add_argument("--n-problems", type=int, required=True, help="problems to draw for the counts")
    parser.add_argument("--num-workers", type=int, default=4, help="stream workers for the counts")
    parser.add_argument("--seed", type=int, default=0, help="the seed of the hashed one-worker stream")
    parser.add_argument("--hash-batches", type=int, default=4, help="batches to hash")
    args = parser.parse_args()

    record = audit_stream(args.config, n_problems=args.n_problems, num_workers=args.num_workers, seed=args.seed,
                          n_hash_batches=args.hash_batches)
    with open(args.output, "w") as handle:
        json.dump(record, handle, indent=1)
    counts = record["counts"]
    cases = record["ground_constant_cases"]
    print(json.dumps({"n_problems": counts["n_problems"], "n_split_batches": counts["n_split_batches"],
                      "target_length": counts["target_length"], "stream_counters": counts["stream_counters"],
                      "n_problems_with_ground_constant": counts["n_problems_with_ground_constant"],
                      "ground_constant_cases_same_ids": f"{sum(c['same_ids'] for c in cases)}/{len(cases)}",
                      "PYTHONHASHSEED": record["environment"]["PYTHONHASHSEED"]}, indent=1))


if __name__ == "__main__":
    main()
