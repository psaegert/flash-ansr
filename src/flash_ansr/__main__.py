import datetime
import argparse
import sys

from collections.abc import Sequence


def _wandb_timestamp_to_local(timestamp: str) -> datetime.datetime:
    """Convert a wandb API timestamp (ISO 8601, UTC, no offset) to naive local time."""
    utc = datetime.datetime.strptime(timestamp, '%Y-%m-%dT%H:%M:%S').replace(tzinfo=datetime.timezone.utc)
    return utc.astimezone().replace(tzinfo=None)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='Neural Symbolic Regression')
    subparsers = parser.add_subparsers(dest='command_name', required=True)

    # NOTE (flash-ansr 0.7): the data-layer CLI (catalog generation / ingestion / holdout)
    # moved out of flash-ansr — catalog construction, ingestion and decontamination now live in the
    # `symbolic-data` package (and its CLI). flash-ansr keeps the model-side commands below.

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument('-c', '--config', type=str, required=True, help='Path to the configuration file')
    train_parser.add_argument('-v', '--verbose', action='store_true', help='Print a progress bar')
    train_parser.add_argument('-o', '--output-dir', type=str, default='.', help='Path to the output directory')
    train_parser.add_argument('-ci', '--checkpoint-interval', type=int, default=None, help='Interval for saving checkpoints')
    train_parser.add_argument('-vi', '--validate-interval', type=int, default=None, help='Interval for validating the model')
    train_parser.add_argument('-w', '--num_workers', type=int, default=None, help='Number of worker processes for data generation')
    train_parser.add_argument('-vw', '--validate_num_workers', type=int, default=None, help='Worker count for the validation pool (kept alive next to the training pool; default: num_workers)')
    train_parser.add_argument('--project', type=str, default='neural-symbolic-regression', help='Name of the wandb project')
    train_parser.add_argument('--entity', type=str, default='psaegert', help='Name of the wandb entity')
    train_parser.add_argument('--name', type=str, default=None, help='Name of the wandb run')
    train_parser.add_argument('--mode', type=str, default='disabled', help="Mode for wandb logging ('online', 'offline', or 'disabled'; default disabled — pass --mode online to log)")
    train_parser.add_argument('--resume-from', type=str, default=None, help='Path to a checkpoint directory to resume from')
    train_parser.add_argument('--resume-step', type=int, default=None, help='Override the inferred resume step when resuming')

    wandb_stats_parser = subparsers.add_parser("wandb-stats")
    wandb_stats_parser.add_argument('--project', type=str, default='neural-symbolic-regression', help='Name of the wandb project')
    wandb_stats_parser.add_argument('--entity', type=str, default='psaegert', help='Name of the wandb entity')
    wandb_stats_parser.add_argument('-o', '--output-file', type=str, default='wandb_stats.csv', help='Path to the output file')

    benchmark_parser = subparsers.add_parser("benchmark")
    benchmark_parser.add_argument('-c', '--config', type=str, required=True, help='Path to the dataset configuration file')
    benchmark_parser.add_argument('-n', '--samples', type=int, default=10_000, help='Number of samples to evaluate')
    benchmark_parser.add_argument('-b', '--batch-size', type=int, default=128, help='Batch size for the dataset')
    benchmark_parser.add_argument('-v', '--verbose', action='store_true', help='Print a progress bar')

    install_parser = subparsers.add_parser("install", help="Install a model")
    install_parser.add_argument("model", type=str, help="Model identifier to install")

    remove_parser = subparsers.add_parser("remove", help="Remove a model")
    remove_parser.add_argument("path", type=str, help="Path to the model to remove")

    convert_parser = subparsers.add_parser(
        "convert-weights",
        help="Write model.safetensors beside a legacy state_dict.pt (the .pt is left in place)")
    convert_parser.add_argument("directory", type=str, nargs="+",
                                help="Checkpoint director(ies) to convert")
    convert_parser.add_argument("--overwrite", action="store_true",
                                help="Replace an existing model.safetensors")

    # Evaluate input
    args = parser.parse_args(argv)

    # Execute the command
    match args.command_name:
        case 'convert-weights':
            from flash_ansr.utils.weights import convert_legacy_weights
            from flash_ansr.utils.paths import substitute_root_path

            for raw in args.directory:
                directory = substitute_root_path(raw)
                try:
                    target = convert_legacy_weights(directory, overwrite=args.overwrite)
                except (FileNotFoundError, FileExistsError, ValueError) as exc:
                    print(f"SKIP {directory}: {exc}")
                    continue
                print(f"wrote {target}")

        case 'train':
            if args.verbose:
                print(f'Training model from {args.config}')
            from flash_ansr.train.train import Trainer
            from flash_ansr.utils.config_io import load_config, save_config
            from flash_ansr.utils.paths import substitute_root_path

            trainer = Trainer.from_config(args.config)

            config = load_config(args.config)

            try:
                trainer.run(
                    project_name=args.project,
                    entity=args.entity,
                    name=args.name,
                    steps=config['steps'],
                    device=config['device'],
                    compile_mode=config.get('compile_mode'),
                    checkpoint_interval=args.checkpoint_interval,
                    checkpoint_directory=substitute_root_path(args.output_dir),
                    validate_interval=args.validate_interval,
                    validate_size=config.get('val_size', None),
                    validate_batch_size=config.get('val_batch_size', None),
                    wandb_watch_log=config.get('wandb_watch_log', None),
                    wandb_watch_log_freq=config.get('wandb_watch_log_freq', 1000),
                    wandb_mode=args.mode,
                    num_workers=args.num_workers,
                    validate_num_workers=args.validate_num_workers,
                    resume_from=args.resume_from,
                    resume_step=args.resume_step,
                    verbose=args.verbose,
                )
            except KeyboardInterrupt:
                print("Training interrupted. Saving model...")

            # A data-parallel run (torchrun) holds the same model on every rank: rank 0 writes it.
            if trainer.dist.is_main:
                trainer.model.save(directory=args.output_dir, errors='ignore')

                save_config(
                    load_config(args.config, resolve_paths=True),
                    directory=substitute_root_path(args.output_dir),
                    filename='train.yaml',
                    reference='relative',
                    recursive=True,
                    resolve_paths=True)

                print(f"Saved model to {args.output_dir}")
            if trainer.dist.enabled:
                import torch.distributed

                torch.distributed.destroy_process_group()

        case 'wandb-stats':
            print(f'Fetching stats from wandb project {args.project} and entity {args.entity}')
            import os
            import wandb
            import pandas as pd

            from flash_ansr.utils.paths import substitute_root_path

            api = wandb.Api()  # type: ignore

            runs = api.runs(f'{args.entity}/{args.project}')
            runs = {run.id: {'run': run} for run in runs}

            for key, value in runs.items():
                start_time = _wandb_timestamp_to_local(value['run'].created_at)
                end_time = _wandb_timestamp_to_local(value['run'].heartbeatAt)
                runs[key]['start_time'] = start_time
                runs[key]['end_time'] = end_time
                runs[key]['duration'] = end_time - start_time
                runs[key]['name'] = value['run'].name

                df = pd.DataFrame.from_dict(runs, orient='index').drop(columns=['run'])

            save_path = substitute_root_path(args.output_file)
            if save_path:
                os.makedirs(os.path.dirname(save_path), exist_ok=True)
            df.to_csv(save_path)

        case 'benchmark':
            if args.verbose:
                print(f'Benchmarking dataset {args.config}')
            from flash_ansr.data import FlashANSRDataset
            from flash_ansr.utils.paths import substitute_root_path

            dataset = FlashANSRDataset.from_config(substitute_root_path(args.config))

            results = dataset._benchmark(n_samples=args.samples, batch_size=args.batch_size, verbose=args.verbose)

            print(f'Iteration time: {1e3 * results["mean_iteration_time"]:.0f} ± {1e3 * results["std_iteration_time"]:.0f} ms')
            print(f'Range:          {1e3 * results["min_iteration_time"]:.0f} - {1e3 * results["max_iteration_time"]:.0f} ms')

        case 'install':
            from flash_ansr.model.manage import install_model
            install_model(args.model)

        case 'remove':
            from flash_ansr.model.manage import remove_model
            remove_model(args.path)

        case _:
            parser.print_help()
            sys.exit(1)


if __name__ == '__main__':
    main()
