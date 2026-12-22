"""In-process training entry support; no setup, preprocessing or evaluation.

Imports of Torch, Lightning and the model are deferred until after argument
parsing. The public entry remains exps/det/CRN_scene_dynamic.py.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace


def build_parser():
    parser = argparse.ArgumentParser(description='Train one configured CRN scene.')
    parser.add_argument('--config', type=Path, required=True)
    epochs = parser.add_mutually_exclusive_group()
    epochs.add_argument('--epochs', type=int, help='Target total epochs; default from JSON.')
    epochs.add_argument('--additional-epochs', type=int, help='Additional epochs; requires --resume.')
    parser.add_argument('--resume', type=Path, help='Restore a complete Lightning training checkpoint.')
    parser.add_argument('--batch-size', type=int, help='Override the JSON batch size.')
    parser.add_argument('--seed', type=int, help='Override the JSON seed.')
    parser.add_argument('--output-dir', type=Path, help='Override the training output directory.')
    parser.add_argument('--precision', type=int, choices=(16, 32), help='Default: 16-bit AMP.')
    parser.add_argument('--limit-train-batches', type=int, help='Use this many batches per epoch for a short test.')
    parser.add_argument('--no-rolling-log', action='store_true')
    return parser


def load_scene(path):
    from config.scene_config import load_scene_config
    return load_scene_config(path)


def load_runtime():
    import torch
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint
    from pytorch_lightning.callbacks.model_summary import ModelSummary
    from callbacks.rolling_epoch_logger import RollingEpochLogger
    from exps.det.CRN_scene_dynamic import CRNDynamicScene
    return SimpleNamespace(torch=torch, pl=pl, ModelCheckpoint=ModelCheckpoint,
                           ModelSummary=ModelSummary, RollingEpochLogger=RollingEpochLogger,
                           model_class=CRNDynamicScene)


def training_options(scene, args, load_checkpoint=None):
    training = scene.raw['training']
    resume = args.resume.expanduser().resolve() if args.resume is not None else None
    if args.additional_epochs is not None and (resume is None or args.additional_epochs < 1):
        raise ValueError('--additional-epochs must be positive and requires --resume.')
    epochs = int(training['epochs'] if args.epochs is None else args.epochs)
    completed = None
    if resume is not None:
        if not resume.is_file():
            raise FileNotFoundError('Resume checkpoint does not exist: %s' % resume)
        if load_checkpoint is None:
            import torch
            load_checkpoint = torch.load
        checkpoint = load_checkpoint(str(resume), map_location='cpu')
        required = ('state_dict', 'optimizer_states', 'lr_schedulers', 'epoch', 'global_step')
        if not isinstance(checkpoint, dict) or any(key not in checkpoint for key in required):
            raise ValueError('--resume requires full Lightning state; use training.init_checkpoint for weights only.')
        if (not checkpoint['optimizer_states'] or not checkpoint['lr_schedulers']
                or int(checkpoint['epoch']) < 0):
            raise ValueError('Resume checkpoint has no complete optimizer/scheduler/epoch state.')
        completed = int(checkpoint['epoch']) + 1
        if args.additional_epochs is not None:
            epochs = completed + args.additional_epochs
        if epochs <= completed:
            raise ValueError('Target epochs=%s must exceed completed epochs=%s.' % (epochs, completed))
    if epochs < 3:
        raise ValueError('Target total epochs must be at least 3 for the existing LR schedule.')
    batch_size = int(training['batch_size'] if args.batch_size is None else args.batch_size)
    if batch_size < 1:
        raise ValueError('--batch-size must be positive.')
    if args.limit_train_batches is not None and args.limit_train_batches < 1:
        raise ValueError('--limit-train-batches must be positive.')
    checkpoint_every = int(training['checkpoint_every_n_epochs'])
    validation_every = int(training['validation_every_n_epochs'])
    if checkpoint_every < 1 or validation_every < 1:
        raise ValueError('Checkpoint/validation epoch intervals must be positive.')
    output = (args.output_dir.expanduser().resolve() if args.output_dir is not None
              else scene.output_root / 'training')
    return {
        'epochs': epochs, 'batch_size': batch_size, 'resume': resume,
        'completed_epochs': completed, 'output_dir': output,
        'seed': int(training['seed'] if args.seed is None else args.seed),
        'precision': 16 if args.precision is None else args.precision,
        'validate': bool(training['validate_during_training']),
        'validation_every': validation_every, 'checkpoint_every': checkpoint_every,
    }


def run_training(scene, args, runtime=None):
    scene.validate_training_assets(require_init_checkpoint=args.resume is None)
    options = training_options(scene, args, runtime.torch.load if runtime is not None else None)
    runtime = load_runtime() if runtime is None else runtime
    if not runtime.torch.cuda.is_available():
        raise RuntimeError('Training requires a visible CUDA GPU; select it with CUDA_VISIBLE_DEVICES.')
    runtime.pl.seed_everything(options['seed'])
    model = runtime.model_class(
        scene_config=str(scene.path), skip_scene_init=options['resume'] is not None,
        batch_size_per_device=options['batch_size'],
        default_root_dir=str(options['output_dir']), max_epochs=options['epochs'])
    callbacks = [
        runtime.ModelCheckpoint(
            every_n_epochs=options['checkpoint_every'], save_top_k=-1,
            save_last=True, save_on_train_epoch_end=True),
        runtime.ModelSummary(max_depth=3),
    ]
    if not args.no_rolling_log:
        callbacks.append(runtime.RollingEpochLogger())
    trainer_args = dict(
        accelerator='gpu', devices=[0], max_epochs=options['epochs'],
        default_root_dir=str(options['output_dir']), precision=options['precision'],
        callbacks=callbacks, enable_checkpointing=True, num_sanity_val_steps=0,
        limit_val_batches=1.0 if options['validate'] else 0.0,
        check_val_every_n_epoch=options['validation_every'],
        gradient_clip_val=5, log_every_n_steps=50, deterministic=False, profiler='simple')
    if args.limit_train_batches is not None:
        trainer_args['limit_train_batches'] = args.limit_train_batches
    trainer = runtime.pl.Trainer(**trainer_args)
    if options['resume'] is not None:
        print('[Resume] completed=%s; target=%s. Optimizer/LR scheduler states will be restored, not reset.' %
              (options['completed_epochs'], options['epochs']))
    else:
        mode = 'fine-tuning initialization' if scene.init_checkpoint is not None else 'from scratch'
        print('[Train] %s; fresh optimizer/scheduler; target=%s.' % (mode, options['epochs']))
    print('[Train] validation=%s | output=%s | selected visible GPU=0' %
          (options['validate'], options['output_dir']))
    # This is the only execution step: no prepare/check/test/predict subprocess.
    trainer.fit(model, ckpt_path=str(options['resume']) if options['resume'] is not None else None)
    return trainer


def main(argv=None):
    args = build_parser().parse_args(argv)
    return run_training(load_scene(args.config), args)
