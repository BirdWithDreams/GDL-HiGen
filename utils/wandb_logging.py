import os
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def track_run(job_type, output_dir, config, *, step_metric='epoch', name=None,
              group=None, run_id=None, resume=None):
    """Track real training runs; smoke checks and standalone analyses stay local."""
    label = name or os.environ.get('WANDB_NAME', '')
    if (job_type not in ('train', 'sbm-suite') or config.get('smoke') or
            config.get('smoke_test') or 'smoke' in label.lower()):
        yield None
        return
    mode = os.environ.get('WANDB_MODE', 'disabled').lower()
    if mode == 'disabled':
        yield None
        return
    if mode not in ('offline', 'online'):
        raise ValueError('WANDB_MODE must be disabled, offline, or online')

    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError('Install the W&B SDK in the HiGen environment to enable tracking') from exc

    output_dir = Path(output_dir)
    # Use explicit metadata supplied by the caller. Credentials stay in the SDK's login store.
    with wandb.init(
        project=os.environ.get('WANDB_PROJECT', 'higen-reproducibility'),
        job_type=job_type,
        mode=mode,
        dir=str(output_dir),
        config=config,
        name=name,
        group=group,
        id=run_id,
        resume=resume,
        settings=wandb.Settings(disable_git=True, save_code=False, console='off'),
    ) as run:
        run.define_metric(step_metric)
        run.define_metric('*', step_metric=step_metric)
        yield run
