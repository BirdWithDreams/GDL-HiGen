import os
from pprint import pprint
import random
import sys
import traceback

import numpy as np
import torch

from higen_runner import HiGeN_Runner
from model_gran import GRANRunner
from utils.arg_helper import get_config, parse_arguments
from utils.gnn_model import grit_settings
from utils.logger import setup_logging
from utils.wandb_logging import track_run

torch.set_printoptions(profile='full')


def make_config(command_str=None):
    args = parse_arguments(command_str=command_str)
    config = get_config(
        args.config_file,
        is_test=args.test,
        tag=args.tag,
        gpu=args.gpu,
        hp_txt=args.hp,
        subdir=args.subdir,
        test_model_name=args.model_name,
        draw_training=args.draw_training,
        seed=args.seed,
        ordering_seed=args.ordering_seed,
    )
    config.use_amp = args.amp

    # Allow TF32 on Ampere+ GPUs; disable PyTorch 2.8 mem-efficient SDPA which
    # produced backward NaNs on padded SBM batches.
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cuda.enable_mem_efficient_sdp(False)

    config._verbose = 3

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)

    log_file = os.path.join(config.save_dir, f'log_exp_{config.run_id}.txt')
    logger = setup_logging(args.log_level, log_file)
    logger.info(f'Writing log file to {log_file}')
    logger.info(f'Exp instance id = {config.run_id}')
    logger.info(f'Exp comment = {args.comment}')
    logger.info('Config =')
    pprint(config)
    return config, args, logger


def _tracking_metadata(config, args):
    is_gran = config.model.get('name') == 'GRANMixtureBernoulli'
    meta = {
        'smoke_test': bool(config.get('smoke_test', False))
        or 'smoke' in os.path.basename(getattr(args, 'config_file', '')).lower(),
        'model': config.model.get('name', 'model_higen'),
        'dataset': config.dataset.name,
        'seed': config.seed,
        'batch_size': config.train.batch_size,
        'optimizer': config.train.get('optimizer', 'Adam'),
        'learning_rate': config.train.lr,
        'train_mode': config.train.get('mode', 'epoch'),
        'max_epoch': config.train.get('max_epoch'),
        'max_updates': config.train.get('max_updates'),
        'ordering_mode': config.dataset.get('ordering_mode', 'none'),
        'ordering_seed': config.dataset.get('ordering_seed'),
        'amp': config.use_amp,
    }
    if not is_gran:
        ctx_parent = config.model.get('context_parent', '')
        gnn_bp = config.model.get('gnn_aug_bipart', '')
        meta.update({
            'distribution': config.model.get('dist'),
            'layers_gps': config.model.get('layers_gps'),
            'gps_layer_type': config.gt.layer_type if hasattr(config, 'gt') else None,
            'context_parent': ctx_parent,
            'gnn_aug_bipart': gnn_bp,
            'grit': dict(grit_settings(config)) if 'GRIT' in (ctx_parent + gnn_bp) else None,
            'gps_hidden_dim': config.model.get('hidden_dim_gps'),
            'mixture_components': config.model.get('num_mix_component'),
            'mask_bipart_attention': config.model.get('mask_bipart_attention'),
        })
    return meta


def run_main(config, args, logger):
    if args.prepare_data and not config.dataset.get('is_overwrite_precompute', False):
        raise ValueError('--prepare_data requires dataset.is_overwrite_precompute: true')
    if args.test:
        config.train.is_resume = False

    is_gran = config.model.get('name') == 'GRANMixtureBernoulli'
    runner = GRANRunner(config) if is_gran else HiGeN_Runner(config)

    try:
        if args.prepare_data:
            logger.info('Dataset preparation completed; no training was started')
        elif args.draw_training:
            runner.store_test_dev()
        elif args.test:
            runner.test()
        elif args.eval_only:
            with track_run('eval', config.save_dir, _tracking_metadata(config, args)) as tracking:
                runner.evaluate(checkpoint_override=args.checkpoint, tracking=tracking)
        else:
            with track_run('train', config.save_dir, _tracking_metadata(config, args)) as tracking:
                runner.train(tracking=tracking)
                if config.get('eval'):
                    runner.evaluate(tracking=tracking)
    except Exception:
        logger.error(traceback.format_exc())
        raise
    finally:
        if hasattr(runner, 'writer') and runner.writer is not None:
            runner.writer.close()


if __name__ == '__main__':
    config, args, logger = make_config()
    run_main(config, args, logger)
    sys.exit(0)
