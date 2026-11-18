import os
import sys
import traceback
from pprint import pprint
import numpy as np
import torch

from higen_runner import HiGeN_Runner
from utils.arg_helper import parse_arguments, get_config
from utils.gnn_model import grit_settings
from utils.logger import setup_logging
from utils.wandb_logging import track_run

torch.set_printoptions(profile='full')

command_str = None
################################################################
## TEMP DEBUG
# command_str = "-c configs/higen_simple2.yaml --hp dist=mix_multinomial+Bern"
# command_str = "-c configs/higen_Enz.yaml --hp dist=mix_multinomial+Bern"
# command_str = "-c configs/higen_Ego2.yaml --hp dist=mix_multinomial+Bern"

################################################################

def make_config(command_str=command_str):
    args = parse_arguments(command_str)
    # os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    config = get_config(args.config_file, is_test=args.test,
                        tag='{}-{}'.format(args.hp, args.tag) if not args.tag is None else args.hp,
                        subdir=args.subdir,
                        hp_txt=args.hp,
                        gpu=args.gpu,
                        test_model_name=args.model_name,
                        draw_training=args.draw_training)
    config.use_amp = args.amp
    # The flag below controls whether to allow TF32 on matmul. This flag defaults to False in PyTorch 1.12 and later.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # PyTorch 2.8's memory-efficient attention backward produced NaNs on
    # padded SBM batches. Use the other available SDPA implementations.
    torch.backends.cuda.enable_mem_efficient_sdp(False)

    config._verbose = 3

    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)

    # to log some info
    log_file = os.path.join(config.save_dir, "log_exp_{}.txt".format(config.run_id))
    logger = setup_logging(args.log_level, log_file)
    logger.info("Writing log file to {}".format(log_file))
    logger.info("Exp instance g_id = {}".format(config.run_id))
    logger.info("Exp comment = {}".format(args.comment))
    logger.info("Config =")
    print("<>" * 30)
    pprint(config)
    print("<>" * 30)
    print('device', config.device)
    logger.info(f"Use AUTOMATIC MIXED PRECISION (AMP): {config.use_amp}")
    return config, args, logger


#####################################

def run_main(config, args, logger):
    if args.prepare_data and not config.dataset.is_overwrite_precompute:
        raise ValueError('--prepare_data requires dataset.is_overwrite_precompute: true in a dedicated preparation config')
    runner = HiGeN_Runner(config)

    if args.prepare_data:
        logger.info('Dataset preparation completed; no training was started')
    elif args.draw_training:
        runner.store_test_dev()

    elif not args.test:
        metadata = {
            'smoke_test': bool(config.get('smoke_test', False)) or
                          'smoke' in os.path.basename(getattr(args, 'config_file', '')).lower(),
            'dataset': config.dataset.name,
            'distribution': config.model.dist,
            'link_predictor': config.model.LP_model,
            'seed': config.seed,
            'batch_size': config.train.batch_size,
            'optimizer': config.train.optimizer,
            'learning_rate': config.train.lr,
            'max_epoch': config.train.max_epoch,
            'resume_epoch': config.train.resume_epoch if config.train.is_resume else 0,
            'node_order': config.dataset.node_order,
            'hierarchy_depth': config.dataset.num_levels,
            'gps_layers': config.model.get('layers_gps'),
            'gps_layer_type': config.gt.layer_type,
            'context_parent': config.model.context_parent,
            'gnn_aug_part': config.model.get('gnn_aug_part', 'GATgran'),
            'gnn_aug_bipart': config.model.get('gnn_aug_bipart', 'GATgran'),
            'grit': dict(grit_settings(config)) if 'GRIT' in (
                config.model.context_parent + config.model.get('gnn_aug_bipart', '')) else None,
            'gps_hidden_dim': config.model.get('hidden_dim_gps'),
            'mixture_components': config.model.num_mix_component,
            'mask_bipart_attention': config.model.get('mask_bipart_attention', 'BiasedTransformer' in config.gt.layer_type),
            'amp': config.use_amp,
        }
        with track_run('train', runner.config.save_dir, metadata) as tracking:
            runner.train(tracking=tracking)
    else:
        config.train.is_resume = False
        print("save dir : ", config.save_dir)
        runner.test(compute_metrics=None, save_graphs=True)


if __name__ == '__main__':
    # A separately supervised parallel run may already own a queued variant.
    from parallel_variant_gate import wait_for_parallel_variant
    if wait_for_parallel_variant(sys.argv[1:]):
        sys.exit(0)
    config, args, logger = make_config(command_str=command_str)
    run_main(config, args, logger)
    sys.exit(0)
