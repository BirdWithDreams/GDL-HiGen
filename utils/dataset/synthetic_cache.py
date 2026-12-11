"""Cache routing for supported synthetic families; legacy WS behavior is retained."""
SYNTHETIC_GENERATORS = ('watts_strogatz', 'barabasi_albert', 'imdb_binary')


def prepare_cache(config):
    if config.dataset.get('generator') == 'imdb_binary':
        from utils.dataset.imdb_binary import prepare_imdb_cache
        prepare_imdb_cache(config)
    elif config.dataset.get('generator') == 'barabasi_albert':
        from utils.dataset.barabasi_albert import prepare_ba_cache
        prepare_ba_cache(config)
    else:
        from utils.dataset.watts_strogatz import prepare_cache as prepare_ws_cache
        prepare_ws_cache(config)
