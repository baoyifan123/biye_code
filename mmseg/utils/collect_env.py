# Copyright (c) OpenMMLab. All rights reserved.
from mmcv.utils import collect_env as collect_base_env
from mmcv.utils import get_git_hash

import mmseg


def collect_env():
    """Collect the information of the running environments."""
    try:
        env_info = collect_base_env()
    except Exception as e:
        # On Windows without MSVC Build Tools, mmcv's collect_env fails when querying the C compiler.
        env_info = {'env_info_error': str(e)}
    env_info['MMSegmentation'] = f'{mmseg.__version__}+{get_git_hash()[:7]}'

    return env_info


if __name__ == '__main__':
    for name, val in collect_env().items():
        print('{}: {}'.format(name, val))
