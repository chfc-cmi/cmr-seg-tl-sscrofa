dependencies = ['torch', 'fastai']
import os
import sys

import torch
from fastai.learner import load_learner

MODEL_URL = "https://github.com/chfc-cmi/cmr-seg-tl-sscrofa/releases/download/v1.0.0/dice_70_50-final.pkl"
MODEL_SHA256 = "78fbf938d6ea446b074dee2dd47d8b861be1520fddb165aa395f52489a9a0a5d"


def _training_only(*args, **kwargs):
    raise NotImplementedError("This function is only a placeholder, see code/train_model_dice.ipynb")


def cmr_seg_sscrofa(**kwargs):
    """ # This docstring shows up in hub.help()
    Segmentation of left ventricle (1) and myocardium (2) in 7T cardiac cine MRI of pigs (Sus scrofa).
    Returns a fastai Learner. Keyword arguments are passed on to fastai's load_learner (e.g. cpu=False).
    Publication: https://doi.org/10.1038/s41598-024-61417-4
    """
    dst_dir = os.path.join(torch.hub.get_dir(), 'checkpoints')
    os.makedirs(dst_dir, exist_ok=True)
    dst = os.path.join(dst_dir, 'cmr-seg-tl-sscrofa_' + os.path.basename(MODEL_URL))
    if not os.path.isfile(dst):
        torch.hub.download_url_to_file(MODEL_URL, dst, hash_prefix=MODEL_SHA256, progress=True)
    # The exported learner references these functions from the training notebook.
    # They have to exist in __main__ for unpickling but are not needed for prediction.
    main = sys.modules['__main__']
    for name in ('label_func', 'acc_seg', 'diceComb', 'diceLV', 'diceMY'):
        if not hasattr(main, name):
            setattr(main, name, _training_only)
    return load_learner(dst, **kwargs)
