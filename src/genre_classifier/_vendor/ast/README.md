ast_models.py was copied from the original repo of the AST model.

Source: https://github.com/YuanGongND/ast/blob/master/src/models/ast_models.py
License: BSD-3-Clause

Changes made:
- Removed original line 13 `os.environ['TORCH_HOME'] = '../../pretrained_models'` to cache weights in the PyTorch default directory.
- Removed original line 164 `@autocast()` and line 10 `from torch.cuda.amp import autocast` - unlike original AST training code, the training script in this repo doesn't use GradScaler.
- Changed lines 122-126 to use project's path for storing pretrained model.