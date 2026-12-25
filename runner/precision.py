from contextlib import contextmanager
import torch


@contextmanager
def isolated_reward_precision(device_type='cuda'):
    """Contain SAM3's persistent autocast side effect, including on errors.

SAM3 retains an entered autocast context internally. Restore the public thread
state rather than manipulating its private nesting counter; sampler/LPIPS calls
also explicitly disable autocast and its weight cache.
"""
    enabled = torch.is_autocast_enabled(device_type)
    dtype = torch.get_autocast_dtype(device_type)
    cache = torch.is_autocast_cache_enabled()
    matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    cudnn_flags = (torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark,
                   torch.backends.cudnn.deterministic)
    try:
        yield
    finally:
        torch.set_autocast_enabled(device_type, enabled)
        torch.set_autocast_dtype(device_type, dtype)
        torch.set_autocast_cache_enabled(cache)
        torch.clear_autocast_cache()
        torch.backends.cuda.matmul.allow_tf32 = matmul_tf32
        (torch.backends.cudnn.allow_tf32, torch.backends.cudnn.benchmark,
         torch.backends.cudnn.deterministic) = cudnn_flags
