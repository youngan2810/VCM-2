import sys
from pathlib import Path


def _assert_module_under_root(module, root: Path):
    module_file = getattr(module, "__file__", None)
    if not module_file:
        raise RuntimeError(f"Cannot verify imported module: {module}")
    resolved = Path(module_file).resolve()
    if root != resolved and root not in resolved.parents:
        raise RuntimeError(
            f"Imported DCVC module from the wrong tree: {resolved}; expected under {root}. "
            "Restart the Python process so an older 'src' package is not cached."
        )


def force_pytorch_training_paths(root: Path):
    """Disable DCVC-RT's inference-only CUDA proxies for differentiable training.

    Upstream commit 819c219 selects custom CUDA proxies solely from
    CUSTOMIZED_CUDA_INFERENCE + CUDA availability; it does not check
    ``module.training``. Those proxies are optimized for entropy-coded inference
    and may cache/fuse parameters, so they must never be used by this trainer.

    We do not edit the upstream tree. Instead, after import, we force every
    copied module-level flag to False. Functions imported from cuda_inference
    also observe the disabled flag through that module's globals.
    """
    import src.layers.cuda_inference as cuda_inference
    import src.layers.layers as layers
    import src.models.image_model as image_model
    import src.models.video_model as video_model

    modules = (cuda_inference, layers, image_model, video_model)
    for module in modules:
        _assert_module_under_root(module, root)
        if hasattr(module, "CUSTOMIZED_CUDA_INFERENCE"):
            module.CUSTOMIZED_CUDA_INFERENCE = False

    still_enabled = [
        module.__name__
        for module in modules
        if bool(getattr(module, "CUSTOMIZED_CUDA_INFERENCE", False))
    ]
    if still_enabled:
        raise RuntimeError(
            "Failed to disable inference-only CUDA paths: " + ", ".join(still_enabled)
        )
    return True


def configure_dcvc(dcvc_rt_root):
    root = Path(dcvc_rt_root).resolve()
    if not (root / "src" / "models" / "video_model.py").is_file():
        raise FileNotFoundError(f"Invalid DCVC-RT root: {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    # Import modules first, then hard-disable their inference-only CUDA proxy
    # flags before any model forward can run.
    import src.models.image_model as image_model_module
    import src.models.video_model as video_model_module
    import src.utils.common as common_module
    import src.utils.transforms as transforms_module

    for module in (
        image_model_module, video_model_module, common_module, transforms_module
    ):
        _assert_module_under_root(module, root)
    force_pytorch_training_paths(root)

    return (
        image_model_module.DMCI,
        video_model_module.DMC,
        common_module.get_state_dict,
        transforms_module.rgb2ycbcr,
        transforms_module.ycbcr2rgb,
    )
