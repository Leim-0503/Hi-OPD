from mmengine.dist import is_main_process
from mmengine.hooks import Hook
from mmdet.registry import HOOKS


@HOOKS.register_module()
class LastCheckpointAliasHook(Hook):
    """Overwrite a resume-friendly latest checkpoint after every epoch."""

    priority = "VERY_LOW"

    def __init__(self, filename: str = "last.pth") -> None:
        self.filename = filename

    def after_train_epoch(self, runner) -> None:
        if not is_main_process():
            return

        meta = dict(epoch=runner.epoch + 1, iter=runner.iter)
        runner.save_checkpoint(
            runner.work_dir,
            self.filename,
            save_optimizer=True,
            save_param_scheduler=True,
            meta=meta,
            by_epoch=True,
        )
