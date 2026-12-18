from typing import Dict, List, Sequence

import torch
from mmengine.evaluator import Evaluator
from mmengine.logging import HistoryBuffer, print_log
from mmengine.registry import LOOPS
from mmengine.runner.amp import autocast
from mmengine.runner.base_loop import BaseLoop
from mmengine.runner.loops import _parse_losses, _update_losses


class _RSMultiSourceBaseLoop(BaseLoop):
    loop_name = "val"
    iter_before_hook = "before_val_iter"
    iter_after_hook = "after_val_iter"
    epoch_before_hook = "before_val_epoch"
    epoch_after_hook = "after_val_epoch"
    before_hook = "before_val"
    after_hook = "after_val"
    step_method = "val_step"

    def __init__(self, runner, dataloader: Dict, evaluator=None, fp16: bool = False):
        self._runner = runner
        self.fp16 = fp16
        self.losses: Dict[str, HistoryBuffer] = {}
        self.sources = []

        source_cfgs = dataloader.get("sources", dataloader)
        if not isinstance(source_cfgs, list):
            raise TypeError("RSMultiSource loop expects dataloader.sources as a list")

        for source in source_cfgs:
            prefix = source["prefix"]
            source_dataloader = runner.build_dataloader(
                source["dataloader"],
                seed=runner.seed,
                diff_rank_seed=runner._randomness_cfg.get("diff_rank_seed", False),
            )
            source_evaluator_cfg = source.get("evaluator", evaluator)
            if isinstance(source_evaluator_cfg, (dict, list)):
                source_evaluator = runner.build_evaluator(source_evaluator_cfg)
            else:
                assert isinstance(source_evaluator_cfg, Evaluator)
                source_evaluator = source_evaluator_cfg

            if hasattr(source_dataloader.dataset, "metainfo"):
                source_evaluator.dataset_meta = source_dataloader.dataset.metainfo
            else:
                print_log(
                    f"Dataset {source_dataloader.dataset.__class__.__name__} has no "
                    "metainfo. ``dataset_meta`` in evaluator will be None.",
                    logger="current",
                    level="WARNING",
                )

            self.sources.append(
                dict(
                    prefix=prefix,
                    dataloader=source_dataloader,
                    evaluator=source_evaluator,
                )
            )

    @property
    def runner(self):
        return self._runner

    def run(self) -> dict:
        self.runner.call_hook(self.before_hook)
        self.runner.call_hook(self.epoch_before_hook)
        self.runner.model.eval()

        metrics = {}
        self.losses.clear()

        for source in self.sources:
            prefix = source["prefix"]
            dataloader = source["dataloader"]
            evaluator = source["evaluator"]
            self.dataloader = dataloader
            if hasattr(dataloader.dataset, "metainfo"):
                self.runner.visualizer.dataset_meta = dataloader.dataset.metainfo

            print_log(
                f"Running RS multi-source {self.loop_name}: {prefix} "
                f"({len(dataloader.dataset)} samples)",
                logger="current",
            )

            for idx, data_batch in enumerate(dataloader):
                self.run_iter(idx, data_batch, evaluator)

            source_metrics = evaluator.evaluate(len(dataloader.dataset))
            metrics.update(source_metrics)

        if self.losses:
            metrics.update(_parse_losses(self.losses, self.loop_name))

        self.runner.call_hook(self.epoch_after_hook, metrics=metrics)
        self.runner.call_hook(self.after_hook)
        return metrics

    @torch.no_grad()
    def run_iter(self, idx: int, data_batch: Sequence[dict], evaluator) -> None:
        self.runner.call_hook(
            self.iter_before_hook, batch_idx=idx, data_batch=data_batch
        )
        with autocast(enabled=self.fp16):
            outputs = getattr(self.runner.model, self.step_method)(data_batch)

        outputs, self.losses = _update_losses(outputs, self.losses)
        evaluator.process(data_samples=outputs, data_batch=data_batch)
        self.runner.call_hook(
            self.iter_after_hook,
            batch_idx=idx,
            data_batch=data_batch,
            outputs=outputs,
        )


@LOOPS.register_module()
class RSMultiSourceValLoop(_RSMultiSourceBaseLoop):
    loop_name = "val"
    iter_before_hook = "before_val_iter"
    iter_after_hook = "after_val_iter"
    epoch_before_hook = "before_val_epoch"
    epoch_after_hook = "after_val_epoch"
    before_hook = "before_val"
    after_hook = "after_val"
    step_method = "val_step"


@LOOPS.register_module()
class RSMultiSourceTestLoop(_RSMultiSourceBaseLoop):
    loop_name = "test"
    iter_before_hook = "before_test_iter"
    iter_after_hook = "after_test_iter"
    epoch_before_hook = "before_test_epoch"
    epoch_after_hook = "after_test_epoch"
    before_hook = "before_test"
    after_hook = "after_test"
    step_method = "test_step"
