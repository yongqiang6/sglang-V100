import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import sglang.srt.model_loader.loader as loader_mod
from sglang.srt.configs.load_config import LoadFormat
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.model_loader.shard_selection import select_checkpoint_shards
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestDefaultModelLoader(CustomTestCase):
    def test_load_weights_only_precedes_postprocessing(self):
        events = []
        model = Mock()
        model.quant_config = None
        module = Mock()
        module.quant_method.process_weights_after_loading.side_effect = lambda _: (
            events.append("postprocess")
        )
        model.load_weights.side_effect = lambda _: events.append("load")
        model.named_modules.return_value = [("layer", module)]

        with (
            patch.object(loader_mod, "is_cuda_alike", return_value=False),
            patch.object(
                loader_mod,
                "device_loading_context",
                side_effect=lambda *_: nullcontext(),
            ),
        ):
            DefaultModelLoader.load_weights_and_postprocess(
                model,
                iter(()),
                torch.device("cpu"),
            )

        self.assertEqual(events, ["load", "postprocess"])

    def test_reload_requires_explicit_initial_load_marker(self):
        self.assertFalse(loader_mod.QuantizedRLModelLoader.is_reload_scenario(Mock()))
        model = torch.nn.Module()
        model.original_weights_rebuild_keys = set()
        model.recorded_loader = {}
        for marker in (None, False, 1, Mock()):
            with self.subTest(marker=marker):
                model.flash_rl_initial_load_complete = marker
                self.assertFalse(
                    loader_mod.QuantizedRLModelLoader.is_reload_scenario(model)
                )
        model.flash_rl_initial_load_complete = True
        self.assertTrue(loader_mod.QuantizedRLModelLoader.is_reload_scenario(model))

    def test_boot_paths_preserve_load_order_and_custom_override(self):
        class CustomModelLoader(DefaultModelLoader):
            def load_weights_and_postprocess(self, model, weights, target_device):
                events.append("override")
                DefaultModelLoader.load_weights_and_postprocess(
                    model, weights, target_device
                )

        for loader_class in (DefaultModelLoader, CustomModelLoader):
            with self.subTest(loader=loader_class.__name__):
                events = []
                loader = object.__new__(loader_class)
                loader.load_config = object()
                model = Mock(quant_config=None)
                model.eval.return_value = model
                model.load_weights.side_effect = lambda weights: events.append(
                    ("load", list(weights))
                )
                module = Mock()
                module.quant_method.process_weights_after_loading.side_effect = (
                    lambda _: events.append("postprocess")
                )
                model.named_modules.return_value = [("layer", module)]
                model_config = SimpleNamespace(modelopt_quant=None, dtype=torch.float32)
                resolved_source = SimpleNamespace(source=object())

                with (
                    patch.object(loader_mod, "is_cuda_alike", return_value=False),
                    patch.object(
                        loader_mod, "_get_quantization_config", return_value=None
                    ),
                    patch.object(loader_mod, "_initialize_model", return_value=model),
                    patch.object(
                        loader_mod,
                        "device_loading_context",
                        side_effect=lambda *_: nullcontext(),
                    ),
                    patch.object(
                        loader, "_get_all_weights", return_value=iter([("direct", 1)])
                    ),
                    patch.object(
                        loader,
                        "_get_weights_iterator",
                        return_value=iter([("deferred", 2)]),
                    ) as get_weights,
                ):
                    self.assertIs(
                        loader.load_model(
                            model_config=model_config,
                            device_config=SimpleNamespace(device="cpu"),
                        ),
                        model,
                    )
                    loader.commit_model_weights(
                        model=model,
                        model_config=model_config,
                        resolved_sources=(resolved_source,),
                        target_device=torch.device("cpu"),
                        startup_prefetch_active=True,
                    )

                expected = []
                for weights in ([("direct", 1)], [("deferred", 2)]):
                    if loader_class is CustomModelLoader:
                        expected.append("override")
                    expected.extend([("load", weights), "postprocess"])
                self.assertEqual(events, expected)
                get_weights.assert_called_once_with(
                    resolved_source.source,
                    resolved_source=resolved_source,
                    startup_prefetch_started=True,
                    startup_prefetch_active=True,
                )

    @staticmethod
    def _write_mtp_index(folder: Path):
        (folder / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "weight_map": {
                        "mtp.fc.weight": "a.safetensors",
                        "mtp.layer.weight": "b.safetensors",
                        "model.other.weight": "a.safetensors",
                        "model.expert.weight": "c.safetensors",
                    }
                }
            )
        )
        return [
            str(folder / name)
            for name in ("b.safetensors", "a.safetensors", "c.safetensors")
        ]

    def test_checkpoint_prefix_selection_reads_only_matching_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files = self._write_mtp_index(folder)
            self.assertEqual(
                select_checkpoint_shards(files, folder, ("mtp.",)), files[:2]
            )
            self.assertIs(select_checkpoint_shards(files, folder, None), files)
            self.assertIs(select_checkpoint_shards(files, folder, ("missing.",)), files)
            (folder / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"mtp.fc.weight": "missing.safetensors"}})
            )
            with self.assertRaisesRegex(ValueError, "Required checkpoint shards"):
                select_checkpoint_shards(files, folder, ("mtp.",))
        with tempfile.TemporaryDirectory() as tmp:
            files = [str(Path(tmp) / "a.safetensors")]
            self.assertIs(select_checkpoint_shards(files, Path(tmp), ("mtp.",)), files)

    def test_model_shard_prefix_reaches_source_and_resolved_sources(self):
        from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP

        self.assertEqual(Qwen4ExpForCausalLMMTP.checkpoint_weight_prefixes, ("mtp.",))
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files = self._write_mtp_index(folder)
            model = SimpleNamespace(checkpoint_weight_prefixes=("mtp.",))
            config = SimpleNamespace(
                model_path=tmp,
                revision=None,
                hf_config=SimpleNamespace(),
            )
            source = DefaultModelLoader.Source.init_new(config, model)
            self.assertEqual(source.checkpoint_weight_prefixes, ("mtp.",))
            loader = object.__new__(DefaultModelLoader)
            with (
                patch.object(
                    loader, "_prepare_weights", return_value=(tmp, list(files), True)
                ),
                patch.object(
                    loader_mod,
                    "maybe_add_mtp_safetensors",
                    side_effect=lambda files_, *_: files_,
                ),
            ):
                resolved = loader.resolve_model_weights(config, model)
            self.assertEqual(resolved[0].weight_files, tuple(files[:2]))

    def test_weights_iterator_filters_to_declared_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files = self._write_mtp_index(folder)
            loader = object.__new__(DefaultModelLoader)
            loader.load_config = SimpleNamespace(
                model_loader_extra_config={},
                load_format=LoadFormat.AUTO,
                draft_model_idx=None,
            )
            source = DefaultModelLoader.Source(
                model_or_path=tmp,
                revision=None,
                model_config=None,
                checkpoint_weight_prefixes=("mtp.",),
            )
            server = SimpleNamespace(
                weight_loader_disable_mmap=False,
                weight_loader_prefetch_checkpoints=False,
                weight_loader_prefetch_num_threads=1,
                weight_loader_drop_cache_after_load=False,
            )
            iterator = Mock(return_value=iter([]))
            with (
                patch.object(
                    loader, "_prepare_weights", return_value=(tmp, list(files), True)
                ),
                patch.object(loader_mod, "get_model", return_value=server),
                patch.object(
                    loader_mod,
                    "buffered_multi_thread_safetensors_weights_iterator",
                    iterator,
                ),
            ):
                self.assertEqual(list(loader._get_weights_iterator(source)), [])
            self.assertEqual(list(iterator.call_args.args[0]), files[:2])


if __name__ == "__main__":
    unittest.main()
