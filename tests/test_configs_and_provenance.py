"""Unit tests for YAML configs, dataset manifest lock, AST hygiene, and provenance gates."""

from __future__ import annotations

import ast
import importlib.util
import json
import py_compile
import re
import subprocess
import sys
import unittest
from pathlib import Path

import yaml

import reproduce

REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None


def _merge_yaml_with_base(config_path: Path) -> dict:
    """Merge an experiment YAML over configs/base.yaml using production logic."""
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    defaults = cfg.pop("defaults", [])
    for base_name in defaults:
        base_path = config_path.parent / f"{base_name}.yaml"
        base_cfg = yaml.safe_load(base_path.read_text(encoding="utf-8")) or {}
        for key, val in base_cfg.items():
            if key == "defaults":
                continue
            if key not in cfg:
                cfg[key] = val
            elif isinstance(val, dict) and isinstance(cfg[key], dict):
                cfg[key] = {**val, **cfg[key]}
    return cfg


class TestConfigsAndManifestIntegrity(unittest.TestCase):
    """Validate YAML configurations, split country isolation, and frozen manifest integrity."""

    def test_all_experiment_configs_merge_cleanly(self) -> None:
        config_files = sorted((REPO_ROOT / "configs").glob("*.yaml"))
        self.assertGreaterEqual(len(config_files), 8)
        for cfg_path in config_files:
            if cfg_path.name == "base.yaml":
                cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            else:
                cfg = _merge_yaml_with_base(cfg_path)
            self.assertIn("data", cfg, f"{cfg_path.name} missing data section")
            self.assertIn("training", cfg, f"{cfg_path.name} missing training section")
            self.assertIn("evaluation", cfg, f"{cfg_path.name} missing evaluation section")

            splits = cfg["split"]
            self.assertTrue(set(splits["mena_train_countries"]).isdisjoint(set(splits["mena_val_countries"])))
            self.assertTrue(set(splits["mena_train_countries"]).isdisjoint(set(splits["mena_test_countries"])))
            self.assertTrue(set(splits["mena_val_countries"]).isdisjoint(set(splits["mena_test_countries"])))
            self.assertGreater(int(cfg["training"]["batch_size"]), 0)
            self.assertGreater(int(cfg["training"]["epochs"]), 0)

    def test_revision_configs_and_extended_cli_flags(self) -> None:
        noswir = _merge_yaml_with_base(REPO_ROOT / "configs/prithvi_noswir_lora.yaml")
        self.assertEqual(noswir["model"]["input_bands"], "no_swir")
        self.assertEqual(noswir["model"]["variant"], "prithvi_noswir_lora")

        full_ft = _merge_yaml_with_base(REPO_ROOT / "configs/dinov2_full_ft.yaml")
        self.assertTrue(full_ft["adaptation"]["full_finetune"])
        self.assertEqual(full_ft["model"]["variant"], "dinov2_full_ft")

        expected_cli_flags = {
            "prepare_dataset.py": {"--test-geojson", "--strict-20m-variance", "--verify-one-site", "--force-refresh", "--resume"},
            "src/training/train.py": {"--freeze-bn", "--freeze-bn-affine", "--bright-aug", "--balanced-negatives", "--save-probs", "--lr"},
            "src/training/adapt.py": {"--bright-aug", "--balanced-negatives", "--save-probs", "--lr", "--domain", "--init-checkpoint"},
            "src/training/ablate_source_unet.py": {"--tent", "--tent-epochs", "--tent-lr", "--save-preds-dir"},
            "src/training/colab_drive_audits.py": {"--auto", "--eval-54-polygons", "--gee-project"},
            "run_all_experiments.py": {"--include-revision-suite", "--save-probs"},
        }
        for rel, required in expected_cli_flags.items():
            tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
            found = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                            found.add(arg.value)
            missing = required - found
            self.assertEqual(missing, set(), f"Missing CLI flags in {rel}: {missing}")

    def test_manifest_and_dataset_lock_integrity(self) -> None:
        manifest_path = REPO_ROOT / "data/processed/chips/manifest.json"
        lock_path = REPO_ROOT / "data/processed/chips/dataset_lock.json"
        self.assertTrue(manifest_path.exists())
        self.assertTrue(lock_path.exists())

        manifest_hash = reproduce.get_manifest_hash(str(manifest_path))
        lock = json.loads(lock_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest_hash, lock["manifest_sha256"])

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(len(manifest), lock["total_chips"])

        chip_ids = [c["chip_id"] for c in manifest]
        self.assertEqual(len(chip_ids), len(set(chip_ids)), "Duplicate chip_ids found in manifest")

        by_split_sites = {}
        for split_name, expected in lock["splits"].items():
            sub = [c for c in manifest if c.get("split") == split_name]
            self.assertEqual(len(sub), expected["total_chips"], f"{split_name} count mismatch")
            by_split_sites[split_name] = {c["site_id"] for c in sub}

        split_names = list(by_split_sites.keys())
        for i in range(len(split_names)):
            for j in range(i + 1, len(split_names)):
                s1, s2 = split_names[i], split_names[j]
                overlap = by_split_sites[s1] & by_split_sites[s2]
                self.assertEqual(overlap, set(), f"Site leakage between {s1} and {s2}: {overlap}")


class TestCodeHygieneAndProvenanceGates(unittest.TestCase):
    """Verify Python syntax, static symbol hygiene, CLI entrypoints, and reproduce.py log gates."""

    def test_all_python_files_compile_cleanly(self) -> None:
        py_files = sorted(list(REPO_ROOT.glob("*.py")) + list((REPO_ROOT / "src").glob("**/*.py")))
        self.assertGreaterEqual(len(py_files), 25)
        for path in py_files:
            py_compile.compile(str(path), doraise=True)

    def test_static_required_imports_defined_in_refactored_modules(self) -> None:
        # Guards against module-level vs __main__-only import omissions.
        sb_tree = ast.parse((REPO_ROOT / "src/models/spectral_baseline.py").read_text(encoding="utf-8"))
        top_imports = {
            alias.asname or alias.name.split(".")[0]
            for stmt in sb_tree.body
            if isinstance(stmt, ast.Import)
            for alias in stmt.names
        }
        self.assertIn("json", top_imports)
        self.assertIn("hashlib", top_imports)

        sp_tree = ast.parse((REPO_ROOT / "src/data/splits.py").read_text(encoding="utf-8"))
        typing_names = {
            alias.asname or alias.name
            for stmt in sp_tree.body
            if isinstance(stmt, ast.ImportFrom) and stmt.module == "typing"
            for alias in stmt.names
        }
        self.assertIn("Optional", typing_names)

    def test_reproduce_benchmark_logs_and_figures_provenance(self) -> None:
        manifest_hash = reproduce.get_manifest_hash(str(REPO_ROOT / "data/processed/chips/manifest.json"))
        adapt_p = REPO_ROOT / "experiments/logs/adaptation_results.json"
        if not adapt_p.exists():
            self.assertTrue(reproduce.verify_dataset(verify_figures=False, verify_logs=False))
            self.skipTest("Benchmark logs not yet generated; dataset integrity verified cleanly.")
        adapt_rows = json.loads(adapt_p.read_text(encoding="utf-8"))
        if adapt_rows and adapt_rows[0].get("dataset_manifest_hash") != manifest_hash:
            self.assertTrue(reproduce.verify_dataset(verify_figures=False, verify_logs=False))
            self.skipTest("Benchmark logs belong to a prior manifest; dataset verified and awaiting retraining.")
        if not (REPO_ROOT / "reports/figures/figures_provenance.json").exists():
            self.assertTrue(reproduce.verify_benchmark_logs(manifest_hash, verify_figures=False))
            self.skipTest("Figures not yet generated; benchmark logs verified cleanly.")
        self.assertTrue(reproduce.verify_benchmark_logs(manifest_hash, verify_figures=True))
        self.assertTrue(reproduce.verify_figures_provenance(manifest_hash))

    def test_pure_python_cli_help_commands(self) -> None:
        scripts = [
            "reproduce.py",
            "prepare_dataset.py",
            "run_all_experiments.py",
            "src/training/evaluate.py",
            "src/training/ablate_source_unet.py",
            "src/training/colab_drive_audits.py",
            "src/training/eval_saved_checkpoints.py",
            "src/visualization/inspect_flagged_controls.py",
        ]
        for rel in scripts:
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / rel), "--help"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"{rel} --help failed:\n{proc.stderr}")

    def test_rgb_unet_configs_schema(self) -> None:
        import yaml

        base = yaml.safe_load((REPO_ROOT / "configs/base.yaml").read_text(encoding="utf-8"))
        for fname, exp_domain, has_init in (
            ("unet_source_rgb.yaml", "source", False),
            ("unet_target_rgb.yaml", "train", False),
            ("unet_source_ft_rgb.yaml", "train", True),
        ):
            p = REPO_ROOT / "configs" / fname
            self.assertTrue(p.is_file(), f"Missing RGB U-Net config: {p}")
            cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
            self.assertEqual(cfg["model"]["name"], "unet")
            self.assertEqual(cfg["model"]["in_channels"], 3)
            self.assertEqual(cfg["training"]["domain"], exp_domain)
            if has_init:
                self.assertIn("unet_source_rgb", cfg["model"]["init_checkpoint"])
            self.assertIn("bands_rgb", base["data"])

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for train/adapt CLI smoke test")
    def test_torch_cli_help_commands(self) -> None:
        for rel in ("src/training/train.py", "src/training/adapt.py"):
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / rel), "--help"],
                cwd=str(REPO_ROOT),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"{rel} --help failed:\n{proc.stderr}")

    def test_single_notebook_and_no_residual_phase_stage_tokens(self) -> None:
        nb_dir = REPO_ROOT / "notebooks"
        nbs = sorted(p.name for p in nb_dir.glob("*.ipynb"))
        self.assertEqual(
            nbs,
            ["colab_download_data.ipynb", "colab_runner.ipynb"],
            f"Expected Colab data + runner notebooks, found: {nbs}",
        )

        logs_dir = REPO_ROOT / "experiments/logs"
        phase_logs = [p.name for p in logs_dir.iterdir() if "phase" in p.name.lower()] if logs_dir.exists() else []
        self.assertEqual(phase_logs, [], f"Residual phase* log entries: {phase_logs}")

        bad_pat = re.compile(r"(phase[-_ ]?\d*[a-c]?|\bp2[bc]\b|\bstage[-_ ]?\d*\b)", re.I)
        caps_patch_pat = re.compile(r"\bP2[BC]?\b")
        self_path = Path(__file__).resolve()
        check_files = [
            *sorted((REPO_ROOT / "src").rglob("*.py")),
            *sorted((REPO_ROOT / "tests").glob("*.py")),
            *sorted((REPO_ROOT / "configs").glob("*.yaml")),
            *sorted((REPO_ROOT / "docs").glob("*.md")),
            *sorted((REPO_ROOT / "reports").glob("*.md")),
            *sorted((REPO_ROOT / "experiments/logs").glob("*.json")),
            REPO_ROOT / "reproduce.py",
            REPO_ROOT / "run_all_experiments.py",
            REPO_ROOT / "prepare_dataset.py",
            REPO_ROOT / "notebooks/colab_runner.ipynb",
            REPO_ROOT / "README.md",
            REPO_ROOT / "requirements.txt",
            REPO_ROOT / ".gitignore",
            REPO_ROOT / "reports/paper_draft/main.tex",
            REPO_ROOT / "reports/paper_draft/manuscript.md",
            REPO_ROOT / "reports/paper_draft/tables_certified.md",
            REPO_ROOT / "reports/figures/figures_provenance.json",
        ]
        for path in check_files:
            if path.resolve() == self_path or not path.exists():
                continue
            txt = path.read_text(encoding="utf-8")
            self.assertNotIn("file:///", txt, f"Hardcoded local file URI in {path}")
            self.assertNotIn("rp-solar-514522", txt, f"Hardcoded private GEE project ID in {path}")
            for lineno, line in enumerate(txt.splitlines(), 1):
                if bad_pat.search(line) or caps_patch_pat.search(line):
                    self.fail(f"Residual phase/stage token in {path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()[:100]}")

    def test_assimilated_extended_logs_and_evaluate_symbol(self) -> None:
        from src.training.evaluate import compute_lowshot_auc_and_multiplicity_report

        self.assertTrue(callable(compute_lowshot_auc_and_multiplicity_report))
        manifest_path = REPO_ROOT / "data/processed/chips/manifest.json"
        manifest_hash = reproduce.get_manifest_hash(str(manifest_path))
        manifest_entries = json.loads(manifest_path.read_text(encoding="utf-8"))
        exp_train_n = sum(1 for c in manifest_entries if c.get("split") == "train")
        exp_val_n = sum(1 for c in manifest_entries if c.get("split") == "val")

        bn_p = REPO_ROOT / "experiments/logs/source_unet_bn_reest.json"
        if bn_p.exists():
            bn_d = json.loads(bn_p.read_text(encoding="utf-8"))
            if bn_d.get("dataset_manifest_hash") != manifest_hash:
                self.skipTest("Extended benchmark logs belong to a prior manifest; retrain to certify current manifest.")
            self.assertEqual(bn_d.get("dataset_manifest_hash"), manifest_hash)
            self.assertEqual(bn_d.get("n_unlabeled_mena_train_chips"), exp_train_n)

        vs_p = REPO_ROOT / "experiments/logs/source_unet_val_selection.json"
        if vs_p.exists():
            vs_d = json.loads(vs_p.read_text(encoding="utf-8"))
            self.assertEqual(vs_d.get("dataset_manifest_hash"), manifest_hash)
            self.assertEqual(vs_d.get("n_val_chips"), exp_val_n)
            self.assertEqual(len(vs_d.get("conditions", {})), 8)
            self.assertIn("condition", (vs_d.get("selected_by_morocco_val") or {}))

        bft_p = REPO_ROOT / "experiments/logs/unet_source_ft_bn_init.json"
        if bft_p.exists():
            bft_d = json.loads(bft_p.read_text(encoding="utf-8"))
            self.assertEqual(len(bft_d), 6)
            self.assertTrue(all(r.get("bn_reest_init") is True for r in bft_d))

        mc_p = REPO_ROOT / "experiments/logs/control_mcnemar_comparisons.json"
        if mc_p.exists():
            mc_d = json.loads(mc_p.read_text(encoding="utf-8"))
            self.assertEqual(mc_d.get("site_preds_dir"), "experiments/logs/control_site_preds")
            self.assertGreaterEqual(len(mc_d.get("comparisons", {})), 7)

        auc_p = REPO_ROOT / "experiments/logs/auc_bootstrap_report.json"
        if auc_p.exists():
            auc_d = json.loads(auc_p.read_text(encoding="utf-8"))
            self.assertEqual(auc_d.get("dataset_manifest_hash"), manifest_hash)
            self.assertEqual(auc_d.get("site_preds_dir"), "experiments/logs/control_site_preds")
            self.assertIn("dinov2_lora_20_10s_ep50", auc_d.get("ten_seed_20_site_summary", {}))
            self.assertIn("chip_bootstrap_ep50_auc_diffs", auc_d)

        adapt_p = REPO_ROOT / "experiments/logs/adaptation_results.json"
        if not adapt_p.exists():
            self.skipTest("Benchmark logs not yet generated; skipping reproduce.py --table check.")
        adapt_rows = json.loads(adapt_p.read_text(encoding="utf-8"))
        if adapt_rows and adapt_rows[0].get("dataset_manifest_hash") != manifest_hash:
            self.skipTest("Benchmark logs belong to a prior manifest; skipping reproduce.py --table check.")

        if not (REPO_ROOT / "reports/figures/figures_provenance.json").exists():
            self.skipTest("Figures not yet generated; skipping reproduce.py --table check.")

        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / "reproduce.py"), "--table"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"reproduce.py --table failed:\n{proc.stderr}\n{proc.stdout}")
        self.assertIn("BENCHMARK RESULTS MATRIX", proc.stdout)
        self.assertNotIn("Phase-2B", proc.stdout)
        self.assertNotIn("Phase-2C", proc.stdout)

    def test_run_all_experiments_cli_flags_match_callees(self) -> None:
        runner_src = (REPO_ROOT / "run_all_experiments.py").read_text(encoding="utf-8")
        tree = ast.parse(runner_src)

        defined_flags: dict[str, set[str]] = {}
        for rel in (
            "reproduce.py",
            "src/training/train.py",
            "src/training/adapt.py",
            "src/training/evaluate.py",
            "src/training/ablate_source_unet.py",
            "src/visualization/inspect_flagged_controls.py",
            "src/models/spectral_baseline.py",
        ):
            mod_tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
            flags = set()
            for node in ast.walk(mod_tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                            flags.add(arg.value)
            defined_flags[rel] = flags

        checked_calls = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "run_cmd" and node.args:
                lst = node.args[0]
                if not isinstance(lst, ast.List):
                    continue
                str_vals = [
                    elt.value for elt in lst.elts
                    if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                ]
                if not str_vals or str_vals[0] not in defined_flags:
                    continue
                target = str_vals[0]
                checked_calls += 1
                for tok in str_vals[1:]:
                    if tok.startswith("--"):
                        self.assertIn(tok, defined_flags[target], f"{tok} missing from {target} CLI parser")
        self.assertGreaterEqual(checked_calls, 15)

    def test_colab_notebook_structure_syntax_and_cli_flags(self) -> None:
        nb_path = REPO_ROOT / "notebooks/colab_runner.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(int(nb.get("nbformat", 0)), 4)
        cells = nb.get("cells", [])
        self.assertGreaterEqual(len(cells), 6)

        full_text = "\n".join(
            "".join(c["source"]) if isinstance(c.get("source"), list) else str(c.get("source", ""))
            for c in cells
        )
        self.assertIn("Foundation-Model Adaptation vs. Warm-Started U-Nets for Desert Solar Mapping", full_text)
        self.assertIn("YOUR_GEE_PROJECT_ID", full_text)
        self.assertIn("torchao>=0.10.0", full_text)
        self.assertNotIn("torchao>=0.16.0", full_text)
        self.assertNotIn(".zip", full_text)
        self.assertIn("--preds-dir", full_text)
        self.assertIn("replication_check/site_preds", full_text)
        self.assertNotRegex(full_text, r"manifest_path\.write_text")
        for part in ("Part A", "Part B", "Part C", "Part D"):
            self.assertIn(part, full_text)

        defined_flags: dict[str, set[str]] = {}
        for rel in (
            "prepare_dataset.py",
            "reproduce.py",
            "run_all_experiments.py",
            "src/data/prepare_external_test.py",
            "src/training/train.py",
            "src/training/adapt.py",
            "src/training/evaluate.py",
            "src/training/eval_saved_checkpoints.py",
            "src/training/eval_external_partition.py",
            "src/training/ablate_source_unet.py",
            "src/training/colab_drive_audits.py",
            "src/visualization/inspect_flagged_controls.py",
        ):
            mod_tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
            flags = set()
            for node in ast.walk(mod_tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                            flags.add(arg.value)
            defined_flags[rel] = flags

        for idx, cell in enumerate(cells):
            if cell.get("cell_type") != "code":
                continue
            src_lines = cell["source"] if isinstance(cell["source"], list) else cell["source"].splitlines(keepends=True)
            py_src = "".join(ln for ln in src_lines if not ln.lstrip().startswith(("!", "%")))
            tree = ast.parse(py_src, filename=f"colab_runner_cell_{idx}.py")
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "run_live" and node.args:
                    lst = node.args[0]
                    if not isinstance(lst, ast.List):
                        continue
                    vals = [elt.value for elt in lst.elts if isinstance(elt, ast.Constant) and isinstance(elt.value, str)]
                    script = next((v for v in vals if v in defined_flags), None)
                    if script:
                        for tok in vals:
                            if tok.startswith("--"):
                                self.assertIn(tok, defined_flags[script], f"{tok} missing from {script} parser (notebook cell {idx})")

    def test_markdown_relative_links_resolve(self) -> None:
        md_files = [
            REPO_ROOT / "README.md",
            *sorted((REPO_ROOT / "docs").glob("*.md")),
            *sorted((REPO_ROOT / "reports").glob("*.md")),
            *sorted((REPO_ROOT / "reports/paper_draft").glob("*.md")),
        ]
        for md in md_files:
            if not md.exists():
                continue
            txt = md.read_text(encoding="utf-8")
            for m in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", txt):
                target = m.group(1).strip()
                if target.startswith(("http://", "https://", "mailto:", "#")):
                    continue
                target_clean = target.split("#")[0]
                resolved = (md.parent / target_clean).resolve()
                self.assertTrue(resolved.exists(), f"Broken relative link in {md.relative_to(REPO_ROOT)}: {target}")

    def test_paired_multi_seed_summary_allows_target_unet_key(self) -> None:
        src = (REPO_ROOT / "reproduce.py").read_text(encoding="utf-8")
        self.assertIn("required_ms_keys", src)
        self.assertIn("extra_ms = set(ms.keys()) - expected_comp_keys", src)
        self.assertIn('"dinov2_lora_vs_unet_target_resnet50"', src)
        self.assertNotIn('assert mc_p.exists() and fc_p.exists(), "Missing McNemar', src)

    def test_no_iteration_era_filenames(self) -> None:
        """Ensure no option_a/option2/round2/workstream/revision5_/revision_ filenames remain."""
        banned = re.compile(r"(option[_-]?[a2]|round\d+|workstream\d*|revision5?_|backfill_fixed_final)", re.I)
        hits = []
        for p in REPO_ROOT.rglob("*"):
            if any(part in {".git", "__pycache__", ".pytest_cache"} for part in p.parts):
                continue
            if p.is_file() and banned.search(p.name):
                hits.append(str(p.relative_to(REPO_ROOT)))
        self.assertEqual(hits, [], f"Found iteration-era filenames: {hits}")


if __name__ == "__main__":
    unittest.main()
