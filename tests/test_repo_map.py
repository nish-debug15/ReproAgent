"""Phase 3 unit tests for static repo_map (local fixtures, no network)."""

from __future__ import annotations

from pathlib import Path

from reproagent.ingest.repo_map import map_local_repo


def test_repo_map_extracts_static_facts_and_never_executes(tmp_path: Path) -> None:
    sentinel = tmp_path / "EXECUTED"
    (tmp_path / "train.py").write_text(
        f"""
import argparse
import torch

Path_val = "/data/imagenet/train"
model = torch.load("ckpt/resnet34.pth")
model = model.cuda()
open({str(sentinel)!r}, "w").write("BAD")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, default="ImageNet", required=True)
    p.add_argument("--ratio", type=float, default=0.3)
""",
        encoding="utf-8",
    )
    (tmp_path / "broken_py2.py").write_text("print 'hello py2'\n", encoding="utf-8")
    (tmp_path / "run.sh").write_text(
        "#!/bin/bash\npython train.py --dataset ImageNet --bogus-flag 1\n",
        encoding="utf-8",
    )
    (tmp_path / "README.md").write_text(
        """# Demo
```bash
python train.py --dataset ImageNet --ratio 0.3
python missing_eval.py --foo bar
```
""",
        encoding="utf-8",
    )
    (tmp_path / "requirements.txt").write_text(
        "# python==3.8.10\ntorch==1.12.1\ntorchvision==0.13.1\n",
        encoding="utf-8",
    )

    rm = map_local_repo(tmp_path, repo_url="https://example.com/demo", commit_sha="deadbeef")
    assert not sentinel.exists(), "repo_map must never execute repo code"
    assert rm.commit_sha == "deadbeef"

    # Entry points include train.py and run.sh
    ep_files = {e.file for e in rm.entry_points}
    assert "train.py" in ep_files
    assert "run.sh" in ep_files

    # Argparse flags extracted via AST
    flag_names = {f.name for f in rm.argparse_flags if f.script == "train.py"}
    assert flag_names == {"--dataset", "--ratio"}
    ds_flag = next(f for f in rm.argparse_flags if f.name == "--dataset")
    assert ds_flag.required is True
    assert ds_flag.flag_type == "str"

    # Syntax error file warned and listed
    syn_warns = [w for w in rm.warnings if w.code == "python_ast_syntax_error"]
    assert len(syn_warns) == 1
    assert "broken_py2.py" in (syn_warns[0].location or "")

    # README + .sh commands checked
    assert any(c.file == "README.md" and c.referenced_script == "missing_eval.py" and c.missing_file for c in rm.readme_commands)
    assert any(c.file == "run.sh" and c.referenced_script == "train.py" and "--bogus-flag" in c.unknown_flags for c in rm.readme_commands)
    assert any(c.file == "README.md" and c.referenced_script == "train.py" and not c.missing_file and not c.unknown_flags for c in rm.readme_commands)

    # Dependencies, checkpoints, datasets, hardcoded paths, CUDA
    assert any(d.value == "torch==1.12.1" for d in rm.dependencies)
    assert any("resnet34.pth" in c.value for c in rm.checkpoint_requirements)
    assert any("ImageNet" in d.value for d in rm.dataset_requirements)
    assert any("/data/imagenet/train" in p.value for p in rm.hardcoded_paths)
    assert any(".cuda(" in c.value for c in rm.cuda_assumptions)
