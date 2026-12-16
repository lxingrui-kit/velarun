#!/usr/bin/env python3
"""Project scaffolding CLI (`vr-init`) for bootstrapping velarun projects."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from velarun.host.scripts import SCRIPT_NAMES, export_scripts


_PIPELINE_TEMPLATE = r'''#!/usr/bin/env python3
"""Example velarun project entrypoint."""
from __future__ import annotations

import argparse
import os
import sys

from velarun import (
    ArtifactSpec,
    DefaultTaskPlugin,
    DualTrackSync,
    FeishuNotifier,
    Job,
    Manifest,
    Pipeline,
    PipelineContext,
    ReadyRegistry,
    SchedOptions,
    Scheduler,
    Stage,
    SyncConfig,
)


def stage_prepare(ctx: PipelineContext) -> None:
    os.makedirs(ctx.path("artifacts"), exist_ok=True)
    os.makedirs(ctx.path("results"), exist_ok=True)


def stage_run(ctx: PipelineContext) -> None:
    manifest = Manifest(
        [
            Job(
                name="demo_cpu",
                vram_gb=0.0,
                cmd="python3 -c \"import pathlib; pathlib.Path('results/demo.ok').write_text('ok\\n')\"",
                cpu=True,
                done=["results/demo.ok"],
            ),
        ]
    )
    sched = Scheduler(
        workdir=ctx.workdir,
        state_dir=ctx.state_dir,
        plugin=DefaultTaskPlugin(),
        notifier=ctx.notifier,
    )
    res = sched.run(manifest, SchedOptions(run_id=ctx.run_id))
    if res.rc != 0:
        raise RuntimeError(f"Scheduler exited with rc={res.rc}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run __PROJECT__ pipeline.")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--from-stage", default=None)
    args = ap.parse_args(argv)

    workdir = os.getcwd()
    notifier = FeishuNotifier(project_name="__PROJECT__")
    pipe = Pipeline(
        [
            Stage(name="prepare", fn=stage_prepare),
            Stage(name="run", fn=stage_run, deps=("prepare",)),
        ],
        name="__PROJECT__",
        workdir=workdir,
        notifier=notifier,
    )
    only = [x.strip() for x in args.only.split(",") if x.strip()] or None
    pipe.run(only=only, from_stage=args.from_stage, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
'''


def init_project(
    target_dir: str | os.PathLike[str],
    *,
    project_name: str | None = None,
    git_repo: str | None = None,
    namespace: str | None = None,
    overwrite: bool = False,
) -> dict[str, list[Path]]:
    """Scaffold launcher scripts, env template, and starter `pipeline.py` in `target_dir`."""
    root = Path(target_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    proj = project_name or root.name or "my-project"
    ns = (namespace or proj).strip().strip("/")

    runners_dir = root / "runner"
    written_scripts = export_scripts(runners_dir, overwrite=overwrite)
    # Keep top-level run.sh / colab_launch.ipynb accessible if desired
    created: list[Path] = list(written_scripts)

    pipe_file = root / "pipeline.py"
    if overwrite or not pipe_file.exists():
        pipe_file.write_text(_PIPELINE_TEMPLATE.replace("__PROJECT__", proj), encoding="utf-8")
        try:
            os.chmod(pipe_file, 0o755)
        except OSError:
            pass
        created.append(pipe_file)

    env_file = root / ".velarun.env.example"
    if overwrite or not env_file.exists():
        lines = [
            f"VR_PROJECT_NAME={proj}",
            f"VR_NAMESPACE={ns}",
            f"VR_GIT_REPO={git_repo or ''}",
            "VR_ENTRY=pipeline.py",
            "VR_STORE_DIR=",
            "FEISHU_WEBHOOK=",
            "FEISHU_SECRET=",
        ]
        env_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
        created.append(env_file)

    return {"created": created}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Scaffold velarun scripts and starter pipeline into a project directory."
    )
    ap.add_argument("dir", nargs="?", default=".", help="Target project directory (default: .)")
    ap.add_argument("--project", default=None, help="Project name for logs & Feishu notifications")
    ap.add_argument("--namespace", default=None, help="Storage sync namespace")
    ap.add_argument("--git-repo", default="", help="Git remote URL for dual-track sync")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing scaffold files")
    ap.add_argument(
        "--list-templates",
        action="store_true",
        help="List bundled launcher templates and exit",
    )
    args = ap.parse_args(argv)

    if args.list_templates:
        for name in SCRIPT_NAMES:
            print(name)
        return 0

    res = init_project(
        args.dir,
        project_name=args.project,
        git_repo=args.git_repo,
        namespace=args.namespace,
        overwrite=args.overwrite,
    )
    print(f"[vr-init] Scaffolded {len(res['created'])} file(s) in {Path(args.dir).resolve()}:")
    for p in res["created"]:
        print(f"  - {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
