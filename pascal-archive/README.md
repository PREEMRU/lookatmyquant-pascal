# Qwen4 Pascal archive

The fork is at the repository root. Start with [PROGRESS.md](../PROGRESS.md) and [the coding benchmark](outputs/bench/REPORT.md). The last run used the local Qwen4 5.3–13.5 GB checkpoint with stock routing and BF16 KV on a GTX 1070. The final in-progress profiling changes were archived without a new performance qualification.

The helper scripts originally ran alongside the repository. To reconstruct that layout, clone into work/lookatmyquant, copy the contents of pascal-archive/work to work and pascal-archive/outputs to outputs next to work. Review machine-specific paths before running. The optional user launcher expects LAMQ_REPO set to the absolute checkout path and the desktop template needs @HOME@ replaced with the home directory. The root qwen-web script runs directly with the original project environment.

Model files, virtual environments, compiled extensions, caches, large performance traces and third-party answer archives are excluded. The benchmark fetch scripts retrieve external answers from their pinned repositories. Original HumanEval data is included under LICENSE-human-eval.
