# Working on SISAL-MLIR

- Read the root README for project scope, milestones, and proposed layout. A roadmap entry is a proposal. Implement the change requested in the current task.
- Keep durable design decisions in the relevant README section. Keep local implementation rationale beside the code. Skip session summaries, per-task plans, and placeholder directories.
- Check the SISAL reference for observable language behavior. Mark subset restrictions and project-specific choices explicitly. Preserve source locations, array bounds, and numerical semantics across lowering.
- Keep changes focused on one observable behavior. For a language change, exercise it through the compiler driver. For a lowering fix, add the smallest regression case that would catch the original defect.
- Use `feat/` for feature branches. Commit verified milestones with short, one-line messages and omit agent co-author trailers.
- Open pull requests and squash-merge reviewed changes through `gh` after CI passes. Use a short, one-line squash commit message.
- Build out of tree. When a build exists, keep the pinned LLVM revision and working build/test commands in the README. Report the checks you ran and any verification gaps.
- Support performance claims with a correctness check, a reproducible workload, and measurements under the README protocol. Keep generated IR, binaries, and raw benchmark runs in the build or results directory.
