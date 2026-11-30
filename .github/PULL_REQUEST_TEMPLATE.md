<!--
Thank you for contributing to Apache Mahout!

Please read CONTRIBUTING.md before opening a pull request:
https://github.com/apache/mahout/blob/main/CONTRIBUTING.md

PR title convention: [MAHOUT-<issue number>][<Component>] <Short summary>

  The MAHOUT-<number> tag is the GitHub issue this PR resolves (the same number
  you would write after "Closes #"). The component tag is one of
  Qumat, QDP, Docs, Website, CI, Chore (or another short tag that fits). Examples:

  [MAHOUT-1566][QDP] Fix potential deadlock by closing IO channels before joining in stream_encode
  [MAHOUT-1438][Docs] Update QDP CUDA tensor dtype guidance for float32 angle and basis
  [MAHOUT-1414][QDP] Expose native cuda_available() and gate GPU tests on it

  Open an issue first if there is none yet, so every PR has a MAHOUT number.
  Trivial fixes with no issue may use [<Component>] alone, for example [Chore] Bump ruff.

Tip: open the PR as a draft if you want early feedback, and mark it ready for
review when it is complete. Two committer approvals are required to merge.
-->

## Why are these changes needed?

<!-- A short summary of the change and the problem it solves. Describe the "why", not only the "what". -->

## Related issues

<!-- Link the issue from the PR title and any others, for example: "Closes #1566", "Fixes #1234", or "Related to #1234". -->

## Type of change

- [ ] Bug fix
- [ ] New feature
- [ ] Refactoring / code cleanup
- [ ] Documentation / website
- [ ] Tests
- [ ] CI / build / dependencies
- [ ] Other (please describe)

## Breaking changes and documentation

- [ ] This PR contains **no** user-facing breaking changes (API, CLI, config, or file format). If it does, describe the migration path in the description.
- [ ] User-facing changes are documented (docs, website, docstrings, or changelog), or none are needed.

## AI assistance

<!--
Answer "Yes" or "No". If yes, briefly describe how AI was used (for example:
drafted the implementation, generated tests, reviewed the diff).

The author is responsible for every submitted change, including understanding
and verifying anything an AI tool produced.
-->

## Checks

- [ ] I ran `pre-commit run --all-files` (or `make pre-commit`) and it passes.
- [ ] I refreshed `uv.lock` with `uv lock` if I changed any `pyproject.toml`. CI rejects a stale lock.
- [ ] I made sure the tests are passing.
- Testing strategy
  - [ ] Unit tests (added or updated under `testing/`, or `cargo test` for QDP)
  - [ ] Manual tests (fill in the section below)
  - [ ] This PR is not tested :(

<!-- If you selected "Manual tests" above, fill in the section below. Otherwise you can remove it. -->

### Manual test instructions

<!--
Step-by-step instructions so reviewers can verify your changes.
Include any relevant command output, logs, or screenshots. For QDP changes,
mention the GPU and CUDA version you tested on.
-->

## Additional information

<!-- Optional: implementation details, API changes, usage examples, benchmarks, screenshots, follow-up work. -->
