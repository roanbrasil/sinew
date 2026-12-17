# Security policy

## Reporting a vulnerability

Please do not open a public issue. Use GitHub's private vulnerability reporting
("Report a vulnerability" in the Security tab of this repository). You will get a
reply within 7 days. Once a fix is released, the advisory is published with credit
unless you prefer otherwise.

## Scope

Of particular interest:

- path escapes or command execution beyond the configured policy in agent tools;
- authentication bypass in `sinew-scope`, `sinew-serve` or A2A servers;
- secrets (API keys) leaking into traces, logs or error messages;
- prompt-injection paths that bypass documented guardrails.

Only the latest released version receives security fixes.

## Repository checks

CodeQL is managed through GitHub's default setup. Check the Actions and Security tabs for
Rust, JavaScript/TypeScript and GitHub Actions results. The extended query suite runs outside
the checked-in workflows. Keep the scan enabled when updating branch rules.

Pin workflow actions to a full upstream commit SHA. Keep the intended release or channel
in a trailing comment and verify the upstream ref before accepting an update. For the
Rust toolchain action, check the toolchain selected by the pinned action as well as
the workspace MSRV. CI uses a read-only repository token. Publishing permissions are
scoped to release jobs.
Run `ruby .github/scripts/check-workflows.rb` at the repository root to check pins and explicit token permissions before submitting workflow changes.

Dependabot can open security update PRs. Review the dependency diff and wait for the same
checks as other PRs. Report sensitive findings privately using the channel above.
