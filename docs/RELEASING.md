# Releasing GGUF

This runbook covers releases of the `gguf-rs-lib` crate from this repository.
The `gguf-cli` workspace package is not published, and the unrelated crates.io
package named `gguf` is not owned by this project.

## Release contract

- `Cargo.toml` is the source of truth for the library version.
- `gguf-cli/Cargo.toml` must carry the same version for workspace consistency.
- Primary release verification uses the Rust version pinned in
  `rust-toolchain.toml` and `release.yml`, and CI separately enforces the
  declared Rust 1.87 minimum.
- Release tags are annotated or signed and use exactly `v<package-version>`.
- Only `gguf-rs-lib` is published to crates.io. `gguf-cli` stays
  `publish = false`; its prebuilt archives are attached to the GitHub release.
- Release assets (the `gguf-cli` archives, their SHA-256 files, and CycloneDX
  SBOMs for both packages) are attached only after the registry publication
  succeeds or the version is confirmed to be on crates.io already.
- `release.yml` never changes a manifest, commits to `main`, or creates a tag.
  `auto-release.yml` proposes version commits by pull request. It creates the
  release tag after the bump merges and passes CI and Security on `main`. A
  maintainer can also prepare a release pull request and create the tag.
- GitHub release notes come from `CHANGELOG.md`: the `## [<version>]` section,
  or the `## [Unreleased]` section of the tagged commit when the changelog does
  not name the version yet, followed by GitHub's pull-request list since the
  previous tag. `scripts/release_notes.py` builds them.
- crates.io versions are immutable. A defective version can only be yanked and
  superseded.

## Required repository and registry access

`gguf-rs-lib` uses crates.io trusted publishing. Its crates.io trusted
publisher is the `ThreatFlux/gguf` repository, the `release.yml` workflow, and
the `crates-io` environment, so the workflow file name and the environment name
must not change. The publish job requests a GitHub OIDC token (`id-token:
write`), exchanges it with `rust-lang/crates-io-auth-action` for a short-lived
crates.io token that is revoked when the job ends, and reads no registry secret.
Do not add a `CARGO_REGISTRY_TOKEN` secret back to the workflow.

Keep the GitHub environment named `crates-io`. Restricting its deployments to
`v*` tags, or requiring a reviewer, adds a second gate in front of every
publication.

Protect `v*` tags with a repository ruleset. Ordinary writers must not be able
to create, move, or delete release tags. Configure the release maintainer or
approved automation as the narrow bypass needed to create a new tag.

Protect `main` with required pull requests, review, and the stable CI and
security checks. Require release proposal branches to be up to date before
merging. If `main` moves, let the automation App refresh its version proposal
from the new base before reviewing it. Set the default workflow token permission to
read-only and prevent GitHub Actions from approving pull requests; individual
jobs in this repository declare the narrower write permissions they need.

On crates.io, ensure `gguf-rs-lib` has at least two accountable owners or an
appropriate organization team, and review the trusted-publisher configuration
on personnel or ownership changes.

## Automatic releases

`auto-release.yml` runs after `CI` and `Security` complete for a push to `main`
and releases only if both succeeded.
It calls the ThreatFlux reusable auto-release workflow, which reads the
Conventional Commit subjects since the last tag: `feat:` and `fix:` (or a
breaking change) cut a release, while `ci:`, `build:`, `chore:`, `docs:` and
`test:` do not. The `threatflux-automation` GitHub App opens or refreshes a
version-bump pull request from `automation/release`. The pull request must pass
the usual checks and owner review before it can merge. After `CI` and `Security`
pass on the exact merge commit on `main`, the App creates the annotated
`v<version>` tag and GitHub release. The automatic workflow verifies that the
merge preserves the proposal tree and its tested base. It tags that commit also
if a later commit has reached `main` by then. If `CI` or `Security` fails on the
merge commit, the run names the version and fails, or only warns if both also
started for a newer commit. No later commit is tagged with that version. Rerun
the failed check if the failure was temporary. The tag push starts
`release.yml`.
The reusable workflow's notes list only `feat:`, `fix:` and breaking commits.
`release.yml` replaces them with the changelog-based notes described above.
For release writes, configure both `TF_AUTOMATION_APP_ID` and
`TF_AUTOMATION_APP_PRIVATE_KEY` for the App installation. If either is missing,
restore the configuration and rerun the failed release workflow.

Rehearse the next automatic release without writing anything:

```bash
gh workflow run auto-release.yml --ref main --field dry_run=true
```

Add user-visible changes to the `## [Unreleased]` section of `CHANGELOG.md` in
the pull request that makes them. The version-bump pull request moves them into
a dated `## [<version>]` section, or lists the commits there when the section is
empty. It also shows `gguf-cli --version` before and after the bump.

To release changes that carry only `ci:`,
`build:`, `chore:`, `docs:` or `test:` subjects, such as dependency updates,
request a patch release proposal explicitly:

```bash
gh workflow run auto-release.yml --ref main --field version_bump=patch
```

## Prepare a release

1. Choose the version from the public API, file-format behavior, and serialized
   compatibility—not only commit labels.
2. Update `CHANGELOG.md` with the release date, user-visible changes, migration
   notes, and comparison link.
3. Set the same version in both workspace manifests and refresh the tracked
   `Cargo.lock`.
4. Confirm the README, crate metadata, repository URLs, and examples describe
   the package as `gguf-rs-lib` and do not suggest installing the unrelated
   `gguf` crate.
5. Run the release checks from the repository root:

   ```bash
   cargo fmt --all -- --check
   cargo clippy --locked --workspace --all-targets --all-features -- -D warnings
   cargo test --locked --workspace --all-features
   cargo test --locked -p gguf-rs-lib --doc --all-features
   RUSTDOCFLAGS="-D warnings" cargo doc --locked --workspace --all-features --no-deps
   python3 scripts/check_docs.py
   bash scripts/check_package.sh
   cargo deny check
   cargo audit --deny warnings
   cargo package --locked -p gguf-rs-lib --list
   cargo package --locked -p gguf-rs-lib
   cargo publish --locked -p gguf-rs-lib --dry-run
   ```

6. Inspect the package list for credentials, local paths, generated reports,
   fixtures, large model files, and other unintended content.
7. Merge the release-preparation pull request to `main` only after required CI
   and review succeed.

## Create the release

Set the unprefixed version first. Every command in this section uses it, on
both the automatic and the manual path:

```bash
VERSION=x.y.z
```

After the release-preparation pull request merges and the automatic release
workflow finishes, check for the tag with
`git ls-remote --tags origin "refs/tags/v$VERSION"`. If the tag exists, follow
its release workflow. If the lookup succeeds with no matching tag, create one
annotated or signed tag at the verified release commit. First confirm the
version accounts for all changes since the previous tag and the release commit
passed CI and Security. Set `RELEASE_SHA` to its full SHA even if `main` has
advanced since the release checks passed:

```bash
git switch main
git pull --ff-only
git tag -s "v$VERSION" -m "Release v$VERSION" "$RELEASE_SHA"
git push origin "v$VERSION"
```

If signed tags are not part of the project's established key-management
process, use `git tag -a` rather than inventing an unverifiable signing
identity.

The tag push starts `.github/workflows/release.yml`, which:

1. requires the tag, requested version, library version, and CLI version to
   agree;
2. requires an annotated tag whose commit is reachable from `origin/main`;
3. tests the workspace and verifies the exact `gguf-rs-lib` package;
4. builds and runs `gguf-cli` for Linux (x86_64 glibc and musl, arm64), macOS
   (arm64, x86_64), and Windows (x86_64), and generates CycloneDX SBOMs;
5. runs in the `crates-io` environment, rechecks that the remote tag object has
   not changed, and publishes only `gguf-rs-lib` through trusted publishing.
   If the version is already on crates.io, it skips the upload only when the
   registry checksum matches the crate this tag packages, and fails otherwise;
6. rechecks the tag again, creates the GitHub release if the tag has none yet,
   writes the changelog-based release notes and the `GGUF v<version>` title,
   and attaches the archives, checksums, and SBOMs. A re-run keeps every asset
   that is already attached and uploads only the missing ones, and keeps notes
   this job already wrote (they end with a `gguf-release-notes` marker
   comment), including any manual edits made to them since.

Use one trigger per release. A normal human-pushed tag starts the workflow; do
not dispatch a duplicate run. If GitHub did not create a tag-triggered run,
first confirm that no release run is active and that the version is still
unpublished. Only then dispatch the workflow at the tag with the unprefixed
version input:

```bash
gh workflow run release.yml --ref "v$VERSION" --field version="$VERSION"
```

A dispatch on a branch performs verification only. Publish and GitHub-release
jobs are tag-gated.

Rehearse the whole pipeline on any ref with `dry_run`. A dry run builds every
target, generates the SBOMs, and runs `cargo publish --dry-run`, but it never
enters the `crates-io` environment, publishes, or changes a tag or release. It
warns instead of failing when the requested version differs from the
manifests. Set the version in the same shell, because a rehearsal can run on its
own:

```bash
VERSION=x.y.z
gh workflow run release.yml --ref main --field version="$VERSION" --field dry_run=true
```

## Version history notes

The repository contains an annotated public `v0.2.6` tag from the retired
auto-version workflow; a GitHub release record was later attached to it, but no
`0.2.6` crate exists. That version is burned: do not move, delete, or reuse the
tag, and do not publish a crate under it. `0.3.0` was a minor-version increase
because correcting public `#[repr(u32)]` tensor-type discriminants is a breaking
change.

`0.3.1` was the first release with prebuilt `gguf-cli` archives and SBOMs. Its
Windows `.sha256` file ends in CRLF and fails `sha256sum -c`; later releases use
LF.

## After publication

1. Confirm crates.io shows the expected owner, version, checksum, license,
   repository, README, and features for `gguf-rs-lib`.
2. Confirm docs.rs successfully built the same version and renders the public
   API.
3. Verify the GitHub release points to the immutable tag and contains accurate
   notes, and that every archive matches its `.sha256` file.
4. Test the published dependency from a clean project using the documented
   feature combinations.
5. Announce only behavior present in the published source.
6. If the release notes came from the `[Unreleased]` section, open a
   `docs(changelog):` pull request that renames that section to
   `## [<version>] - <date>`, starts a new empty `## [Unreleased]` section, and
   updates the comparison links, so the next release does not repeat the
   entries.

## Failure and recovery

### Verification fails before publication

Fix the source in a new commit. If the failed tag is already public, do not move
it; bump the version and create a new tag after the fix is merged.

### crates.io publication fails

Release assets are not attached because that job depends on the publish job.
Check crates.io, fix the cause (for example the trusted-publisher
configuration), and re-run the failed jobs. The publish job skips a version
that is already on crates.io with the same checksum, so a re-run never tries to
upload different source under the same version; a checksum mismatch stops the
release before any asset is attached.

### Release notes are missing or wrong

`release.yml` writes the notes only while it publishes a tag, and a re-run or a
dispatch at an existing tag runs that tag's version of the workflow. To repair
the notes of a published release, build them from the current `main` with the
same script and edit the release in place; the tag, assets, and crate are not
touched:

```bash
VERSION=x.y.z
PREVIOUS=x.y.z
gh api --method POST repos/ThreatFlux/gguf/releases/generate-notes \
  -f tag_name="v${VERSION}" -f previous_tag_name="v${PREVIOUS}" --jq .body > generated.md
python3 scripts/release_notes.py --version "$VERSION" --generated generated.md > notes.md
gh release edit "v${VERSION}" --repo ThreatFlux/gguf --title "GGUF v${VERSION}" --notes-file notes.md
```

Set `PREVIOUS` to the version of the release's actual previous tag.

### The published crate is defective

Assess whether users need an advisory or workaround, yank the affected version
when continued selection is harmful, and publish a corrected patch release.
Keep the original tag and release record immutable so the shipped source stays
auditable.
