# Making a release

A release is a git tag. Pushing the tag `vX.Y.Z` builds all files, tests them, and waits for the
owner's approval before anything reaches PyPI. The workflow is `.github/workflows/publish.yml`.

No file holds the version: it is read from the tag. Beta versions look like `v0.2.0b1`, without a
hyphen. A tag that differs from the package version stops the workflow at once.

| Project on PyPI | Files |
|---|---|
| `gpubackendtools` | wheels for Python 3.12 to 3.14 on Linux x86-64, Linux arm64 and macOS arm64 (15 or later); the source distribution |
| `gpubackendtools-cuda12x`, `gpubackendtools-cuda13x` | wheels for Python 3.12 to 3.14 on Linux x86-64; each requires exactly the same version of `gpubackendtools`, and CuPy |

## Steps

1. **Try the build.** On GitHub: Actions, "Build and publish wheels", "Run workflow", on the branch
   to be released. This never publishes, and its files carry a version ending in `.post1.dev<run>`.
2. **Test on a GPU,** which GitHub's machines do not have. Download `dist-cpu-Linux-x86_64` and the
   CUDA files from the run, install the two wheels that fit, and run in a checkout:
   `python tools/smoke_cuda.py cuda12x` and `python -m unittest discover -s tests -t .`
3. **Push the tag** from an up-to-date `main`:
   `git tag -a v0.2.0b1 -m "gpubackendtools 0.2.0b1"`, then `git push origin v0.2.0b1`.
4. **Approve.** When the job "All files of a release" is green, the job "Publish on PyPI" waits in
   the run: "Review deployments", `pypiconf`. **A version on PyPI can be withdrawn, never replaced.**
5. **Check** in a new environment: `pip install gpubackendtools==0.2.0b1`, then
   `python tools/smoke_cpu.py`.
6. **Write the release page:** `gh release create v0.2.0b1 --verify-tag --prerelease --generate-notes`.
   This also publishes the documentation, after an approval of its own.
7. **Merge `main` back into `spline`,** so that versions there count from the new tag. `install.sh` of
   lisa-analysis-tools builds this branch. Until it has the tag, the version is 0.1.1, which the other
   packages refuse as soon as they ask for 0.2.0b1.

`gpubackendtools` comes first; lisaanalysistools, BBHx, GBGPU and Eryn are built against it.

## Setup at PyPI, once

Publishing uses PyPI's trusted publishing: PyPI knows this workflow, and there is no password. Until
that is set up, the last job fails with "Trusted publishing exchange failure" and uploads nothing.
The four values are the same for all three projects:

> owner `lisa-analysis-tools`, repository `GPUBackendTools`, workflow `publish.yml`, environment `pypiconf`

1. `gpubackendtools` exists: on its page choose Manage, Publishing, and add a GitHub publisher.
2. `gpubackendtools-cuda12x` does not exist yet: in the account settings choose Publishing, and add a
   *pending* publisher with this project name. PyPI creates the project at the first upload.
3. `gpubackendtools-cuda13x`: the same, but **only after the first upload.** PyPI accepts one pending
   publisher at a time for the same four values.

So the first release takes two rounds. Set up 1 and 2, and approve. The job uploads the first two
projects and stops at the third ("Non-user identities cannot create new projects"). Set up 3, choose
"Re-run failed jobs", and approve again: PyPI skips the files that it has and takes the others. Later
releases need one approval.

Afterwards delete `TWINE_PASSWORD`, `TWINE_USERNAME` and `TWINE_REPOSITORY` from the environment
`pypiconf` on GitHub, and the token at PyPI. The environment must keep its required reviewer. It
should allow tags `v*.*.*` only.

## When a job fails

If it is any job but the last, nothing has been published. Correct the cause, delete the tag
(`git push --delete origin v0.2.0b1`, `git tag -d v0.2.0b1`) and push it again on the new commit. Once
a file has reached PyPI, keep the tag: repeat the last job, or use the next version if the code has to
change.
