"""Check built wheels without installing them.

    python tools/check_wheels.py DIRECTORY                      each wheel by itself
    python tools/check_wheels.py DIRECTORY --release VERSION    and that a release is complete

For each wheel: it holds what it must and nothing else, and the licence of every library of
another project that is in it. A plug-in requires the matching core package and CuPy. On
Linux a wheel needs only the libraries that are expected. The CPU code for x86-64 must not
contain AVX instructions, since the wheels have to run on every processor of the baseline
x86-64-v2 (GBT_MARCH=portable in CMakeLists.txt).

Uses the standard library, and readelf and objdump for Linux wheels.
"""

import argparse
import pathlib
import re
import subprocess
import sys
import tempfile
import zipfile
from email.parser import Parser

PYTHONS = ("cp312", "cp313", "cp314")
CPU_PLATFORMS = (
    r"manylinux_\d+_\d+_x86_64",
    r"manylinux_\d+_\d+_aarch64",
    r"macosx_\d+_\d+_arm64",
)
CUDA_PLATFORMS = (r"manylinux_\d+_\d+_x86_64",)
CUDA_FLAVORS = ("cuda12x", "cuda13x")

# Read by the native builds of lisaanalysistools, BBHx and GBGPU
BUILD_FILES = {
    f"gpubackendtools/cutils/{name}"
    for name in (
        "GPUBackendToolsConfig.cmake",
        "Interpolate.cu",
        "Interpolate.hh",
        "InterpolateDevice.hh",
        "cmake_functions.cmake",
        "cuda_complex.hpp",
        "gbt_binding.hpp",
        "gbt_global.h",
    )
}

# Libraries of other projects that a wheel holds, by their names in LICENSES_bundled*.txt.
# auditwheel and delocate put the shared ones into .libs and .dylibs.
SHARED = {
    "LAPACK": r"lib(lapacke?|blas)\b",
    "GCC runtime library": r"lib(gfortran|gcc_s)\b",
    "libquadmath": r"libquadmath\b",
}
# Linked into the module: found by a name that is in its code
STATIC = {"LAPACK": b"LAPACKE_", "nanobind": b"nanobind", "robin-map": b"nanobind"}

SYSTEM_LIBRARIES = re.compile(
    r"(libc|libm|libdl|librt|libpthread|libgcc_s|libstdc\+\+|ld-linux.*)\.so\.\d+$"
)
# cuSPARSE has the major version 12 in CUDA 12 and in CUDA 13
CUDA_LIBRARIES = {
    "cuda12x": {"libcudart.so.12", "libcublas.so.12", "libcublasLt.so.12"}
    | {"libnvJitLink.so.12", "libcusparse.so.12"},
    "cuda13x": {"libcudart.so.13", "libcublas.so.13", "libcublasLt.so.13"}
    | {"libnvJitLink.so.13", "libcusparse.so.12"},
}
# A line of objdump: address, bytes, instruction. All AVX instructions begin with "v".
AVX = re.compile(r"^\s*[0-9a-f]+:\s+(?:[0-9a-f]{2} )+\s*(?:\{\w+\} )?(v[a-z0-9]+)", re.MULTILINE)
NOT_AVX = {"verr", "verw", "vmcall", "vmlaunch", "vmresume", "vmxoff"}


def run(*command):
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout


def check_wheel(path):
    """Return the list of what is wrong with one wheel."""
    problems = []
    name, version, python, _, platforms = path.name.removesuffix(".whl").split("-")
    flavor = name.removeprefix("gpubackendtools").lstrip("_")  # "" for the core package
    backend = f"gbt_backend_{flavor or 'cpu'}"

    with zipfile.ZipFile(path) as wheel, tempfile.TemporaryDirectory() as directory:
        files = {f for f in wheel.namelist() if not f.endswith("/")}

        modules = [f for f in files if re.match(rf"{backend}/interp\.cpython-.*\.so$", f)]
        if len(modules) != 1:
            problems.append(f"expected one compiled module in {backend}/, found {modules}")
        if not flavor:
            problems += [f"{f} is missing" for f in sorted(BUILD_FILES - files)]

        allowed = {backend, f"gpubackendtools_{backend.removeprefix('gbt_')}"}
        allowed.add(f"{name}-{version}.dist-info")
        if not flavor:
            allowed |= {"gpubackendtools", "gpubackendtools.libs"}
        others = sorted({f.split("/")[0] for f in files} - allowed)
        if others:
            problems.append(f"unexpected in the top directory: {others}")
        problems += check_licences(wheel, files, modules, f"{name}-{version}.dist-info")

        metadata = wheel.read(f"{name}-{version}.dist-info/METADATA").decode()
        requires = Parser().parsestr(metadata).get_all("Requires-Dist", [])
        if flavor:
            for needed in (f"gpubackendtools=={version}", f"cupy-{flavor}"):
                if needed not in requires:
                    problems.append(f"does not require {needed}")
        elif any("cupy" in r for r in requires):
            problems.append("the core package must not require CuPy")

        if "linux" in platforms:
            for module in modules:
                file = wheel.extract(module, directory)
                problems += check_linux_module(file, flavor, platforms)
    return problems


def check_licences(wheel, files, modules, info):
    """Every library of another project needs its licence in the wheel."""
    texts = [wheel.read(f).decode() for f in files if f.startswith(f"{info}/licenses/LICENSES_bundled")]
    licensed = set(re.findall(r"^Name: (.+)$", "\n".join(texts), re.MULTILINE))
    held = {name for name, mark in STATIC.items() for m in modules if mark in wheel.read(m)}
    for file in files:
        folder, _, library = file.rpartition("/")
        if folder.endswith((".libs", ".dylibs")):
            names = [name for name, pattern in SHARED.items() if re.match(pattern, library)]
            held |= set(names or [library])
    return [f"holds {name}, but not its licence" for name in sorted(held - licensed)]


def check_linux_module(file, flavor, platforms):
    """Libraries that a module needs, and the instructions that it uses."""
    problems = []
    needed = set(re.findall(r"\(NEEDED\).*\[(.*)\]", run("readelf", "-dW", file)))
    needed = {lib for lib in needed if not SYSTEM_LIBRARIES.match(lib)}
    if flavor:
        unexpected = needed - CUDA_LIBRARIES[flavor]
    else:  # auditwheel ships the Fortran library in gpubackendtools.libs
        unexpected = {lib for lib in needed if not lib.startswith(("libgfortran", "libquadmath"))}
    if unexpected:
        problems.append(f"needs unexpected libraries: {sorted(unexpected)}")

    if not flavor and "x86_64" in platforms:
        code = run("objdump", "-d", file)
        found = set(AVX.findall(code)) - NOT_AVX
        if found:
            problems.append(f"contains AVX instructions: {sorted(found)[:10]}")
        elif "ret" not in code:
            problems.append("objdump showed no code, so its instructions are not checked")
    return problems


def check_release(directory, version):
    """Return the files that a release lacks, and those that do not belong to it."""
    expected = [("gpubackendtools", p, s) for p in PYTHONS for s in CPU_PLATFORMS]
    expected += [
        (f"gpubackendtools_{flavor}", p, s)
        for flavor in CUDA_FLAVORS
        for p in PYTHONS
        for s in CUDA_PLATFORMS
    ]
    remaining = sorted(f.name for f in directory.iterdir())
    problems = []
    for name, python, platform in expected:
        # A Linux wheel can carry several platform tags, joined by dots
        pattern = rf"{name}-{re.escape(version)}-{python}-{python}-{platform}(\.{platform})*\.whl"
        found = [f for f in remaining if re.fullmatch(pattern, f)]
        if len(found) == 1:
            remaining.remove(found[0])
        else:
            problems.append(f"expected one {name} {version} {python} {platform}, found {found}")
    sdist = f"gpubackendtools-{version}.tar.gz"
    if sdist in remaining:
        remaining.remove(sdist)
    else:
        problems.append(f"{sdist} is missing")
    if remaining:
        problems.append(f"these files do not belong to the release: {remaining}")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("directory", type=pathlib.Path)
    parser.add_argument("--release", metavar="VERSION")
    arguments = parser.parse_args()

    wheels = sorted(arguments.directory.glob("*.whl"))
    if not wheels:
        sys.exit(f"no wheels in {arguments.directory}")
    failed = False
    for wheel in wheels:
        problems = check_wheel(wheel)
        failed |= bool(problems)
        print(f"{'FAILED' if problems else 'ok':6}  {wheel.stat().st_size / 1e6:6.2f} MB  {wheel.name}")
        for problem in problems:
            print(f"        {problem}")
    if arguments.release:
        problems = check_release(arguments.directory, arguments.release)
        failed |= bool(problems)
        print("\n".join(problems) or f"release {arguments.release} is complete")
    sys.exit(failed)


if __name__ == "__main__":
    main()
