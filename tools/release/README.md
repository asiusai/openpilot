# Source builds

Asius openpilot installs source and builds it on the device. It does not publish precompiled openpilot branches.
The launcher always runs `build.py`. A `prebuilt` marker cannot bypass build or dirty-source checks.

On Asius hardware, a successful build can record the clean Git commit, build environment, dependencies, and output metadata.
An unchanged checkout can then validate that record before starting the manager.
Local changes, another commit, changed dependencies, missing outputs, or an invalid record run SCons again.
Failed builds do not create a successful-build record.

Submodules use shallow history and remain fixed to the commits recorded by the parent repository.
Installers, dependency setup, and updates request depth one. An update fetches a missing pinned commit directly.
Existing repositories keep their downloaded objects. For history-based development, run `git -C <submodule> fetch --unshallow` when needed.

`build_stripped.sh` remains a source-packaging test utility. `pack.sh` builds the separate AGNOS setup, reset, and OS updater tools.
