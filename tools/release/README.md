# openpilot releases

## Asius v0 build artifact

Promote reviewed source with `git push origin master:release` to run the `Asius v0 prebuilt` GitHub Actions workflow.
Manual runs also require `release`. Keep `release` as source code; CI never rewrites it.
It uses a VamOS ARM64 runner with the `asius-v0-prebuilt` label and a working Adreno GPU.
Use a dedicated bench runner. The job builds in a temporary directory and preserves `/data/openpilot`.
It includes Chestnut models, compiled local GPU models, flattened submodules, and one Git commit.
The artifact uses the normal development Panda firmware. It does not install software.
After the build, a GitHub-hosted job publishes the snapshot to `asiusai/openpilot:release-ci`.
That branch contains Asius v0 binaries. Keep source development on `master`.
Each successful publish replaces the previous generated snapshot. The push checks that the branch has not changed concurrently.
Actions also keeps the archive, checksum, and build report for 14 days.
Remove the old `master-ci` branch after the first successful `release-ci` build and installation check.
The build report records source, OS, dependency lock, model hashes, and sizes.
Native compilation and model checks do not replace full device and Chestnut validation.

```
## release checklist

### Go to staging
- [ ] make a GitHub issue to track release with this checklist
- [ ] create release master branch
  - [ ] create a branch from upstream master named `zerotentwo` for release `v0.10.2`
  - [ ] revert risky commits (double check with autonomy team)
  - [ ] update `RELEASES.md` and rebuild `updater` with `tools/release/pack.sh` if needed
  - [ ] push the new branch and confirm CI passes
- [ ] push to staging:
  - [ ] make sure you are on the newly created release master branch (`zerotentwo`)
  - [ ] run `BRANCH=devel-staging tools/release/build_stripped.sh`. alfred will then automatically build staging on device, run `test_onroad` and update the staging branch
- [ ] bump version on master: `openpilot/common/version.h` and `RELEASES.md`
- [ ] post on Discord, tag `@release crew`

### Testing
Test on both comma 3X and comma four.

- [ ] updates
  - [ ] recent releases -> new release (AGNOS update and `initData.dirty == False`)
  - [ ] new release -> recent releases
  - [ ] `master` / `nightly-dev` -> new release (dev params cleared, panda reflashed)
  - [ ] interrupted download / flaky network recovery
- [ ] install
  - [ ] fresh install with `openpilot-test.comma.ai` (current and previous AGNOS, updater UI and keyboard)
  - [ ] drive on fresh install
  - [ ] uninstall / factory reset -> Wi-Fi in setup -> reinstall
- [ ] UI
  - [ ] update states, text, release notes, onboarding, and Target Branch / alpha toggles hidden
  - [ ] offroad settings (review training guide, terms, network, reset)
  - [ ] onroad UI, alerts, and driver camera preview
  - [ ] UI diff against previous release (`openpilot/selfdrive/ui/tests/diff/`) and translations
- [ ] build
  - [ ] `release-mici-staging` and `release-tizi-staging` match with models for both devices
  - [ ] release panda firmware (not `DEBUG`) flashes and matches signature
  - [ ] no submodules and no LFS files
  - [ ] `version.h`, `RELEASES.md`, and `initData.gitSrcCommit` match the release
  - [ ] log compatibility: new routes open in `LogReader` / comma connect, old routes still parse
- [ ] hardware
  - [ ] [AGNOS release checklist](https://github.com/commaai/agnos-builder/blob/master/TESTING.md) passes on staging
  - [ ] `RELEASE=1 test_onroad.py` and non-debug device tests pass on staging
  - [ ] all managed processes stay up onroad
  - [ ] fan, auto-brightness, display sleep/wake, and IR LED
  - [ ] ignition cycle, offroad sleep, low-voltage shutdown, thermal, memory (long drive), and idle power
  - [ ] Wi-Fi, hotspot, eSIM, SSH, and metered uploads
- [ ] drive
  - [ ] staging route (from comma connect or a test drive): cold boot to onroad, engage, override, calibration, DM, sound, valid GPS, cellular
  - [ ] comma connect: pairing, upload, dashcam clips, live camera
  - [ ] check crashlogs, MTBF, routes, and car coverage
  - [ ] test new features and risky changes since previous release

### Go to release
- [ ] publish the blog post
- [ ] push staging to `release-mici` and `release-tizi`
- [ ] tag the release on the release master branch commit (`git_src_commit`): `git tag v0.X.X <commit-hash> && git push origin v0.X.X`
- [ ] create GitHub release
- [ ] final test install on `openpilot.comma.ai`
- [ ] update factory provisioning
- [ ] close out milestone and issue
- [ ] post on Discord, X, etc.
```
