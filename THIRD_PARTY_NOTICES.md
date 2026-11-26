# Third-party notices

The project code is MIT licensed except where a file states otherwise.

## CoralNPU dispatch protocol

- File: `src/runtime/resident_dispatch.cc`
- Origin: `runtime/sim/simulator_inline.c` in google-coral/coralnpu-compiler,
  revision `770dc9332dffed8ff91d8cface7e9d176227d912`.
- Copyright 2026 Google LLC.
- License: [Apache License 2.0](LICENSES/Apache-2.0.txt).
- Modifications: replaced the global pointer/sample-hash cache with a
  device-owned budgeted binding planner; retained the upstream ELF loader,
  firmware request protocol, execution hooks and writable readback logic.

Other upstream repositories are downloaded separately and retain their own licenses.
