# Agent instructions

Documentation for users and administrators is on the [wiki](https://github.com/DCGM/MetaKat/wiki);
the worker image, its dependencies and its version policy are described in
[metakat/worker/docapi/docker/README.md](metakat/worker/docapi/docker/README.md).

## Releases of the worker

Follow [Releasing](metakat/worker/docapi/docker/README.md#releasing). Before pushing a release tag:

- build the test image and run the whole suite in it without networking, as the release workflow does
  (tests on the host do not see what `.dockerignore` leaves out of the image);
- run a small job through every engine on the vLLM image, with each local VLM actually starting;
- ask before pushing to main or pushing a tag.

A tag whose build failed before publishing may move to the fixed commit; a published tag never moves.
Every release gets hand-written GitHub release notes.
