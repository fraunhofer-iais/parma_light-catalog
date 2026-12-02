# Security policy

## Reporting a vulnerability

Please do not report security issues in public issues. Use GitHub's private vulnerability
reporting instead: on the repository's **Security** tab, choose **Report a vulnerability**. The
report is visible only to the maintainers until a fix is published. We try to acknowledge reports
within two weeks; fixes are made on a best-effort basis.

## Supported versions

parma_light-catalog is maintained on a best-effort basis. Fixes, if any, go into
the latest version only.

## Running the nodes

The nodes are containers that read and write the files PARMA-light mounts. They run offline: the
models and datasets they use are pinned and built into the images. The test data in
[testdata](testdata) is synthetic. Runlogs of `reproflow run` record the node's environment,
arguments and paths; review them before sharing.
