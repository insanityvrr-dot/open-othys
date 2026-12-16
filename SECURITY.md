# Security

Please do not report security problems in public issues. Email rsteindesigns@gmail.com
with a description and steps to reproduce; we'll reply within a few working days.

Sundance loads model files with safetensors, which does not execute code. Only
load models from sources you trust all the same, and keep `--token`-style
secrets out of shared logs.
