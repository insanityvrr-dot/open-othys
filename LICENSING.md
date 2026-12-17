# Licensing

Sundance comes in two editions.

## Community edition: Business Source License 1.1

This repository (version 0.6.0 and later) is under the **Business Source
License 1.1** with an Additional Use Grant (see [LICENSE](LICENSE)).

**What you can do, free, whoever you are (individuals and companies):**

* read, copy, modify and redistribute the code;
* use it for anything that isn't production work: learning, research,
  evaluation, testing, development;
* use it in production, commercially too, **on a single device**: one GPU or
  other accelerator, one Apple silicon Mac, or one computer's CPU. Running
  several separate jobs, each on its own device, is fine.

**What needs a commercial licence:**

* production use that trains or runs one model across **more than one GPU,
  accelerator or computer**, whether with this code as-is or with code you
  add (multi-GPU, multi-machine, clusters, data centres);
* offering Open Sundance to others as a hosted or managed training service.

**Every version becomes Apache 2.0 after four years.** Each release converts
to the Apache License 2.0 four years after it is first published.

The Business Source License is "source available", not an Open Source
licence: the code is public, and the single-device grant above is broad, but
the multi-device restriction means it doesn't meet the Open Source
Definition until its Change Date.

### Earlier versions

Version 0.5.0 was published under the Apache License 2.0. That licence can't
be withdrawn, so 0.5.0 stays available under Apache 2.0. Versions from 0.6.0
on, including the Rust core, are under the Business Source License.

## Enterprise edition: commercial licence

The Enterprise edition adds training across many GPUs and many machines, for
workstations with several GPUs, clusters and data centres:

* gradient pooling across devices and machines;
* machines joining, leaving or failing mid-run without losing progress;
* deployment help and direct support.

The Enterprise edition is a separate product. It is not part of this
repository and is licensed directly under a commercial agreement; we send
licensed customers a private download.

**To discuss an Enterprise licence, contact rsteindesigns@gmail.com.** We'll
talk through your hardware and use case before anything is purchased.

## Trademarks

Neither licence grants rights to the "Sundance" or "Open Sundance" names or
logos. Forks and redistributions may say they are based on Open Sundance, but
may not present themselves as Sundance.

## Contributions

So that contributions can be included in both editions, contributors are asked
to sign a contributor licence agreement. See [CONTRIBUTING.md](CONTRIBUTING.md).

*This page summarises the licence; the [LICENSE](LICENSE) file is what
governs.*
