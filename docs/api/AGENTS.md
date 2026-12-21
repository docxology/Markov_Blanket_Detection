# Maintaining the DMBD API guide

Use the [API index](README.md) for the supported import paths and return
contracts. Check class exports and actual returned keys against the
[framework package](../../DMBD/framework/__init__.py) and
[analyzer implementation](../../DMBD/src/dmbd_analyzer.py). Keep example
data synthetic and distinguish observed role estimates from scientific
interpretation.

Check changes against the [test suite](../../DMBD/tests/) in a disposable
checkout. The [setup and verification guide](../USAGE.md#verify-locally)
lists the test command and generated output paths. Follow the
[documentation guidance](../AGENTS.md) when changing the source of a claim.
