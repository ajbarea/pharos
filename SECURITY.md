# Security policy

## Report a weakness

[Report it privately on GitHub](https://github.com/ajbarea/pharos/security/advisories/new), not in a public issue. Say what you ran, what happened and which commit you used.

## Versions that get fixes

Only the latest commit on `main`. There are no numbered releases yet.

## In scope

- the explorer (`pharos.cli serve`)
- the rules that decide who may read or release a labelled item
- files Pharos reads, such as a scenario
- the GitHub workflows and cluster scripts

## Out of scope

- the models themselves, and Ollama
- the labels in the corpus: it is synthetic, and nothing in it is secret
- a rate a finding already reports, such as a leak it measures
