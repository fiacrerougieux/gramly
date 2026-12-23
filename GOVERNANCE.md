# Gramly governance

[Fiacre Rougieux](https://github.com/fiacrerougieux) maintains Gramly, decides what merges and publishes releases. Anyone can propose changes, reproduce results or challenge a decision. Open a public issue for a disputed assumption, with evidence and the affected output. Follow [SECURITY.md](SECURITY.md) for private vulnerability reports.

## How review works

- Use the provider correction form for an error. For missing evidence, check the [open data gaps](https://github.com/fiacrerougieux/gramly/labels/data-gap) and reply with a dated primary source, section and scope. A maintainer triages submissions and links the resolution or explains what evidence is still missing.
- All changes, including the maintainer's, go through a pull request and required checks. Follow [CONTRIBUTING.md](CONTRIBUTING.md). Identify substantive AI assistance in the PR and affected commits. The human submitter is accountable for the result.
- For changes to methodology, estimates or provider rankings, show the before and after values, assumptions, provenance and licence. Invite independent review and disclose relevant financial or provider relationships. For security and release changes, explain the affected permissions and verification steps.
- While Gramly has one maintainer, self-review is allowed. When merging without independent review, record the checks performed, unresolved limitations and the reason for proceeding in the PR. Count only review by another person as independent review.
- If reviewers disagree, document the evidence and trade-offs in the issue or PR. The maintainer records the decision and reasoning. Anyone may request reconsideration with new evidence.

## Adding maintainers

Contributors who have reviewed or maintained an area can nominate themselves or another willing contributor in an issue. Describe the scope, prior work and conflicts. The maintainer records the decision publicly and updates this file and CODEOWNERS by PR for accepted nominations. Grant only the access needed for that scope. Document handovers the same way. There is currently no delegated release maintainer.
