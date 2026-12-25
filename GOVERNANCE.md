# Gramly governance

[Fiacre Rougieux](https://github.com/fiacrerougieux) maintains Gramly, decides what merges and publishes releases. Anyone can propose changes, reproduce results or challenge a decision. Open a public issue for a disputed assumption, with evidence and the affected output. Follow [SECURITY.md](SECURITY.md) for private vulnerability reports.

## How review works

- Use the provider correction form for an error. For missing evidence, check the [open data gaps](https://github.com/fiacrerougieux/gramly/labels/data-gap) and reply with a dated primary source, section and scope. A maintainer triages submissions and links the resolution or explains what evidence is still missing.
- All changes, including the maintainer's, go through a pull request and required checks. Follow [CONTRIBUTING.md](CONTRIBUTING.md). Identify substantive AI assistance in the PR and affected commits. The human submitter is accountable for the result.
- For changes to methodology, estimates or provider rankings, show the before and after values, assumptions, provenance and licence. Invite independent review and disclose relevant financial or provider relationships. For security and release changes, explain the affected permissions and verification steps.
- While Gramly has one maintainer, self-review is allowed. When merging without independent review, record the checks performed, unresolved limitations and the reason for proceeding in the PR. Count only review by another person as independent review.
- If reviewers disagree, document the evidence and trade-offs in the issue or PR. The maintainer records the decision and reasoning. Anyone may request reconsideration with new evidence.

## Independence and AI use

Gramly is an early research project run by an academic. It currently has no funding. The maintainer intends to apply for research grants in this area, and any funding will be listed here.

The maintainer holds no shares in any company ranked here, and has received no payment, free credits or other benefits from them.

Gramly is built with help from AI tools, mainly Claude, Codex and Gemini. Their makers, Anthropic, OpenAI and Google, are all ranked here. The maintainer also tries other models through OpenRouter.

Think a grade is wrong, or see a conflict we missed? Email [gramly.research@gmail.com](mailto:gramly.research@gmail.com).

## No warranty

Gramly's software, data, estimates and grades are provided "as is", without warranty of any kind, express or implied, including accuracy, completeness or fitness for a particular purpose. Grades reflect our reading of public sources on the date shown and may contain errors. Estimates can differ widely from measured energy use. Do not rely on them alone for purchasing, reporting or compliance decisions. To the extent the law allows, the maintainer is not liable for any loss arising from their use.

## Adding maintainers

Contributors who have reviewed or maintained an area can nominate themselves or another willing contributor in an issue. Describe the scope, prior work and conflicts. The maintainer records the decision publicly and updates this file and CODEOWNERS by PR for accepted nominations. Grant only the access needed for that scope. Document handovers the same way. There is currently no delegated release maintainer.
