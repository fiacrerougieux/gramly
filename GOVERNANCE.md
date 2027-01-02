# Gramly governance

[Fiacre Rougieux](https://github.com/fiacrerougieux) maintains Gramly, decides what merges and publishes releases. Anyone can propose changes, reproduce results or challenge a decision. Open a public issue for a disputed assumption, with evidence and the affected output. Follow [SECURITY.md](SECURITY.md) for private vulnerability reports.

## How review works

- Use the provider correction form for an error. For missing evidence, check the [open data gaps](https://github.com/fiacrerougieux/gramly/labels/data-gap) and reply with a dated primary source, section and scope. A maintainer triages submissions and links the resolution or explains what evidence is still missing.
- All changes, including the maintainer's, go through a pull request and required checks. Follow [CONTRIBUTING.md](CONTRIBUTING.md). Identify substantive AI assistance in the PR and affected commits. The human submitter is accountable for the result.
- For changes to methodology, estimates or provider rankings, show the before and after values, assumptions, provenance and licence. Invite independent review and disclose relevant financial or provider relationships. For security and release changes, explain the affected permissions and verification steps.
- While Gramly has one maintainer, self-review is allowed. When merging without independent review, record the checks performed, unresolved limitations and the reason for proceeding in the PR. Count only review by another person as independent review.
- If reviewers disagree, document the evidence and trade-offs in the issue or PR. The maintainer records the decision and reasoning. Anyone may request reconsideration with new evidence.

## Right of reply

Any company we rank can reply to its grades, on the same terms as every other.

- **How:** email [gramly.research@gmail.com](mailto:gramly.research@gmail.com) or use the [provider correction form](https://github.com/fiacrerougieux/gramly/issues/new?template=provider-data-correction.yml). Say which grade, and link the public page that supports your view. We only grade what is public.
- **When:** we aim to answer within 14 days.
- **If we agree:** we correct the grade and record it in the [disclosure changelog](reports/Disclosure%20changelog.md).
- **If we disagree:** we give our reasons. The company can send a statement of up to 100 words. We publish it unedited in a public issue, unless it is unlawful or makes claims about someone else, and link it from the company's entry.
- **What we keep public:** the grade, the evidence and the outcome. Tell us if part of your email is private.

A reply doesn't change a grade by itself, and nobody can pay to change or remove one. We haven't written to every company before publishing its grades.

## Independence and AI use

Gramly is an early research project run by an academic. It currently has no funding. The maintainer intends to apply for research grants in this area, and any funding will be listed here.

The maintainer holds no shares in any company ranked here, and has received no payment, free credits or other benefits from them.

Gramly is built with help from AI tools, mainly Claude, Codex and Gemini. Their makers, Anthropic, OpenAI and Google, are all ranked here. The maintainer also tries other models through OpenRouter.

Think a grade is wrong, or see a conflict we missed? Email [gramly.research@gmail.com](mailto:gramly.research@gmail.com).

## No warranty

Gramly's software, data, estimates and grades are provided "as is", without warranty of any kind, express or implied, including accuracy, completeness or fitness for a particular purpose. Grades reflect our reading of public sources on the date shown and may contain errors. Estimates can differ widely from measured energy use. Do not rely on them alone for purchasing, reporting or compliance decisions. To the extent the law allows, the maintainer is not liable for any loss arising from their use.

## Adding maintainers

Contributors who have reviewed or maintained an area can nominate themselves or another willing contributor in an issue. Describe the scope, prior work and conflicts. The maintainer records the decision publicly and updates this file and CODEOWNERS by PR for accepted nominations. Grant only the access needed for that scope. Document handovers the same way. There is currently no delegated release maintainer.
