# Contributing to Campfire

Thank you for your interest in contributing to Campfire!

Campfire is a shared design system, and contributions from consuming teams help us continuously improve its capabilities, quality and usability.

To maintain consistency, accessibility, compatibility and long-term sustainability, contributions are managed through a controlled contribution process involving approved contributors and the Campfire core team.

This document outlines how to propose, approve, implement and submit contributions.

---

## 1. Who can contribute?

Contributions are currently limited to nominated and approved contributors from selected consuming teams.

Approved contributors are expected to:

- Have a good understanding of Campfire and its component architecture.
- Follow established Campfire engineering standards and conventions.
- Understand accessibility requirements and testing expectations.
- Follow the contribution approval process.
- Work collaboratively with the Campfire core team and design stakeholders.

Access to the repository does not automatically grant authority to merge or release changes.

## 2. What can you contribute?

Contributions generally fall into two categories.

### 2.1 Engineering-led contributions

These are technical enhancements that align with existing component design, behaviour and functionality.

Examples include:

- Bug fixes and defect resolution.
- Performance optimisations.
- Browser compatibility improvements.
- Improvements to keyboard interaction and accessibility.
- Date and time formatting enhancements.
- API improvements that maintain existing design intent.
- Test coverage and code quality improvements.

These contributions require technical assessment and approval from the Campfire engineering team.

### 2.2 Design-led contributions

These are enhancements that introduce new design requirements or change existing component appearance, behaviour or interaction patterns.

Examples include:

- Introducing new component variants.
- Changes to existing layouts or visual presentation.
- New interaction patterns.
- New component capabilities driven by user requirements.
- Changes to design tokens or styling conventions.
- Enhancements requiring changes to established design patterns.

These contributions require design review and approval from the Campfire design and engineering teams before implementation.

**Important:** A proposed enhancement should not be implemented simply because it solves a requirement for an individual consuming application. It must be assessed for broader applicability and alignment with Campfire design principles.

## 3. Contribution process

All contributions must follow the process below.

### Step 1: Submit a contribution request

Before starting implementation, submit your proposal through the existing Campfire intake process.

Include:

- Description of the problem or requirement.
- Business or user justification.
- Affected component(s).
- Proposed enhancement or solution.
- Whether the change is technical or design-related.
- Whether your team is willing to implement the change.

For design-led proposals, include any available design references, mock-ups or interaction descriptions.

Do not begin implementation until the contribution has been approved.

### Step 2: Triage and assessment

The Campfire core team will review the submission and determine:

- Whether the requirement is valid and relevant to Campfire.
- Whether the capability already exists.
- Whether the enhancement is reusable across consuming teams.
- Whether the proposed solution aligns with Campfire architecture.
- Whether design review is required.
- Whether the contribution is suitable for an external contributor.

The outcome will be one of the following:

| Outcome | Description |
|---|---|
| Approved for contribution | Contributor can proceed with implementation |
| Requires further information | Additional clarification is required |
| Design review required | Design assessment must take place before approval |
| Core team owned | Change requires implementation by the Campfire core team |
| Declined | Request is unsuitable, duplicated or outside Campfire scope |

### Step 3: Define scope and acceptance criteria

Once approved, the Campfire team will establish:

- Agreed implementation scope.
- Expected component behaviour.
- Acceptance criteria.
- Technical constraints and compatibility requirements.
- Required tests and documentation.
- Required reviewers.

For design-led contributions, the approved design specification or interaction requirements must be agreed before development begins.

Any significant deviation from the approved scope must be discussed with the Campfire team before proceeding.

### Step 4: Implement your contribution

Follow Campfire engineering conventions and ensure that your implementation meets the agreed requirements.

Your contribution must:

- Follow existing component architecture and coding standards.
- Reuse Campfire design tokens and established patterns.
- Maintain backward compatibility unless explicitly agreed otherwise.
- Include appropriate unit and integration tests.
- Meet accessibility requirements.
- Consider supported browser and framework compatibility.
- Update relevant Storybook examples and documentation.
- Follow existing linting and formatting rules.

Where applicable, changes to Web Components must also be validated against supported framework integrations, including the Angular wrapper.

### Step 5: Submit a pull request

Submit your changes through a pull request against the appropriate Campfire development branch.

Your PR should include:

- A clear description of the change.
- Reference to the approved contribution request.
- Problem statement and implementation approach.
- Summary of affected components and APIs.
- Test coverage and validation evidence.
- Storybook or visual examples where applicable.
- Documentation updates.

For design-led changes, include evidence of the agreed design approval.

### Step 6: Review and validation

All contributions are subject to review by the Campfire core team.

Depending on the nature of the change, reviews may include:

- Engineering and architecture review.
- Design review.
- Accessibility review.
- API and backward compatibility assessment.
- Test and regression validation.
- Documentation review.

Contributors cannot approve or merge their own pull requests.

The Campfire core team retains final authority over acceptance, merging and release.

### Step 7: Merge and release

Once all required approvals and checks are complete, the Campfire core team will manage:

- Final merge approval.
- Versioning and release notes.
- Package publishing.
- Communication to consuming teams.

Contributions are not considered complete until they have been accepted and released through the Campfire release process.

---

## 4. Contribution requirements

All contributions must satisfy the applicable quality requirements.

| Area | Requirement |
|---|---|
| Architecture | Follow established Campfire architecture and conventions |
| Design | Follow approved design specifications and design tokens |
| Accessibility | Meet applicable WCAG requirements |
| Testing | Include appropriate unit, integration and regression tests |
| Compatibility | Validate supported browsers and framework integrations |
| Documentation | Update Storybook and relevant API documentation |
| Quality | Pass required automated checks and code reviews |
| Compatibility | Avoid unintended breaking changes to existing consumers |

---

## 5. Contributions that require core team involvement

Some changes are considered central to the ownership and governance of Campfire and will remain core-team responsibilities.

Examples include:

- Fundamental architecture changes.
- Major design-system restructuring.
- Design token architecture changes.
- Breaking API changes.
- Major component redesigns.
- Release and versioning strategy.
- Changes affecting multiple components or shared foundations.

The Campfire core team will determine the appropriate ownership and implementation approach during triage.

---

## 6. General guidelines

- Always obtain approval before starting implementation.
- Do not introduce application-specific customisations into shared components without approval.
- Do not introduce new dependencies without prior agreement.
- Do not change public APIs without explicit approval.
- Keep contributions focused and aligned with the agreed scope.
- Raise questions or concerns with the Campfire team early.
- Ensure all relevant documentation and tests are updated.

---

## 7. Questions and support

If you are unsure whether an enhancement is suitable for contribution, contact the Campfire core team before submitting a proposal.

We encourage collaboration and welcome ideas that help make Campfire better for all consuming teams.

**Thank you for contributing to Campfire!**
