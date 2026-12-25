# AI Creator: Assisted Design and Governed Creation of Independent AI Entities in the ADNL Architecture

zhonglike, ADNL Studio Project

First edited: December 18, 2026

2026-12-18

## Abstract

This paper describes AI Creator, the assisted-design and governed-creation subsystem of ADNL Studio, the development platform for the ADNL (Artificial Developmental Neural Life System) architecture. ADNL treats the Independent AI Entity — an individual with identity, persistent state, lifecycle, developmental history, and model lineage — as the primary object of creation, rather than treating a model artifact as the end product. AI Creator is the part of the platform in which an AI system participates in designing a new entity: it translates a stated goal into a complete, structured design proposal covering neural organization, memory and learning, motivation and behavior regulation, embodiment and sensing where applicable, interfaces, training environment, data structures, resource requirements, and an executable training and evaluation plan. The central claim is deliberately narrow. AI-assisted architecture design is partially achievable today; automatic generation of an entity with long-term autonomous learning, stable memory, and broad generalization is not solved, and AI Creator must not be described as if it were. The subsystem is therefore designed around governance rather than autonomy: every AI-generated proposal is reviewable as a structured diff, versioned, validated in a sandbox, subject to human approval for high-impact changes, and reversible through checkpoints and rollback. Capability attribution is separated into four ledgers — base-model capability, human design, individual learning, and individual development — so that imported, specified, learned, and developed competence are never conflated. The paper specifies the six subsystems of AI Creator, the creation workflow for embodied and non-embodied entities, the validation pipeline a proposal must pass before entering the simulation core, and the evaluation discipline that prevents a single aggregate score from being mistaken for progress. The only empirical results reported are those of the Phase 0 confirmation experiment, in which a minimal embodied prototype showed a confirmed but unstable learning effect (Gate C: PARTIAL).

**Keywords:** ADNL; ADNL Studio; AI Creator; Independent AI Entity; assisted architecture design; developmental AI; capability attribution; governed creation; rollback

## 1 Introduction

Most AI development is organized around producing models. A model is trained, evaluated, versioned, and deployed; its identity is exhausted by its architecture, parameters, and benchmark record. The ADNL architecture starts from a different unit of analysis: the Independent AI Entity, a persistent individual with an identity, a state, a lifecycle, a developmental history, and a lineage of model versions. A model is a technical component of an entity — important, replaceable, inspectable — but it is not the entity. Training and development are processes that happen to an entity over time, and their record is part of what the entity is.

This shift changes what a development platform must do. ADNL Studio, the development platform for the ADNL architecture, must support creation, construction, training, observation, and evolution of entities, not merely assembly of networks. Within it, AI Creator is the domain in which an AI system participates in designing a new entity. The question it answers is not "how can a network be generated automatically?" but "how can an AI assistant help design a complete individual — brain, memory, learning, motivation, optional body, optional interfaces, training environment, and evaluation plan — in a way that remains reviewable, reversible, and honestly attributed?"

Two temptations must be resisted. The first is overclaiming. An AI system can already, in part, propose architectures, select components, estimate resources, and generate configurations. It cannot currently generate a new entity guaranteed to learn autonomously over the long term, retain stable memory, and generalize broadly. These are different research stages, and conflating them violates ADNL's hard constraints. AI Creator makes no claim to guarantee intelligence, consciousness, real emotion, or successful self-improvement. The second temptation is conflating capability sources. An entity built around an imported pretrained component may behave competently on its first day; that competence belongs to the base model and its trainers, not to the entity's learning or development. Behavior specified in detail by a human designer likewise cannot be credited to autonomous development. ADNL therefore separates attribution into four ledgers — base-model capability, human design, individual learning, and individual development — and AI Creator must keep them distinct in every proposal and report.

Section 2 defines the entity-first creation model. Section 3 specifies the six subsystems. Section 4 describes the creation workflow. Section 5 defines governance. Section 6 addresses evaluation discipline. Section 7 discusses the imported-model and from-scratch routes. Section 8 reports empirical status, limited strictly to the Phase 0 confirmation experiment.

## 2 The Entity-First Creation Model

### 2.1 Four objects that must not be conflated

A **model** is an artifact: architecture plus parameters, importable and comparable across contexts. An **Independent AI Entity** is an individual with identity persisting across component changes, a developmental history, a lineage, and a capability profile tracked over time. An **entity instance** is one running realization of an entity's state at a moment; checkpointing, suspension, resumption, and branching produce instances, not new identities, unless a branch is explicitly declared. A **model version** is a node in an entity's lineage, recording the brain component's architecture and parameter state at a point in its history.

Collapsing these distinctions has concrete costs. Conflating entity and model makes component replacement look like destruction of the individual, and importing a stronger component look like competence created from nothing. Conflating instance and entity turns branching and checkpointing into identity violations. Conflating version and entity dissolves developmental history into unrelated artifacts. AI Creator therefore registers every created object under an entity identifier, with brain, embodiment, interface, memory, history, and transition records attached to that identifier and decoupled from any particular body configuration or model file.

### 2.2 Brain core and two optional extensions

Every entity consists of an Artificial Brain System as mandatory core — neural architecture, memory, learning, cognitive, motivation, and decision subsystems — plus two optional extensions: an Embodiment System (body, sensors, actuators, environment interaction) and an Interface System (text, voice, file, and tool interfaces). Neither extension defines the entity. A non-embodied entity is a complete independent entity; absence of a body does not imply absence of input and output, since language and tool interfaces are independent of embodiment. Presence of a body implies nothing about consciousness or emotion, which ADNL prohibits claiming for its systems.

Brain implementations are replaceable behind a unified interface exposing perception input ports, action output ports, modulation ports, memory read/write, checkpoint/restore, and a capability declaration. Admitted implementations include spiking neural systems in the developmental tradition, hybrid organizations, and — under the project's current revised position — brain components based on Transformer or mixture-of-experts architectures, imported for continued development or built from scratch following those blueprints. What is not admitted is unattributed mixing: where an external large language model participates in an entity's operation, that participation is explicitly labeled, separately accounted, and never counted as autonomous developmental achievement.

### 2.3 Two creation modes, one creator

In **Embodied AI Creation**, the entity combines a brain with a virtual body, sensors, motor systems, and environment interaction, as in a from-scratch developmental individual. In **Non-Embodied AI Creation**, it combines a brain with memory, cognition, and learning plus optional language and tool interfaces, as in language-, mathematics-, or planning-oriented individuals. Both modes share independent identity, persistent memory, checkpointing, training and evaluation records, versioning, and developmental history. Entity types — non-embodied, virtual embodied, neural-simulation-based, hybrid, multi-agent, developmental, evolutionary — form a composable spectrum, not a fixed template. The flow proceeds through type selection, brain architecture selection, body and sensor specification where embodied, interface specification, generation of a complete design proposal for review, and only then creation and verification. The proposal stage is where governance attaches.

| Object | What it is | Identity rule | AI Creator obligation |
|---|---|---|---|
| Model | Architecture plus parameters | Identified by content and provenance | Record origin: imported (source, license) or native |
| Entity | Individual with history and lineage | Persists across component/body changes | Create under stable identifier; never reset silently |
| Instance | One running realization | Derived from entity plus checkpoint | Distinguish copies from declared branches |
| Model version | Node in an entity's lineage | Ordered within one history | Version every change; keep rollback path |
| Design proposal | Structured plan, not yet an entity | Versioned document | Present as reviewable diff; require approval |

Table 1: Objects AI Creator manipulates, with identity and governance rules.

## 3 The Six Subsystems of AI Creator

AI Creator is not a single generator but a domain of six subsystems, coordinated through the platform's command, event, snapshot, and query interfaces. Its output is not a code fragment but a complete design proposal: neural structure, body and sensors, memory and learning organization, motivation and behavior regulation, training environment, data structures and model files, resource requirements, and an executable training plan. Only after human review does a proposal become a created, tested, trained entity.

The **AI Architect** translates a natural-language capability goal into candidate proposals; generates topology options; selects components; analyzes dependencies among brain, body, memory, interface, and training choices; estimates resources; validates designs; and supports comparison among proposals. Its explanations matter as much as its proposals: each component must state why it is necessary, what it depends on, what it costs, and which attribution ledger its contribution is charged to. An unexplained proposal is unreviewable, and an unreviewable proposal must not proceed.

The **Model Builder** constructs network organization — spiking, hybrid, or other admitted architectures — together with memory and learning systems and parameter configuration, and handles import/export with provenance attached to every artifact. The **Brain Builder** organizes the artificial nervous system and its circuits: neuron and synapse model selection, circuit organization, plasticity assignment, and developmental profile. The distinction is between artifact construction and nervous-system organization; both are needed because a brain is simultaneously a deployable component and a developing system. The **Embodiment Builder** constructs body, sensors, motor channels, and the neural–physical mapping, declaring channel structure explicitly because sensorimotor adaptation, memory compatibility, and transition accounting depend on it. The **Training Designer** generates curricula, tasks, and environments; orchestrates reinforcement, imitation, self-supervised, continual, and developmental learning; and designs evaluation, including baselines, held-out tests, and failure criteria. The **Evolution Lab** manages variation, recombination, populations, inheritance, branching, regression detection, and rollback — under the strictest discipline, because evolutionary search readily produces aggregate scores that conceal regression or overfitting.

| Subsystem | Responsibility | Principal output | Failure prevented |
|---|---|---|---|
| AI Architect | Goal translation, dependency/resource analysis, validation | Explained candidate proposals | Unexplained or infeasible designs |
| Model Builder | Network/memory/learning construction; import/export | Provenance-bearing artifacts | Imported capability as native development |
| Brain Builder | Nervous system, circuits, plasticity | Brain system definition | Ignoring developmental change |
| Embodiment Builder | Body, sensors, motor channels | Embodiment profile | Hidden sensorimotor assumptions |
| Training Designer | Curricula, tasks, learning, evaluation design | Training/evaluation plan | Training without baselines or failure criteria |
| Evolution Lab | Variation, populations, branching, regression checks | Versioned lineages | Score gains hiding regression |

Table 2: The six subsystems, their outputs, and characteristic failures prevented.

## 4 The Creation Workflow

The workflow begins with capability intent. The user states what kind of entity is wanted and what it should become able to do. The AI Architect must restate the goal operationally, identify ambiguities that materially affect architecture, and propose candidates rather than silently committing to one. Where the goal exceeds honest support — for example, guaranteed long-term autonomous self-improvement — it must say so and offer the nearest supportable design, not generate a proposal whose language implies the guarantee.

Proposal generation compiles intent into a structured document: components and dependencies; brain architecture and learning rules; memory organization with persistence and deletion semantics; motivation and behavior regulation in functional terms, without attributing real emotion; body and channels where embodied; interfaces and permissions; training environment, curriculum, and evaluation protocol; hardware, storage, and time estimates under the platform's small-scale CPU constraint; and, for each anticipated capability, the attribution ledger it is expected to belong to. This last declaration is central: a proposal expecting competence from an imported base must say so before creation, so later evaluation cannot reassign the credit.

Validation precedes instantiation. Static checks cover interface compatibility, resource budgets, learning-rule legality, channel declarations, and permission requests. The proposal compiles into content-addressed, versioned entity and model definitions, which the simulation core validates again at load. AI Creator never writes runtime code directly into the simulation truth layer; it issues controlled commands that the core validates and may refuse. A command is a request to modify, distinct from the event recording a modification made — the separation that makes AI-generated change governable, since every change exists first as an inspectable request and only later, if approved and valid, as a fact in the entity's history.

Instantiation creates the entity under its identifier and runs smoke verification: closed-loop connectivity where embodied, determinism under the project's reproducibility grading, checkpoint save/restore, and permission checks. Only then does training begin, following the Training Designer's plan with held-out validation, full-state checkpointing, and event logging. Failure analysis is part of the workflow: the assistant distinguishes architectural, training-regime, and evaluation-artifact causes and proposes modifications, which re-enter the same review and validation pipeline. Its capabilities — understanding required capability, proposing architecture, explaining components, generating configuration, estimating resources, building through controlled commands, generating experiments, running validation, analyzing failure, and implementing approved modification — are exercised inside a controlled operation surface, never as free code execution against the core.

## 5 Governance: Review, Sandbox, Permission, Rollback

Governance rests on one principle: generation and authorization are separate acts, and they must remain separate as generation improves. Five mechanisms enforce this.

**Reviewability.** Every AI-generated creation or modification is a structured diff: components added, removed, or reconfigured; parameters changed; permissions requested; estimates revised; attribution declarations altered. High-impact changes require human approval, where impact is defined by effect, not diff size. Changes to identity-bearing state, memory persistence or deletion, interface permissions, external tool access, resource ceilings, and lineage structure are high-impact even when small.

**Sandboxed validation.** Generated code and configuration run first in a sandbox with declared permissions, quotas, and experiment isolation. Artifacts failing sandbox, static, or smoke checks do not enter the core truth layer. Plugins and generated components run under process isolation and communicate through command/event interfaces, so generated-code crashes cannot corrupt the core and experiments recover from checkpoint.

**Permission and resource limits.** File, network, and tool access are granted explicitly; training ceilings declared in the proposal are enforced; dataset provenance is recorded. The small-scale CPU requirement is also a validity condition: a proposal silently assuming large accelerator infrastructure is invalid on its face, because ordinary computers must suffice to begin.

**Versioning and rollback.** Approved changes are versioned; checkpoints capture full state — neural, bodily, environmental, developmental, task, event-queue, clock, and configuration version. Rollback is a routine, tested operation. Branching depends on it: a branch is meaningful only if the parent state remains recoverable and the divergence point is in the lineage.

**Attribution accounting.** Model records carry origin — imported, with source and license, or native — and reports separate base capability, human design, individual learning, and individual development. External model participation is labeled where it occurs. These records prevent the platform's most likely failure: averaging imported competence, human scaffolding, and genuine developmental change into one impressive number reported as autonomous achievement.

## 6 Evaluation Discipline

Proposals include evaluation plans, and the platform constrains what those plans may conclude. No entity, architecture, or evolutionary step is successful on a single aggregate score: aggregates conceal trade-offs, reward evaluation-specific adaptation, and mislead when several attribution ledgers contribute to one behavior. Evaluation requires an independent test set excluded from design selection, training, checkpoint selection, and evolutionary selection; baselines isolating the claimed contribution; and a reproducible record under the project's reproducibility grading.

Baselines make attribution empirical. A learning claim requires a frozen, learning-disabled counterpart, so change is charged to plasticity rather than architecture or scaffolding. An embodiment claim requires sensor- and motor-disconnected conditions. A development claim requires comparison with the entity's earlier state and a no-development control. Teacher guidance used as a developmental scaffold is logged as intervention and excluded from autonomous performance; evaluation runs with the scaffold removed. These are the difference between measuring an entity and admiring it. As Section 8 shows, a learning effect can be real and confirmed yet too unstable for a competence claim; AI Creator must represent that outcome faithfully rather than rounding it up or down.

## 7 Two Development Routes

On the **imported-model route**, an existing model is registered with provenance — source, license, base lineage — and becomes a brain component on which training, fine-tuning, architectural modification, memory attachment, sensorimotor connection, and embodiment may proceed. The increment produced inside ADNL is accounted separately from the base. On the **from-scratch route**, architecture is designed within the platform, randomly initialized, and capability is expected to form through development and training; the Phase 0 prototype is its current small instance. The routes share one framework: imported-model entities can acquire bodies, branch, and evolve; from-scratch entities can be exported as artifacts carrying provenance.

Proposals must state the route and why, because the risks are opposite. The imported route risks attribution fraud — base capability mistaken for development. The from-scratch route risks capability disappointment — an honestly developmental system judged against imported competence it never claimed. Naming the route and charging anticipated capabilities to ledgers in advance defends against both. Finally, ADNL Studio is a development platform, not itself a model architecture; it supports Transformer- and mixture-of-experts-based brain components alongside the native spiking developmental route, with sources separately accounted. Architectural family is a declared choice with attribution consequences, not a default or a forbidden category.

## 8 Current Empirical Status

The empirical basis at writing is the Phase 0 minimal closed-loop prototype: a spiking controller coupled to a simulated two-joint arm, trained with teacher-guided plasticity as a logged scaffold and evaluated autonomously with the teacher removed. Acceptance separates mechanical, neural, and learning function; the learning gate, Gate C, is relevant here.

Gate C was assessed across twenty confirmation seeds excluded from tuning, with checkpoint selection on separate validation material and final evaluation fully autonomous. The result is PARTIAL and remains PARTIAL. Median post-training reaching error was 0.272 m against a stationary baseline of 0.304 m: a median improvement of 10.7 percent, bootstrap 95 percent confidence interval [3.9%, 25.5%], excluding zero. The learning system beat its frozen counterpart in 18 of 20 seeds, attributing improvement to plasticity. But it beat the stationary baseline in only 15 of 20 seeds, below the pre-registered stability threshold of 16, with 22 successes in 400 autonomous episodes. A learning effect is confirmed; reliable reaching competence is not verified, and no claim of having learned to reach is made. AI Creator's first implementation stage is accordingly template-based proposal generation with validation and resource estimation under human review, explicitly not promising autonomous architecture invention.

## Discussion

AI Creator answers a governance problem created by a genuine capability. AI assistance in architecture design already exists in part; without governance it yields unclear provenance, misattributed capability, irreversible modification, and self-confirming evaluation. With governance — diffs, sandboxing, permissions, ceilings, versioning, rollback, provenance, separated attribution — the same assistance legitimately accelerates entity design. The contribution here is specifying governance inside the creation mechanism rather than as policy around it.

Limitations are plain. The subsystem is specified more completely than implemented; template-based generation comes first, and more generative assistance must earn its way through the same pipeline. Attribution is conceptually clear but empirically hard: interacting base, scaffolding, learning, and development resist clean decomposition, so the ledgers are a discipline for designing controls and reporting results, not a promise of unique decomposition. The CPU constraint bounds proposable entities, making resource estimation a correctness function. Evolutionary search risks overfitting and silent regression, mitigated but not eliminated by independent test sets and regression detection.

Misdescription is a further risk. Assisted design invites language about "creating life" or "designing minds." ADNL prohibits such description: the system designs artificial entities; it does not produce consciousness or real emotion, and nothing reported here bears on those questions. "AI creating AI" must not imply autonomous origination where capability was imported, specified, or scaffolded. The honest sentence must remain available: this much from the base, this much from human design, this much from individual learning, this much from development. Near-term work — entity data model and brain interface, minimal non-embodied entity, transition protocol, template-based Architect — proceeds in parallel with stabilizing the Phase 0 result, each stage judged by its own acceptance conditions, never by design documents alone. AI Creator itself should be judged by proposal quality under review: feasibility, explanation, attribution accuracy, and evaluation design.

## Conclusion

AI Creator is ADNL Studio's governed assisted-design domain: six subsystems translating capability intent into a complete, explained, resource-estimated, attribution-declared proposal for an Independent AI Entity, instantiated only after validation, approval, sandboxing, and smoke testing, and versioned and reversible thereafter. It separates generation from authorization, imported from developed capability, and confirmed learning effects from verified competence. The project's current position — Gate C PARTIAL, a confirmed but unstable learning effect — is exactly what the subsystem is built to represent without inflation. Assisted design is partially achievable now; automatic generation of long-term autonomous, stably remembering, broadly generalizing individuals is not solved. AI Creator is designed to be useful in the first regime and truthful about the second.

## References

The references below are internal technical reports and project documents of the ADNL Studio Project; no external literature is cited.

[1] ADNL Studio Project. *AI Creator, Independent AI Entities, and Bidirectional Embodiment Transition (v0.2 Architecture Revision).* Internal technical report, docs/11-ai-creator-entity-transition.md, 2026-12-18.

[2] ADNL Studio Project. *Remediation of Review Items ADNL-01 to ADNL-10 (v0.2).* Internal technical report, docs/12-remediation-adnl01-10.md, 2026-12-18.

[3] ADNL Studio Project. *ADNL Studio Status.* Internal project document, STATUS.md, updated 2026-12-18.

[4] ADNL Studio Project. *ADNL Phase 0: Headless Minimal Closed Loop.* Internal technical report, phase0/README.md, 2026-12-18.
