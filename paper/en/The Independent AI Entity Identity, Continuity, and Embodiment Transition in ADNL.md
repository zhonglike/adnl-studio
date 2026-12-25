# The Independent AI Entity: Identity, Continuity, and Embodiment Transition in ADNL

zhonglike, ADNL Studio Project

First edited: December 18, 2026

## Abstract

This paper defines the Independent AI Entity, the primary created object in ADNL, the Artificial Developmental Neural Life System, and distinguishes it from models, runtime instances, and versions. ADNL is an architecture for persistent artificial entities that learn and develop; ADNL Studio is the development platform for creating, training, observing, and evaluating them. An entity possesses identity, state, lifecycle, developmental history, and lineage. Its mandatory artificial brain system may be combined with optional embodiment and interface systems. Embodiment is a dynamically attachable, detachable, and switchable configuration, not a permanent attribute of identity: the body may change without the entity being reset. The paper specifies operational identity rules for creation, persistence, branching, parent-offspring creation, knowledge transfer, migration, checkpointing, rollback, multiple bodies, and bidirectional embodiment transition. Transition validation must quantify what was preserved, transformed, made inaccessible, or lost, and must revalidate memory, behaviour, and stability rather than assuming perfect continuity. Capability attribution separates base-model capability, human design, individual learning, and individual development, with external tools and models labelled separately. Identity in ADNL is an engineering construct grounded in identifier, state, memory, history, lineage, and transition rules. It implies neither consciousness nor genuine emotion, neither personhood nor sentience. Empirical support is early: the Phase 0 Gate C confirmatory evaluation remains PARTIAL, with median improvement of 10.7% across 20 confirmatory seeds, a bootstrap 95% confidence interval of [3.9%, 25.5%], superiority to a frozen control in 18 of 20 seeds, superiority to a stationary baseline in 15 of 20 seeds against a threshold of 16, 22 successes in 400 trials, a post-training median of 0.272 m, and a stationary baseline of 0.304 m. The contribution is a disciplined account of artificial individuality that makes continuity testable without anthropomorphic inflation.

**Keywords:** ADNL; independent AI entity; identity; continuity; embodiment transition; developmental history; lineage; capability attribution

## 1 Introduction

What is created when an artificial intelligence system is brought into existence? In model-centred practice, the answer is usually a model: an architecture with parameters, perhaps accompanied by configuration, data provenance, and evaluation results. That answer is sufficient for many purposes, but it becomes unstable when the system persists, remembers, learns from its own history, acquires or loses a body, is copied, branches, or combines imported capability with locally formed skill. At that point, the continuing subject of those events is not adequately represented by a model artifact.

ADNL, the Artificial Developmental Neural Life System, answers differently. The primary created object is the Independent AI Entity: a persistent individual with identity, state, lifecycle, developmental history, and model lineage. ADNL Studio is the development platform through which such entities are created, built, trained, observed, and evaluated. A model is a technical component of an entity. Training and development are processes through which the entity changes. An instance is a running realisation. A version is a typed node in a lineage.

This paper develops the concept of the independent entity and its identity. "Independent" does not mean unsupervised, unowned, conscious, or autonomous in an unrestricted sense. It means that the entity is an identifiable individual distinct from its component models, its runtime processes, its body configuration, and other entities that may share its base model. It has its own history and can be the subject of learning, development, branching, inheritance, and transition.

Identity is defined operationally. An entity remains the same entity when continuity is preserved under recorded rules governing identifier, brain state, memory, history, lineage, and configuration change. This definition supports engineering decisions: what to checkpoint, what survives detachment, what a branch inherits, what must be revalidated after migration, and which capabilities can be credited to the individual. It makes no claim of consciousness, sentience, genuine emotion, or personhood. An embodied entity is not thereby conscious. A non-embodied entity is not thereby incomplete.

The need for such a definition arises from concrete cases. Two entities initialised from one imported model may diverge through different memories and environments. One entity may pass through many parameter states and several bodies. A copied model may initialise a new entity without transferring the source individual's history. A detached entity may retain knowledge of bodily skills it can no longer execute. A shared brain may control multiple bodies. Informal language treats these cases inconsistently. ADNL provides rules.

## 2 Composition of an Entity

### 2.1 Brain, embodiment, and interface

An entity consists of a mandatory artificial brain system and two optional extensions. The brain system contains neural architecture, memory, learning, cognition, motivation, and decision mechanisms insofar as implemented for the entity type. The embodiment system, when present, contains body structure, sensors, actuators, and environment interaction. The interface system, when present, contains text, voice, file, and tool channels.

The optionality of embodiment and interface must be interpreted correctly. A non-embodied entity still interacts through interfaces; absence of a body is not absence of input and output. An embodied entity may also possess interfaces. A minimal entity still requires a brain system, identity, state, and history. Entity types may be combined: non-embodied, virtual embodied, neural-simulation-based, hybrid, multi-agent, developmental, and evolutionary. These are configuration labels, not grades of reality.

Brain implementations are replaceable behind a unified interface declaring perceptual input, action output, modulation, memory access, checkpoint and restore, and capabilities. A brain may use spiking neural networks and plasticity, Transformer-based components, mixture-of-experts components, hybrid arrangements, or imported models adapted for continued development. ADNL does not require every entity to simulate a biological brain. It requires provenance and attribution: imported capability is base-model capability, designed structure is human design, measured change through the entity's own episodes may be individual learning, and longer-horizon formation may be individual development. External language models and tools are labelled separately and do not count as autonomous developmental achievement.

### 2.2 Entity record and history

The entity record contains an entity identifier, name, creation time, lineage, brain reference, embodiment references, interface references, identity state, developmental-history reference, and capability profile. Lineage records parents and branch origin. Embodiment references may be empty or multiple. The capability profile links each claimed capability to evidence, conditions, versions, tools, scaffolding, and attribution account.

Developmental history is the longitudinal record of creation, training, curricula, scaffolding interventions, structural change, memory operations, embodiment transitions, branches, evaluations, failures, and rollbacks. It is append-oriented: corrections are new events, not silent rewrites. History is central to identity because two entities with similar current parameters may have arrived there by different routes, with different provenance and different claims to capability. Current state alone cannot distinguish imported competence from developed competence.

Table 1 distinguishes the entity from neighbouring concepts.

| Concept | What it is | Relation to identity |
|---|---|---|
| Model | Architecture-and-parameter artifact with provenance | Component; sharing a model does not share identity |
| Entity | Persistent individual with identity, state, lifecycle, history, lineage | Identity-bearing subject of development |
| Instance | Running realisation at a time and configuration | Executes an entity; starting or stopping does not create identity |
| Version | Typed node in an entity, model, or configuration lineage | Marks a stage; rollback or branching is recorded as a new event |
| Body | Embodiment configuration with sensors and actuators | Attachable and detachable; not the entity itself |
| Interface | Text, voice, file, or tool channel | Configurable access; tool capability is not automatically learned capability |

## 3 Creation and Lifecycle

Creation assigns a new entity identifier and begins a new history. The initial brain may be native and randomly initialised, imported, or constructed from an architectural blueprint. Creation may be embodied or non-embodied. The creation process selects entity type, brain architecture, body and sensors where applicable, input and output interfaces, and a design proposal for review before instantiation and validation.

AI-assisted creation follows the same identity discipline. An AI Architect may propose a complete design covering neural structure, body, memory, learning, motivation and behaviour regulation, training environment, data structures, resources, and executable training plan. Human review precedes creation. Generated modifications are represented as reviewable command sequences, versioned and reversible, with sandboxing, permissioned tool access, resource limits, data provenance, and experiment isolation. Automatic design assistance does not guarantee intelligence, consciousness, or successful self-improvement.

Lifecycle operations include training, development, evaluation, checkpointing, suspension, restoration, migration, branching, embodiment transition, archival, and termination. Each operation must state its effect on identity. Suspension and restoration preserve identity. Migration preserves identity if state, memory, history, and configuration are transferred and validated. Archival preserves the record and possibly a restorable state without a running instance. Termination ends the lifecycle but does not erase historical records needed for audit.

Checkpointing captures full state: neural state, synapses, random-number-generator state, body, environment, development, task, event queue, simulation clock, and configuration versions. Persistence uses versioned data contracts rather than direct serialisation of kernel internals. Reproducibility is graded according to sameness of build, hardware, and threading; cross-hardware numerical tolerance; and cross-implementation statistical comparison. Identity continuity across restore is therefore supported by recorded state, not by process survival.

Concurrency requires explicit rules. If one entity is run in two copies and both learn, their memories and histories diverge. They cannot both continue as the same entity without qualification. ADNL requires one realisation to be designated as the continuing entity, with others treated as branches, simulations, or read-only replicas, or requires a formal branch creating new identifiers. Silent duplication is prohibited.

## 4 Branching, Offspring, and Transfer

Branching creates a new entity from an existing entity at a recorded state. The branch receives a new identifier and lineage pointing to its parent. It may inherit brain state, memory, capability, body configuration, and interface permissions according to an explicit inheritance specification. After branching, histories diverge. The parent cannot claim the branch's later experience, and the branch cannot claim the parent's later experience, although both share the recorded pre-branch history.

Parent-offspring creation may involve selective inheritance, recombination of components, developmental restart, or variation for evolution. Offspring are new entities, not continuations of the parent, even when inheritance is extensive. Evolution operates over populations of entities and lineages. Success requires independent test sets, reproducible records, and baseline comparisons, not a single aggregate score. Regression detection and rollback remain available, but rollback does not falsify history.

Knowledge transfer moves specified information, skills, memories, or model components between entities. Transfer requires provenance and consent or governance appropriate to the deployment. It does not merge identities. Exporting a model from an entity and importing it into another transfers an artifact with origin recorded; it does not transfer the source entity's identity or full history unless a separate transfer operation explicitly does so. This distinction prevents copied weights from being misdescribed as a copied individual.

Identity migration moves an entity between hosts, storage systems, or runtime environments. Migration preserves identity only when identifier, state, memory, history, lineage, and configuration continuity are validated. If validation fails, the result is a branch, a restored copy, or a failed migration, not an assumed continuation. The record must say which.

## 5 Bidirectional Embodiment Transition

### 5.1 Principle

The central embodiment principle is that embodiment status is not a permanent attribute of identity. It is a system configuration that can be dynamically added, removed, or switched. The body may change; the entity should not therefore be reset. Embodiment is neither decoration nor a prerequisite for completeness. A non-embodied entity is a complete independent entity. An embodied entity is an entity whose architecture includes a body subsystem.

An Embodiment Transition System governs attachment, detachment, sensorimotor adaptation, memory compatibility, identity preservation, checkpointing, rollback, and capability revalidation. Advanced configurations include multiple body profiles, body switching, temporary embodiment, different morphologies, embodiment history, and shared-brain multi-body operation. Multiple bodies do not by themselves constitute multiple entities.

### 5.2 Attachment

Attachment creates or imports a body for a non-embodied entity, configures sensory and motor interfaces, establishes a closed loop, and trains sensorimotor adaptation. Identity, memory, learning history, and cognitive state are preserved. Prior abstract or linguistic knowledge may support adaptation, but sensorimotor mappings must be measured rather than assumed. New sensory channels and motor degrees of freedom are registered, and their relation to existing memory is recorded.

Attachment is a developmental event. The entity before attachment and the entity after attachment are the same entity under the transition record, but their capabilities differ. Capability claims must specify configuration. Skill demonstrated through a text interface does not automatically imply bodily skill, and bodily skill after adaptation cannot be credited solely to pre-attachment learning without controls.

### 5.3 Detachment

Detachment safely removes the body, disables or restructures embodiment-dependent control, and preserves brain, identity, persistent memory, and learning outcomes. Bodily experience is converted where possible into accessible historical or abstract representation. Action knowledge may remain available for reasoning, planning, teaching, or later re-embodiment without requiring execution by absent limbs. The system verifies that the entity remains operable without the body.

Detachment therefore creates a distinctive memory state. Some representations remain directly usable, some become historical, some become inaccessible until a compatible body returns, and some may be lost. The transition record classifies elements as preserved, transformed, inaccessible, or lost. Inaccessible is not identical to lost. This distinction matters for later reattachment and for honest capability reporting.

### 5.4 Validation protocol

Transition validation follows a sequential protocol: create a non-embodied entity; train through interfaces; attach a body; verify sensorimotor adaptation; detach the body; verify memory and identity continuity; attach a different body; verify adaptation and capability change. Throughout, the system records what was preserved, transformed, inaccessible, or lost, and how behaviour recovered. Checkpoints before and after transition support rollback if validation fails.

Body topology change follows a related migration protocol. Registry differences for joints, muscles, and sensors are computed; preservable physical state is mapped; new degrees of freedom receive explicit initialisation; neural motor mappings are rebound; sensory channels are added or removed; and checkpoint compatibility is declared. If compatibility cannot be maintained, a new lineage branch may be required. Editing a physics representation alone is not development and does not satisfy the protocol.

Table 2 summarises preservation expectations. Expectations are hypotheses for validation, not guarantees.

| System | Non-embodied to embodied | Embodied to non-embodied |
|---|---|---|
| Brain, memory, learning outcomes, identity history | Preserved and adapted | Preserved |
| Body structure | Created or imported | Detached or archived |
| Sensors and actuators | Created; adaptation trained | Disabled, retained as interface, or archived |
| Body-related memory | Used and adapted | Converted to accessible history or abstract representation |
| Capability | Revalidated in embodied configuration | Revalidated without body; inaccessible skills distinguished from lost skills |

## 6 Attribution and the Individual

Identity without attribution would still permit inflated claims. An entity may persist while most of its capability comes from an imported base, human-designed scaffolding, or external tools. ADNL therefore attaches attribution to capability claims. Base-model capability is inherited from an imported or pretrained model. Human design includes architecture, encodings, curricula, teachers, analytic controllers, prompts, and tool arrangements supplied by designers. Individual learning is measured change attributable to the entity's own training episodes relative to controls. Individual development is longer-horizon structural, memorial, bodily, and behavioural formation. External contribution is labelled separately.

This accounting clarifies the meaning of individual achievement. If two entities share a base model and one develops a skill through its own history while the other does not, the difference may be individual learning or development. If both possess the skill before any ADNL training, it is base capability. If a teacher controller performs the task during guidance, guided success is not autonomous success. Scaffolding may be developmentally legitimate, but it must be logged and withdrawn for autonomous evaluation.

The same discipline applies to AI-assisted design and evolution. A design proposed by an AI Architect is not evidence that the resulting entity designed itself. An evolved entity's improvement must be shown on independent tests against baselines. A hybrid entity using an external language model must not count that model's capability as its own developmental achievement.

## 7 Empirical Status and Limits

The independent entity is an architectural specification supported by early prototypes, not a mature population of long-lived artificial individuals. Phase 0 established a minimal neural-body-world closed loop with acceptance gates. Its confirmatory learning gate, Gate C, remains PARTIAL. Across 20 confirmatory seeds, median improvement was 10.7%, with a bootstrap 95% confidence interval of [3.9%, 25.5%]. The system outperformed a frozen control in 18 of 20 seeds and a stationary baseline in 15 of 20 seeds, missing the pre-set threshold of 16. Successes totalled 22 of 400. The post-training median distance was 0.272 m, compared with a stationary baseline of 0.304 m.

These results do not demonstrate reliable reaching, general intelligence, consciousness, or genuine emotion. Their relevance to identity is methodological: learning is attributed to a continuing system only through comparison with frozen and stationary controls under a frozen protocol, and the gate remains open when stability is insufficient. Future entity and transition prototypes must meet analogous standards. Preservation claims require pre-registered measures, controls, held-out conditions, and explicit classification of preserved, transformed, inaccessible, and lost state.

Scale is bounded by design. Small-scale CPU experimentation is a hard requirement. Larger target loads remain targets until measured on reference hardware. Human-brain-scale complete simulation is excluded from the ordinary-computer route. ADNL does not promise one-click creation of a new human-like intelligence, and automatic architecture generation must not be confused with automatic generation of an entity possessing long-term autonomous learning, stable memory, and generalisation.

## Discussion

The main risk in speaking of independent entities and identity is anthropomorphic inflation. ADNL controls that risk by operational definition. Identity is continuity of identifier, state, memory, history, lineage, and configuration under recorded rules. It is not evidence of subjective experience. Motivation, where implemented, is a valuation and control mechanism, not proof of felt desire. Memory is stored and retrieved state, not proof of autobiographical consciousness. Embodiment is a configuration, not a certificate of sentience.

A second risk is that entity language becomes a decorative renaming of agents or deployments. The concept earns its place only through consequences. In ADNL, entity identity determines persistence, branching, inheritance, transition, rollback, and attribution. It distinguishes shared models from shared individuality, copied artifacts from copied persons, tool access from learning, and body change from reset. Those distinctions affect implementation and evaluation.

A third risk is excessive continuity. Preserving identity through every change could conceal radical transformation. ADNL answers with versioned history, capability revalidation, and transition records. Continuity of identifier does not imply sameness of capability. An entity may remain itself while becoming more capable, less capable, embodied, disembodied, or differently interfaced. The history must make those changes visible.

Finally, independence raises governance questions. Persistent entities with memory, tools, and bodies require permissions, resource limits, sandboxing, data provenance, experiment isolation, human approval for high-impact changes, and rollback. Independence as an object-model property does not imply freedom from oversight. It implies that oversight has a definite subject whose history and capabilities can be audited.

## Conclusion

The Independent AI Entity is ADNL's primary created object: a persistent individual with identity, brain, optional embodiment and interfaces, memory, developmental history, and lineage. Models are components, instances are runtime realisations, and versions are lineage nodes. Branching and offspring create new entities with recorded ancestry. Knowledge transfer and model export do not merge or copy identity by default. Embodiment can be attached, detached, and switched under a measured transition protocol that distinguishes preserved, transformed, inaccessible, and lost elements.

This account makes artificial individuality precise without claiming consciousness or genuine emotion. It also makes capability attribution unavoidable: base-model capability, human design, individual learning, individual development, and external contribution remain separate. Current empirical evidence is early and Gate C remains PARTIAL. Within those limits, ADNL provides a disciplined foundation for studying entities that persist and develop over time.

## References

ADNL Studio Project. *ADNL Studio internal design documents, docs/01–12*. Internal technical reports, 2026-12-18. Including docs/11, AI Creator, Independent AI Entity and Bidirectional Embodiment Transition, and docs/12, Remediation ADNL-01 to ADNL-10.

ADNL Studio Project. *ADNL Studio STATUS*. Internal project status report, 2026-12-18.

ADNL Studio Project. *Phase 0 experiment reports and README*. Internal technical reports, 2026-12-18. Source of the Gate C confirmatory results cited in this paper.
