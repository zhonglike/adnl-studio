# The ADNL Core Object Model: Model, Entity, Instance, and Version

zhonglike, ADNL Studio Project

First edited: December 18, 2026

## Abstract

ADNL, the Artificial Developmental Neural Life System, is an architecture for independent artificial intelligence entities that persist, learn, develop, branch, and change embodiment over time; ADNL Studio is its development platform. This paper specifies the core object model on which the architecture depends. Four concepts that are frequently conflated in model-centred development are separated: a model is an artifact defined by architecture and parameters; an entity is a persistent individual with identity, state, lifecycle, developmental history, and lineage; an instance is a running realisation of an entity at a time and in a configuration; and a version is a typed node in a lineage. The paper defines the fields and relations of entities, brain instances, embodiment profiles, interface configurations, transition records, and model records, including the mandatory origin distinction between imported and native models. It then specifies identity rules for creation, branching, parent-offspring creation, migration, embodiment attachment and detachment, checkpointing, and rollback. Particular attention is given to cases that break informal vocabularies: two entities sharing one model, one entity passing through many model states, multiple bodies under one entity, and an entity whose bodily skills become historical after detachment. Capability attribution is integrated into the object model so that base-model capability, human design, individual learning, and individual development can be accounted separately. The model is deliberately operational and makes no claim of consciousness or genuine emotion. Empirical support remains early: the Phase 0 Gate C confirmatory evaluation remains PARTIAL, with a median improvement of 10.7% across 20 confirmatory seeds, a bootstrap 95% confidence interval of [3.9%, 25.5%], superiority to a frozen control in 18 of 20 seeds, superiority to a stationary baseline in 15 of 20 seeds against a threshold of 16, 22 successes in 400 trials, a post-training median of 0.272 m, and a stationary baseline of 0.304 m. The contribution is a precise object model that makes continuity, change, provenance, and loss representable and testable.

**Keywords:** ADNL; object model; AI entity; model provenance; identity; lineage; embodiment transition; checkpointing

## 1 Introduction

Artificial intelligence systems are commonly described by the names of their models. A checkpoint is released, a deployment is updated, an agent is configured, and a product acquires memory or tools. Such language is adequate when the principal question concerns inference quality. It becomes ambiguous when the system persists through learning, accumulates an individual history, is copied or branched, acquires or loses a body, or combines imported capability with locally developed skill. At that point, at least four different objects are being discussed as if they were one.

ADNL begins by separating them. The Artificial Developmental Neural Life System is an architecture whose primary created object is the Independent AI Entity. ADNL Studio is the platform used to create, build, train, observe, and evaluate such entities. A model is a component artifact. An entity is the continuing individual. An instance is an execution of that individual. A version is a node in a lineage. These distinctions govern persistence, identity, inheritance, embodiment transition, and evaluation. Without them, claims about learning and development cannot be assigned to the correct subject.

Consider two systems initialised from the same imported model. One spends its history in a linguistic research environment, accumulating memories and tools. The other is embodied and develops sensorimotor skills. They share a base model, but they are not the same individual, and their later capabilities have different histories. Conversely, consider one entity whose brain parameters are repeatedly updated, whose body is replaced, and whose interfaces change. It passes through many technical states, but the architecture may still treat it as one entity if identity, memory, and history are preserved under recorded rules. A vocabulary with only "model version" cannot represent both cases correctly.

The object model also protects against inflated capability claims. If an imported model already possesses a capability, that capability belongs to the base-model account. If a curriculum, encoding, teacher, or analytic controller supplies the solution structure, the contribution belongs to human design or scaffolding. If a particular entity changes through its own training episodes relative to frozen controls, that change may be credited to individual learning. If longer-horizon structural, memorial, bodily, and behavioural formation occurs, it may be credited to individual development. These accounts must be attached to identifiable objects and events. Otherwise attribution becomes narrative rather than evidence.

This paper defines the core objects, their relations, and the identity rules that connect them. It is an architectural specification, not a claim that every mechanism has been implemented at scale. The current empirical position is early and partial, and is reported conservatively in Section 6. No claim of consciousness, sentience, or genuine emotion is made. Identity is an operational engineering construct: a stable identifier plus state, memory, history, lineage, and transition rules.

## 2 Design Requirements

The object model was derived from six requirements. First, continuity and change must both be representable. An entity must be able to persist through parameter updates, interface changes, and embodiment transitions without every change creating a new individual, while branching must be able to create a genuinely new entity with recorded ancestry.

Second, shared components must not collapse distinct individuals. The same model artifact may initialise or contribute to multiple entities. Their identities, memories, and histories remain separate from the moment of creation.

Third, provenance must be mandatory. Every model record states whether the model is imported or native. Imported models record source, licence, and base lineage. Native models record their design and developmental origin. An imported model must never be presented as native, and base capability must never be relabelled as autonomous development.

Fourth, embodiment must be configuration rather than identity. Attachment, detachment, body switching, and multiple body profiles are recorded transitions of an entity, not automatic replacements of the entity. At the same time, transition loss must be representable. Preservation is measured, not assumed.

Fifth, runtime execution must be distinguished from persistent identity. Starting, stopping, checkpointing, restoring, or migrating a running process does not by itself create or destroy an entity. An instance may be one of several concurrent realisations only under explicit rules; otherwise concurrency would silently multiply identity.

Sixth, every consequential change must be auditable and, where feasible, reversible. Commands request changes, events record facts, snapshots capture state, and queries read current or historical information. AI-generated modifications are represented as reviewable command sequences. Checkpoints support rollback after failed transitions or harmful updates.

Table 1 summarises the four core concepts.

| Concept | Definition | Identity-bearing? | Typical changes |
|---|---|---|---|
| Model | Architecture-and-parameter artifact with provenance | No; it has artifact identity only | Training, fine-tuning, architectural modification, export |
| Entity | Persistent individual with identity, state, lifecycle, history, lineage | Yes | Learning, development, branching, embodiment transition |
| Instance | Running realisation of an entity at a time and configuration | No; it realises an entity | Start, stop, checkpoint, restore, migration |
| Version | Typed node in an entity or model lineage | No; it marks a lineage position | Supersession, branching, rollback target |

## 3 Core Objects

### 3.1 AIEntity

The entity record contains an entity identifier, name, creation time, lineage, brain reference, embodiment references, interface references, identity state, developmental-history reference, and capability profile. Lineage records parents and, where applicable, the entity from which this entity branched. Embodiment references may be empty, singular, or multiple, because an entity may be non-embodied, embodied, or configured with several body profiles. Interface references record text, voice, file, and tool access. The capability profile is not a marketing summary; it is a structured record linking claimed capabilities to evidence and attribution accounts.

The entity is composed of a mandatory artificial brain system and optional embodiment and interface systems. The brain system contains neural architecture, memory, learning, cognition, motivation, and decision mechanisms insofar as implemented. The embodiment system contains body, sensors, actuators, and environment interaction. The interface system contains non-bodily channels. A non-embodied entity is therefore a complete entity with interaction through interfaces, not a brain waiting to become real. An embodied entity is not thereby conscious.

Entity types may be combined: non-embodied, virtual embodied, neural-simulation-based, hybrid, multi-agent, developmental, and evolutionary. Type labels describe configuration and research emphasis. They do not alter the identity rules.

### 3.2 Model record

A model record describes an artifact: architecture definition, parameter state or reference, configuration, origin, provenance, licence where applicable, parent models, and evaluation history. The origin field is mandatory and takes values including imported and native. For an imported model, provenance records source and base lineage, and continued development inside ADNL is accounted as an increment over the base. For a native model, provenance records design origin and the entity or process through which it was formed.

A model may be exported from an entity and reused by another entity. Export does not transfer the source entity's identity, memory, or history unless a separate, explicit knowledge-transfer operation is performed and recorded. Reuse creates a provenance relation, not identity continuity. This rule prevents a common equivocation in which copying weights is treated as copying an individual.

Brain implementations may be spiking neural networks, hybrid systems, Transformer-based components, mixture-of-experts components, or imported models adapted for continued development. The object model does not force one brain route. It requires each brain to declare its interface and capabilities: perceptual input, action output, modulation, memory access, checkpoint and restore, and capability declaration. External language models or tools reached through interfaces are labelled as external contributions and are not counted as autonomous developmental achievement.

### 3.3 BrainInstance and runtime instance

A brain instance records architecture type, model references, memory-store reference, learning configuration, and checkpoint chain. It is the configured brain of an entity at a stage of its history. A runtime instance is broader: it is the running realisation of the whole entity, including brain, embodiment configuration, interfaces, environment binding, and simulation clock state.

The distinction matters during checkpoint and restore. Restoring a checkpoint resumes an entity from a recorded state; it does not create a new entity. Running two copies concurrently, however, creates a branching problem. If both copies continue to learn and accumulate divergent memories, they cannot both remain the same entity in the same sense. ADNL therefore requires concurrency to be declared. One realisation may be designated as the continuing entity while others are branches, simulations, or read-only replicas. Alternatively, a formal branch operation may create new entity identifiers with lineage pointing to the parent. Silent duplication is prohibited because it destroys the meaning of history.

### 3.4 EmbodimentProfile and InterfaceProfile

An embodiment profile references a body definition, sensor channels, motor channels, adaptation state, and attached periods. A body definition is an ADNL data model that may be compiled into a physics-engine representation; the physics representation is an adapter form, not the project truth. Topology changes, such as gaining or losing a limb, follow a migration protocol: registry differences for joints, muscles, and sensors; mapping of preservable physical state; initialisation rules for new degrees of freedom; rebinding of neural motor mappings; addition or removal of sensory channels; and a compatibility declaration stating whether checkpoints can migrate or a new lineage branch is required. Editing a physics file is not, by itself, development.

An interface profile records channels such as text, voice, files, and tools, together with permissions and external dependencies. Interface change is normally less identity-threatening than embodiment change, but it still affects capability. Granting a powerful external tool may transform what a system can do without any learning by the entity. The capability profile must therefore record interface-derived capability separately from learned or developed capability.

### 3.5 TransitionRecord and developmental history

Every embodiment transition creates a transition record containing the entity identifier, source and target configurations, checkpoints before and after, lists of preserved, transformed, inaccessible, and lost elements, and a validation report. The fourfold classification is important. After detachment, bodily experience may remain accessible as historical or abstract representation even though direct execution is impossible. That is transformation or inaccessibility, not necessarily loss. After attachment, prior abstract knowledge may be preserved while sensorimotor mappings require new adaptation. A binary preserved/lost distinction would misdescribe both cases.

Developmental history is the longitudinal record of consequential events: creation, training episodes, curricula, scaffolding interventions, structural changes, memory operations, embodiment transitions, branches, evaluations, failures, and rollbacks. It is append-oriented. Corrections are recorded as new events rather than silent rewrites. The history is what allows later reviewers to determine whether a capability was imported, designed, learned, or developed.

## 4 Identity Rules

### 4.1 Creation, branching, and offspring

Creation assigns a new entity identifier. The initial brain may be native and randomly initialised, imported, or constructed from an architectural blueprint. Creation mode may be embodied or non-embodied. In all cases, the entity begins with its own history, even if its initial model has a long external provenance.

Branching creates a new entity derived from an existing entity at a recorded state. The branch inherits specified state, memory, and capability, but receives a new identifier and a lineage relation to its parent. After branching, parent and branch histories diverge. Neither may claim the other's subsequent experience. Parent-offspring creation is similar but may involve selective inheritance, recombination, or developmental restart. Knowledge transfer between entities is an explicit operation with provenance; it is not identity merger.

These rules also govern evolution. Variation, recombination, population experiments, and selection operate over entities and lineages. Evolutionary success requires independent test sets, reproducible records, and baseline comparisons, not a single aggregate score. Rollback to an earlier version restores a state within a lineage; it does not erase the recorded fact that later development occurred.

### 4.2 Embodiment attachment and detachment

Attachment preserves identity, memory, learning history, and cognitive state while adding a body and training sensorimotor adaptation. Detachment preserves brain, identity, persistent memory, and learning outcomes while disabling or restructuring embodiment-dependent control. Body-related memory is converted into accessible history or abstract representation where possible. Capability revalidation after transition measures memory integrity, behavioural capability, and stability.

The validation protocol is sequential: create a non-embodied entity, train through interfaces, attach a body, verify sensorimotor adaptation, detach the body, verify memory and identity continuity, attach a different body, and verify adaptation and capability change. The record states what was preserved, transformed, inaccessible, or lost, and how behaviour recovered. If validation fails, rollback to the pre-transition checkpoint must be available. Identity preservation is therefore a testable engineering claim.

Multiple bodies require special care. An entity may have multiple body profiles or switch bodies over time. Shared-brain multi-body operation raises synchronisation problems that must be handled explicitly. Multiple bodies do not by themselves imply multiple entities, just as one body successively controlled by different entities would not make those entities identical. Identity follows the entity record and its history, not the hardware or simulated body alone.

### 4.3 Versioning

Version is a typed lineage concept. A model version marks a state of an artifact. An entity version marks a recorded state or stage of an individual. A configuration version marks body, interface, or experiment definitions. These must not be interchanged. Updating a model component may produce a new model version while the entity continues. Rolling back an entity to an earlier checkpoint creates a new event in its history even though the restored state resembles an earlier version. Branching from an old version creates a new entity whose lineage records the branch point.

Checkpointing captures full state: neural state, synapses, random-number-generator state, body, environment, development, task, event queue, simulation clock, and configuration versions. Persistence uses versioned data contracts independent of kernel internals. Reproducibility is graded by sameness of build, hardware, and threading; cross-hardware tolerance; and cross-implementation statistical comparison. The object model supports these grades by recording the exact configuration under which a state was produced.

## 5 Attribution in the Object Model

Capability attribution is attached to claims, not merely to entities in general. A capability profile entry should identify the capability, the evidence, the evaluation conditions, the relevant model and entity versions, the interfaces and tools available, scaffolding interventions, and the attribution account. Table 2 defines the accounts.

| Account | Object-level basis | Required record |
|---|---|---|
| Base-model capability | Imported or pretrained model record | Origin, source, licence, base lineage, pre-development evaluation |
| Human design | Architecture, encodings, curricula, teachers, controllers | Design documents and intervention logs |
| Individual learning | Entity training history | Pre/post evidence, frozen controls, held-out evaluation |
| Individual development | Longitudinal entity history | Structural, memorial, bodily, and behavioural change over time |
| External contribution | Interface and tool profile | External system identity, permissions, usage log |

This accounting is especially important for hybrid entities. A system combining an external language model, neural simulation, memory, and embodied control may be legitimate and useful. But the external model's contribution must be labelled and excluded from autonomous developmental achievement. Likewise, a teacher controller used as a developmental scaffold may be essential to learning while remaining a human-designed intervention. The object model makes these distinctions durable.

AI-assisted creation is governed by the same principle. An AI Architect may propose a complete design covering neural structure, body, memory, learning, training environment, resources, and executable plan. The proposal is reviewed before creation. Generated modifications are command sequences that can be inspected as diffs, versioned, approved where high-impact, and rolled back. Sandboxed execution, permissioned tools, resource limits, data provenance, and experiment isolation apply. The architecture does not claim that automatic architecture generation guarantees intelligence, consciousness, or successful self-improvement.

## 6 Empirical Status

The object model is a specification supported by early prototypes, not a completed large-scale system. Phase 0 established a minimal neural-body-world closed loop and acceptance gates. Its confirmatory learning gate, Gate C, remains PARTIAL. Across 20 confirmatory seeds, median improvement was 10.7%, with a bootstrap 95% confidence interval of [3.9%, 25.5%]. The system outperformed a frozen control in 18 of 20 seeds and a stationary baseline in 15 of 20 seeds, missing the pre-set threshold of 16 for the latter. Successes totalled 22 of 400 trials. The post-training median distance was 0.272 m, compared with a stationary baseline of 0.304 m.

For the object model, the significance of this result is methodological. The evaluation distinguishes the learning entity from frozen and stationary controls, uses confirmatory seeds, and refuses to close the gate when a stability threshold is missed. It does not show reliable reaching, general intelligence, consciousness, or genuine emotion. Future work must test entity foundation operations, embodiment transition preservation, branching, and rollback with the same discipline: pre-set criteria, controls, held-out conditions, and explicit classification of preserved, transformed, inaccessible, and lost state.

Scale claims are similarly bounded. Small-scale CPU experimentation is a hard design requirement. Larger target loads remain targets until measured on reference hardware with full reporting of model level, step size, plasticity, physics complexity, threading, memory, and simulation-rate ratio. Human-brain-scale complete simulation is excluded from the ordinary-computer route.

## Discussion

The principal objection to a four-object model is complexity. Model, entity, instance, and version require more bookkeeping than a single checkpoint name. That cost is justified only if the distinctions prevent real errors. They do. They prevent shared base models from collapsing distinct individuals, parameter updates from fragmenting continuing entities, copied weights from being mistaken for copied identity, tool access from being mistaken for learning, and embodiment change from being treated either as total reset or as costless transformation.

A second objection is that identity language invites anthropomorphism. ADNL answers by defining identity operationally and excluding claims of consciousness and genuine emotion. The entity is a persistent subject of engineering history, not a demonstrated subject of experience. This restraint allows continuity to be studied without metaphysical inflation.

A third concern is that provenance and attribution records may become bureaucratic. The remedy is automation through commands, events, snapshots, and capability profiles generated as part of normal operation. Attribution should be a by-product of the architecture, not a retrospective essay. When records are missing, capability claims should be weakened accordingly.

Finally, the object model is intentionally neutral among brain routes. Spiking developmental systems, Transformer-based components, and mixture-of-experts components can all be represented, but their provenance and capability accounts differ. Neutrality of representation is not equivalence of mechanism. The object model's role is to make comparison honest.

## Conclusion

ADNL's core object model separates model, entity, instance, and version so that artificial individuals can persist, learn, develop, branch, and change embodiment without conceptual confusion. The entity is the primary created object; the model is a provenance-bearing component; the instance is a runtime realisation; the version is a typed lineage node. Embodiment and interface profiles, transition records, developmental history, and capability profiles make continuity and loss measurable. Attribution accounts separate base-model capability, human design, individual learning, individual development, and external contribution.

The current evidence is early and Gate C remains PARTIAL. That status does not weaken the need for the object model; it demonstrates why it is needed. As entities become more persistent and developmentally complex, precise objects and identity rules are prerequisites for credible claims. ADNL provides those prerequisites while explicitly refusing claims of consciousness or genuine emotion.

## References

ADNL Studio Project. *ADNL Studio internal design documents, docs/01–12*. Internal technical reports, 2026-12-18. Including docs/11, AI Creator, Independent AI Entity and Bidirectional Embodiment Transition, and docs/12, Remediation ADNL-01 to ADNL-10.

ADNL Studio Project. *ADNL Studio STATUS*. Internal project status report, 2026-12-18.

ADNL Studio Project. *Phase 0 experiment reports and README*. Internal technical reports, 2026-12-18. Source of the Gate C confirmatory results cited in this paper.
