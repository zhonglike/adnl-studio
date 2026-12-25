# ADNL and Brain Routes: Transformer, Mixture-of-Experts, and Spiking Developmental Systems

zhonglike, ADNL Studio Project

First edited: December 18, 2026

## Abstract

ADNL, the Artificial Developmental Neural Life System, is an architecture for independent artificial intelligence entities; ADNL Studio is the development platform for creating, developing, training, observing, and evaluating those entities. ADNL is therefore not a rival neural-network architecture in the same category as a Transformer, a mixture-of-experts model, or a spiking neural network. It is the entity, identity, development, embodiment, provenance, and evaluation framework within which different brain routes can be instantiated and compared. This paper compares three brain routes supported by the architecture: Transformer-based components, mixture-of-experts components, and native spiking developmental systems based on neurons such as leaky integrate-and-fire models and plasticity rules. The comparison uses architectural criteria rather than benchmark claims: origin and provenance, capability attribution, learning mechanism, memory, embodiment integration, temporal structure, reproducibility, scale and hardware assumptions, and suitability for developmental study. Transformer and mixture-of-experts routes may enter ADNL either as imported models for continued development or as architectural blueprints constructed and trained within the platform. Their pretrained or designed capability must be accounted separately from individual learning and development. The spiking route forms capability through experience, plasticity, and staged development, but currently offers far weaker demonstrated capability. The only confirmatory experimental result cited is the Phase 0 Gate C evaluation, which remains PARTIAL: across 20 confirmatory seeds, median improvement was 10.7% with a bootstrap 95% confidence interval of [3.9%, 25.5%], superiority to a frozen control occurred in 18 of 20 seeds, superiority to a stationary baseline occurred in 15 of 20 seeds against a threshold of 16, successes were 22 of 400, the post-training median was 0.272 m, and the stationary baseline was 0.304 m. ADNL makes no claim of consciousness or genuine emotion on any route. Its contribution is a common framework in which heterogeneous brains can belong to persistent entities without confusing imported capability, human design, individual learning, and individual development.

**Keywords:** ADNL; Transformer; mixture of experts; spiking neural network; developmental learning; embodiment; provenance; capability attribution

## 1 Introduction

Comparisons among artificial intelligence architectures often proceed as if every proposal occupied the same conceptual level. A Transformer is a model architecture. A mixture-of-experts system is a model architecture and routing strategy. A spiking neural network is a class of neural models with discrete events and temporal dynamics. ADNL, the Artificial Developmental Neural Life System, is different in kind: it is an architecture for persistent artificial entities, their brains, optional bodies and interfaces, developmental histories, lineages, and evaluation. ADNL Studio is the development platform implementing that architecture. To ask whether ADNL "beats" a Transformer is therefore a category error. The proper question is how Transformer, mixture-of-experts, and spiking developmental brains behave when placed inside the ADNL entity framework, and what each route contributes or obscures.

This distinction was clarified during the project's design evolution. ADNL Studio is a development platform, not a Transformer-style model. At the same time, the platform supports brain components based on Transformer and mixture-of-experts architectures, whether imported for continued development or constructed from an architectural blueprint. It also supports a native developmental route based on spiking neurons, plasticity, memory, and cognitive systems, in which capability is formed through development and training rather than inherited from pretrained weights. These routes coexist in one entity framework, with capability sources accounted separately.

The coexistence is deliberate. A platform restricted to imported large models would be unable to study development from scratch. A platform restricted to small spiking systems would ignore the practical capability and research value of modern sequence and sparse-routing architectures. A platform that mixed them without provenance would produce uninterpretable claims. ADNL instead requires every brain component to declare its origin, interface, and capabilities, and every capability claim to be assigned to base-model capability, human design, individual learning, individual development, or an explicitly labelled external contribution.

This paper compares the three routes under common architectural criteria. It does not present new benchmark results for Transformer or mixture-of-experts systems, and it does not invent comparative performance data. The empirical evidence available to the project concerns a small spiking developmental prototype whose confirmatory learning gate remains PARTIAL. That asymmetry is itself informative: the native route is scientifically central to ADNL's developmental questions but empirically immature, whereas imported routes may bring substantial capability whose origin lies outside the entity's own development.

No route confers consciousness or genuine emotion. Embodiment does not change that conclusion. The paper uses identity in an operational sense: a persistent entity identifier with state, memory, history, lineage, and transition rules. The comparison concerns engineering and scientific properties, not metaphysical status.

## 2 The Common ADNL Frame

### 2.1 Entity before brain route

An ADNL entity has a mandatory artificial brain system and optional embodiment and interface systems. The brain contains neural architecture, memory, learning, cognition, motivation, and decision mechanisms insofar as implemented. The embodiment system contains body, sensors, actuators, and environment interaction. The interface system contains text, voice, file, and tool channels. A model is a component artifact; an entity is the persistent individual; an instance is a running realisation; a version is a typed lineage node. Brain route choice does not alter these distinctions.

Two entities may share the same base model and diverge through different memories and histories. One entity may change brain components, bodies, or interfaces while preserving identity under recorded transition rules. A model exported from one entity and reused by another transfers an artifact, not identity. These rules apply equally whether the brain is spiking, Transformer-based, or mixture-of-experts-based.

### 2.2 Brain interface

Replaceable brains require a unified interface. Each brain declares perceptual input ports, action output ports, modulation ports, memory read and write access, checkpoint and restore behaviour, and capability declarations. The interface must also expose learning state and intervention points sufficiently for attribution. If a brain cannot state what was imported, what is plastic, what memory it owns, and what external systems it calls, it cannot support credible developmental claims inside ADNL.

The platform separates a simulation core that owns truth from studio tools, adapters, persistence, and extensions. Tools and AI-assisted designers operate through validated commands; events record facts; snapshots capture state; queries read current or historical information. A unified simulation clock coordinates subsystems operating at different rates. These mechanisms are route-independent. They allow a spiking brain with millisecond dynamics, a Transformer component invoked at discrete decision points, and a body simulated at physical rates to coexist without wall-clock confusion, provided that rates, latencies, and precision choices are declared in the experiment definition.

### 2.3 Two development routes

Route A imports an existing model for continued development. The model is registered with origin, source, licence, and base lineage. It may be fine-tuned, architecturally modified, given memory, connected to sensors and actuators, embodied, branched, or evolved. The increment produced inside ADNL is accounted separately from base capability.

Route B constructs a system from scratch. In the native developmental form, a spiking architecture is randomly initialised and capability forms through experience and plasticity. In blueprint form, a Transformer or mixture-of-experts architecture may be constructed and trained within the platform. "From scratch" therefore describes provenance and training history, not a single neural mechanism. What matters is whether capability was inherited, designed, learned by the individual, or formed through longer development.

## 3 Transformer-Based Brain Route

A Transformer brain component brings sequence modelling, attention over context, and, when imported, capability acquired through large-scale pretraining. Inside ADNL, such a component may serve as a linguistic, reasoning, planning, or perception subsystem, or as the principal brain of a non-embodied entity. It may also participate in a hybrid entity with neural simulation, memory, and embodied control. The architectural question is not whether attention is permitted. It is how the component's origin, context, memory, learning, and external dependencies are represented.

The principal strength of the imported Transformer route is immediate capability. An entity can begin with linguistic and knowledge-based competence that a small developmental system cannot presently approach. Continued development can then focus on individualisation: persistent memory, tool use, embodiment, curriculum, preference formation, and task-specific adaptation. For research on identity continuity, branching, memory compatibility, and embodiment transition, a capable base may allow those mechanisms to be studied without waiting for basic language competence to develop from scratch.

The corresponding risk is attribution failure. If an imported model already answers questions, plans, or writes code, those abilities belong to the base-model account. Human-designed prompts, scaffolds, retrieval systems, and tool arrangements belong to human design or external contribution. Only measured change attributable to the entity's own episodes can be credited to individual learning, and only longer-horizon formation can be credited to development. Without pre-development evaluation and frozen or ablated controls, an ADNL entity built on a strong base could appear developmentally impressive while having learned little itself.

Temporal and embodied integration also require care. A Transformer component typically operates over discrete tokens or events, whereas a body requires continuous or high-rate sensorimotor loops. ADNL can place the Transformer at a slower cognitive rate while lower-level controllers handle fast dynamics, but then the division of labour must be explicit. If an analytic controller, reflex system, or spiking subsystem stabilises the body, its contribution belongs in the design account. Latency, context truncation, and invocation frequency are architectural parameters, not implementation details.

Memory presents a similar issue. Context window content is not automatically persistent individual memory. ADNL requires memory stores, consolidation rules, retrieval provenance, and deletion or revision mechanisms to be represented explicitly. Otherwise an entity's apparent continuity may depend on an unrecorded prompt history. Checkpointing must capture the state that actually determines future behaviour, including relevant memory and configuration versions.

## 4 Mixture-of-Experts Brain Route

A mixture-of-experts component routes inputs to subsets of expert subnetworks. Inside ADNL, experts might specialise by modality, task, body configuration, developmental stage, or cognitive function. Routing could be learned, designed, or developmentally formed. As with Transformers, mixture-of-experts models may be imported for continued development or constructed from a blueprint.

The attraction of this route is structured capacity. Sparse activation can provide a large parameter pool without activating all parameters for every input, and expert specialisation offers a natural representation for modular skills. In an embodied entity, different experts might support different bodies or sensorimotor regimes. In a non-embodied entity, experts might support language, mathematics, planning, or tool use. Branching and evolution could operate over experts, routers, or whole entities, provided lineage records make inheritance explicit.

The risks mirror the strengths. Expert specialisation may be inherited from pretraining, imposed by human design, or formed through individual development; these are different claims requiring different evidence. Router behaviour may conceal which components actually produced a capability. If experts are added, removed, or replaced during embodiment transition, preserved and lost capability must be measured rather than inferred from parameter counts. A larger sparse model is not automatically a more developed entity.

Mixture-of-experts systems also complicate reproducibility and resource accounting. Reports must state total and active parameters, routing policy, expert placement, numerical precision, and hardware assumptions. ADNL's small-scale CPU requirement remains relevant: a route that can only run on specialised large-scale infrastructure may still be studied as an imported component, but it cannot define the platform's baseline. Ordinary-computer experimentation must remain possible for the core developmental programme.

Attribution requires expert-level provenance where feasible. If an imported expert supplies a skill, that skill is base capability. If a router is hand-designed to select a teacher or analytic controller, that is human design. If routing changes through the entity's own experience relative to controls, individual learning may be claimed. If expert structure itself forms, splits, or reorganises over a longer history, a developmental claim may be considered. The object model must record these events.

## 5 Spiking Developmental Route

The native spiking route is the route most directly aligned with ADNL's developmental research questions. Neurons such as leaky integrate-and-fire units communicate through spikes, synapses change through plasticity rules, and behaviour emerges from a closed loop among brain, body, and environment. Learning mechanisms may include Hebbian and spike-timing-dependent plasticity, short-term plasticity, homeostatic regulation, three-factor rules, and structural plasticity, introduced in stages and validated at equation level. Fidelity is graded from rate-based approximations through point-neuron models to more detailed biophysical models. Visual morphology must not be confused with electrophysiological fidelity.

The scientific value of this route is that capability formation can be observed from an initially incompetent state. Scaffolding, curriculum, teacher guidance, and analytic controllers can be introduced as explicit developmental interventions and then withdrawn. Frozen-learning controls, sensory disconnection, motor disconnection, stationary baselines, and held-out conditions can separate learned change from designed structure. Embodiment is native to the research programme: sensory encoding, motor decoding, reflexes, body topology, and transition can be studied as parts of one developing system.

The weakness is demonstrated capability and stability. Small spiking systems are difficult to train, sensitive to encoding and hyperparameters, and prone to seed variance. Plasticity that produces measurable change may not produce reliable skill. ADNL therefore treats the spiking route as a research programme under gate discipline, not as a presently superior general intelligence architecture.

The confirmatory evidence is narrow. In the Phase 0 Gate C evaluation, across 20 confirmatory seeds, median improvement was 10.7% with a bootstrap 95% confidence interval of [3.9%, 25.5%]. The system outperformed a frozen control in 18 of 20 seeds and a stationary baseline in 15 of 20 seeds, missing the pre-set threshold of 16. Successes were 22 of 400. The post-training median distance was 0.272 m against a stationary baseline of 0.304 m. Gate C therefore remains PARTIAL: a learning effect was confirmed in median terms, but stability was insufficient to close the gate. No claim of reliable reaching, consciousness, or genuine emotion follows.

Scale discipline is essential. Target loads for real-time closed-loop experimentation remain targets until measured on reference hardware. Reports must include neuron and synapse counts, model level, step size, plasticity, physics complexity, threading, memory, and simulation-rate ratio. Human-brain-scale complete simulation is excluded from the ordinary-computer route. Brain-scale state estimates are order-of-magnitude background with explicit assumptions, not promises.

## 6 Comparative Analysis

Table 1 compares the routes under ADNL criteria. The table is architectural, not a benchmark ranking.

| Criterion | Transformer route | Mixture-of-experts route | Spiking developmental route |
|---|---|---|---|
| Typical origin | Imported pretrained model or blueprint trained in platform | Imported sparse model or blueprint with designed or learned routing | Native random initialisation and developmental formation |
| Immediate capability | Potentially high when imported | Potentially high and modular when imported | Initially low; formed through experience |
| Main attribution risk | Base capability mistaken for individual development | Inherited expert skill or router design mistaken for formed specialisation | Scaffolding or encoding mistaken for autonomous learning |
| Learning focus | Adaptation, memory individualisation, embodiment integration | Expert and router adaptation, modular skill formation | Plasticity, sensorimotor formation, staged development |
| Temporal structure | Discrete context and invocation; fast loops need lower controllers | Discrete routing over events; fast loops need lower controllers | Event-based neural dynamics suited to closed loops |
| Embodiment integration | Requires explicit rate, latency, and controller division | Experts may map to bodies or regimes; transition must be measured | Body, sensors, motors, and plasticity studied together |
| Reproducibility burden | Context, memory, prompts, tools, and base version must be captured | Router, active experts, placement, and precision must be captured | Seeds, spike dynamics, plasticity state, and full checkpoint required |
| Hardware posture | Imported forms may exceed CPU baseline; must be declared | Sparse capacity may still exceed CPU baseline; active cost must be reported | Designed for small-scale CPU closed loops |
| Developmental value | Studies continuity and adaptation of a capable individual | Studies modularity, inheritance, and expert formation | Studies formation of capability from incompetence |

The comparison shows complementarity rather than a single winner. Transformer components are strongest where language, knowledge, and planning are required immediately. Mixture-of-experts components are attractive where modular capacity and specialisation are central. Spiking developmental systems are strongest where the research question is how capability, body, and memory form together over time. Hybrid entities may combine them, but hybridisation increases attribution obligations. Every subsystem and external call must be labelled.

A further difference concerns failure modes. Transformer-based entities may fail through context loss, unrecorded prompt dependence, tool misuse, or confident inherited behaviour that the individual never learned. Mixture-of-experts entities may fail through router collapse, expert imbalance, opaque specialisation, or transition loss when experts are replaced. Spiking entities may fail through instability, weak learning signals, encoding bottlenecks, and seed variance. ADNL evaluation must be route-specific while preserving common gates: controls, held-out conditions, reproducibility records, and pre-set thresholds.

Governance also differs in emphasis. Imported routes require licence and provenance review. Blueprint routes require training-data and resource accounting. Native routes require scaffolding logs and plasticity validation. AI-assisted design across all routes must produce reviewable proposals and command sequences, with sandboxing, permissions, resource limits, and rollback. Automatic architecture generation does not guarantee intelligence, consciousness, or successful self-improvement.

## Discussion

The most important consequence of the ADNL frame is that brain-route pluralism does not imply claim pluralism. A capability claim must always answer four questions. What object possesses the capability: model, entity, instance, or external system? Where did it originate: base model, human design, individual learning, or individual development? Under what embodiment, interface, tool, and scaffolding conditions was it measured? Against what controls and thresholds was it judged? If those questions cannot be answered, the claim should be weakened.

This discipline also clarifies the role of embodiment. Attaching a Transformer-based entity to a body does not make its linguistic capability developmental, nor does detaching a spiking entity erase its history. Embodiment transition records preserved, transformed, inaccessible, and lost elements, followed by capability revalidation. Body change is an event in an entity's history, not a metaphysical transformation.

There is a risk that supporting imported Transformer and mixture-of-experts brains will draw the platform away from developmental research toward ordinary model deployment. The safeguard is architectural: imported capability is welcome as a component but cannot satisfy developmental gates by itself. Conversely, there is a risk that commitment to native spiking development becomes purism that ignores useful capability. The safeguard is pluralism under accounting. ADNL does not need to choose between studying development and using capable components; it needs to prevent each from masquerading as the other.

Future work should therefore proceed on parallel tracks. The spiking route requires stabilisation and failure-trajectory analysis without moving the Gate C threshold after the fact. Imported routes require integration studies in which memory, embodiment, branching, and transition are measured against pre-development baselines. Mixture-of-experts work requires expert and router provenance. Across all routes, entity foundation, transition protocol, checkpointing, and capability profiles must mature together.

## Conclusion

ADNL is not a Transformer, mixture-of-experts model, or spiking network. It is the architecture of persistent entities within which those brain routes can be created, imported, developed, embodied, branched, and evaluated. Transformer components offer immediate sequence and language capability but carry severe attribution risks when imported. Mixture-of-experts components offer modular sparse capacity but require expert and router provenance. Spiking developmental systems offer the clearest path to studying capability formation from incompetence but remain empirically weak and unstable, as shown by the PARTIAL Gate C result.

The value of the common frame is honesty about origin and change. Base-model capability, human design, individual learning, and individual development remain separate accounts on every route. Embodiment is configuration, identity is operational continuity, and no route supports a claim of consciousness or genuine emotion. Within those bounds, ADNL allows heterogeneous brains to be compared as parts of developing individuals rather than as incomparable demonstrations.

## References

ADNL Studio Project. *ADNL Studio internal design documents, docs/01–12*. Internal technical reports, 2026-12-18. Including docs/11, AI Creator, Independent AI Entity and Bidirectional Embodiment Transition, and docs/12, Remediation ADNL-01 to ADNL-10.

ADNL Studio Project. *ADNL Studio STATUS*. Internal project status report, 2026-12-18.

ADNL Studio Project. *Phase 0 experiment reports and README*. Internal technical reports, 2026-12-18. Source of the Gate C confirmatory results cited in this paper.
