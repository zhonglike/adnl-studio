# An Experiment Validation Framework for Developmental Artificial Individuals

**Author:** zhonglike, ADNL Studio Project

First edited: December 18, 2026

**Date:** 2026-12-18

## Abstract

Claims about development are unusually easy to overstate. A system that improves during guided practice may have learned, may have been carried by its teacher, may have exploited a leak between training and evaluation conditions, or may simply be one favourable random seed presented as a result. The Artificial Developmental Neural Life System (ADNL) — an architecture for artificial individuals whose capabilities form through development, implemented by the ADNL Studio platform — therefore treats validation as part of the architecture rather than as reporting etiquette. This paper describes the experiment validation framework used to decide what ADNL results mean. The framework combines frozen experiment definitions, mandatory control conditions (frozen plasticity, disconnected sensation, disconnected motor decoding, and a stationary baseline), non-neural reference controllers treated as upper bounds rather than achievements, staged acceptance gates that separate mechanical closure, neural closure, and learning, reproducibility levels matched to what each comparison can honestly claim, confirmatory protocols with held-out seeds and pre-registered thresholds, and a strict status vocabulary that distinguishes implemented, prototype-closed, partial, not verified, and not measured. Capability attribution accounting runs through every stage: imported model components, teacher scaffolding, and external tool or language-model participation are recorded separately and never counted as autonomous development. We illustrate the framework with its first full application, the Phase 0 learning gate, whose confirmatory outcome was PARTIAL — a real, statistically supported learning effect that failed a pre-registered stability threshold by one seed and was therefore not closed. The framework's purpose is precisely to make such outcomes reportable without embarrassment and impossible to inflate. Nothing in the framework supports claims of consciousness or genuine emotion; it validates functional behaviour and its causes, and no more.

**Keywords:** ADNL; experiment validation; developmental learning; control conditions; acceptance gates; reproducibility; confirmatory protocol; capability attribution

## 1 Introduction

A developmental system makes a stronger claim than a static model. It does not merely assert that a function is computed; it asserts that a capability *formed* through an individual's history — that plasticity, embodiment, and experience caused behaviour that was not present before and would not be present without them. Every part of that assertion can fail independently. The behaviour may not exist. It may exist but predate the developmental period. It may depend on a teacher who was supposed to be scaffolding. It may appear on the exact conditions used for checkpoint selection and vanish elsewhere. It may be real for one random initialisation and absent for the next. A validation framework for development must therefore test causation, not just performance.

ADNL, the Artificial Developmental Neural Life System, is an architecture whose first-class object is an independent AI entity — an individual with identity, state, lifecycle, and developmental history — rather than a model artifact. ADNL Studio is its development platform. Because the project's central claims are developmental, its validation framework was designed alongside the runtime, and several of its rules are enforced by the architecture itself: experiment definitions are data, checkpoints capture complete state including random-generator state, guided interventions are logged events, and capability sources carry provenance records.

This paper describes that framework. Section 2 states its principles. Section 3 defines experiment definitions and reproducibility levels. Section 4 specifies control conditions. Section 5 describes staged acceptance gates. Section 6 covers checkpoint selection, held-out evaluation, and confirmatory protocols. Section 7 addresses attribution accounting. Section 8 defines the status vocabulary and reporting rules. Section 9 summarises the framework's first full application. Throughout, two scope rules apply: the framework validates functional claims only and licenses no claim of consciousness or genuine emotion; and every capability is attributed to its actual source — native plasticity, imported components, teacher scaffolding, or external tools — in separate accounts.

## 2 Principles

Five principles organise the framework.

**Causation before performance.** A score without controls is an anecdote. Every learning claim must be accompanied by conditions that remove, one at a time, the mechanisms said to cause it: plasticity, sensation, motor output. If behaviour survives removal of the claimed mechanism, the claim is wrong regardless of the score.

**Thresholds before results.** Acceptance criteria, seed sets, and decision rules are frozen before confirmatory runs. A threshold adjusted after seeing data is not a threshold; it is a description of the data. Exploratory work may tune freely, but it is labelled exploratory, and confirmation requires fresh seeds that played no part in tuning.

**Baselines include doing nothing.** A stationary or null baseline — what happens if the individual does not act at all — is mandatory. Developmental systems can easily learn behaviour worse than inaction while still improving over their own initial state; only the null baseline exposes this.

**Selection is part of the method.** Choosing the best checkpoint on a validation set is legitimate and often necessary, but it is a source of optimism that must be quarantined: final evaluation uses held-out conditions that never influenced selection, and the selection procedure is reported as part of the result.

**Status words are technical terms.** Implemented, verified, prototype-closed, partial, not verified, and not measured denote distinct evidential states. Using a stronger word than the evidence supports is treated as an error of the same kind as a wrong number, because downstream decisions are made on the strength of the word.

## 3 Experiment Definitions and Reproducibility Levels

An experiment in ADNL is a versioned definition, not a script someone once ran. The definition records the entity configuration, brain and body definitions, task, seed sets for each role (training, validation, held-out, confirmatory), learning parameters, precision settings such as timesteps and model fidelity level, subsystem budgets, control conditions to be run, metrics, and acceptance thresholds. Precision adjustments must appear in the definition; quietly lowering fidelity to improve speed or stability invalidates comparison. The definition, the checkpoint chain, and the event log together constitute the experiment record, and any reported number must be traceable to them.

Reproducibility claims are graded in three levels. Level R1 requires strict bitwise determinism under the same build, hardware, and thread configuration, including identical final states on re-run and equivalence between checkpoint-resumed and continuous runs. This level has been demonstrated in the Phase 0 prototype and is the default expectation for single-machine work. Level R2 requires reproduction across hardware within predefined numerical tolerances. Level R3 requires reproduction across implementations or backends at the level of statistical properties and behaviour — firing rates, inter-spike-interval distributions, weight-change patterns, response curves — without bitwise equality. Each experiment declares its level, and review checks the declared level. This grading prevents two opposite errors: dismissing a cross-backend result for failing a bitwise test it never claimed, and presenting a same-machine re-run as if it established portability.

Determinism is also a debugging instrument. When a result changes, R1 discipline forces the change to have a cause in code, configuration, or data, because "the run was different this time" is not an available explanation. Complete checkpoints — neural and synaptic state, full random-generator state, body, environment, developmental variables, task state, event queues, clock, configuration version — are what make this discipline possible; a checkpoint that omits generator state manufactures irreproducibility while appearing to restore.

## 4 Control Conditions

Table 1 lists the standard control battery for a sensorimotor learning claim. Each control removes one link of the claimed causal chain while holding everything else constant, including seeds and evaluation conditions, so that comparisons are paired.

**Table 1.** Standard control conditions for developmental learning claims.

| Condition | What is removed | What it tests |
|---|---|---|
| Full system | Nothing | The claimed capability |
| Frozen plasticity | Learning, from the start | Whether change is due to plasticity or to the initial configuration and guidance alone |
| Sensory disconnect | Sensory input to the brain | Whether behaviour actually depends on sensation, i.e. whether the loop is closed |
| Motor disconnect | Motor decoding to the body | Whether measured behaviour flows through the claimed output pathway |
| Stationary baseline | Action itself | Whether acting beats doing nothing |
| Non-neural reference controller | The neural system (replaced by an analytic controller) | An upper-bound reference for task difficulty; never counted as neural achievement |

Three of these deserve comment. The frozen control is the direct test of a plasticity claim: if a frozen individual, exposed to identical guidance, performs as well as a plastic one, then development caused nothing, whatever the absolute scores. The disconnect controls test loop closure: a system whose behaviour is unchanged when sensation is cut is not perceiving, and one unchanged when motor decoding is cut is not acting through the claimed pathway; in a correctly closed loop both disconnections should return behaviour toward baseline. The stationary baseline is the most frequently omitted and the most informative: early developmental systems commonly improve over their own starting point while remaining worse than inaction, and reporting only the improvement manufactures progress.

The non-neural reference controller — for a reaching task, an analytic inverse-kinematics and proportional-derivative controller — plays a different role. It establishes that the task is solvable and indicates the performance ceiling of a hand-designed solution. It is also, in guided development, typically the teacher. Its performance is therefore doubly excluded from the individual's account: it is neither the individual's mechanism nor its autonomous achievement. Guided periods in which a teacher moves the body or supplies target activations are logged as scaffolding interventions, and evaluation is always conducted with the teacher removed. A result obtained while the teacher is still attached is not a result about the individual.

Negative results from mechanism variants are recorded with the same care as positive ones. If a candidate learning rule — for example a reward-modulated three-factor rule — performs worse than the adopted rule under the same protocol, that outcome is entered in the record and the variant is not adopted. A framework that only records successes cannot distinguish a principled design from a lucky search.

## 5 Staged Acceptance Gates

Developmental claims are decomposed into gates that must be passed in order, so that a failure is localised to the claim that actually failed. For a sensorimotor learning system the standard staging is: Gate A, mechanical closure — the body, physics, task, and metrics work, and the reference controller can perform the task; Gate B, neural closure — behaviour genuinely flows through the neural loop, as shown by disconnect controls returning performance to baseline; Gate C, learning closure — plasticity causes durable, generalising improvement over frozen and stationary controls, at a pre-registered stability standard across seeds.

The staging matters because each gate's failure has a different remedy. Gate A failure is an engineering bug. Gate B failure means the architecture is not wired as believed. Gate C failure, with A and B passing, means the loop is real but the learning mechanism is insufficient or unstable — a scientific result about the mechanism, not a defect to be hidden. Collapsing the three into a single pass/fail would destroy this diagnostic information and tempt teams to keep adjusting until the aggregate flips.

Gate outcomes use a small vocabulary: PASS, PARTIAL, and not closed, with the evidence stated. PARTIAL is a substantive verdict, not a euphemism: it records that some sub-criteria were met and others were not, and it keeps the gate open. A gate is closed only when all its frozen criteria are met; proximity to a criterion does not close it. In the framework's first application, Gates A and B passed and Gate C remained PARTIAL after confirmatory testing, a combination that precisely located the open problem in learning stability rather than in the loop.

The same gating pattern applies beyond sensorimotor learning. Entity-model claims (that model, entity, instance, and version are genuinely independent objects), embodiment-transition claims (that identity survives attachment and detachment with quantified retention), and scale claims (that a target load runs in real time on a reference machine) each have their own criteria and their own status. Prototype-level closure of the entity and transition mechanisms, for example, is reported as exactly that, while behavioural continuity across transitions remains NOT_MEASURED until a task-based revalidation measures it. A mechanism that runs is not yet a capability that persists.

## 6 Checkpoint Selection, Held-Out Evaluation, and Confirmatory Protocols

Developmental training is frequently non-monotonic: performance improves, destabilises, and may collapse with further training. Selecting the best checkpoint on a validation set is therefore standard practice, and the framework permits it under three conditions. The validation conditions are disjoint from final evaluation conditions. The selection rule is declared in the experiment definition. And the instability that made selection necessary is reported, because a system that only works at one lucky checkpoint is a different claim from a system that converges.

Held-out evaluation uses seeds and conditions that influenced neither training nor selection nor tuning. Generalisation is claimed only on held-out evidence, and only to the extent held-out performance supports: improvement on training-like conditions with failure on held-out conditions is reported as exactly that pattern, not averaged away.

When exploratory work suggests an effect, confirmation follows a frozen protocol: a set of confirmatory seeds that took no part in tuning, paired control conditions, pre-registered primary metrics and thresholds, and a decision rule stated before the runs. Statistical reporting matches the design. Because per-seed outcomes in developmental systems are often heavy-tailed — a few seeds learn well, many learn little — medians and paired win counts against each control are reported alongside any mean, and interval estimates are obtained by bootstrap over seeds. A median improvement whose confidence interval excludes zero establishes that an effect exists; it does not by itself establish that the effect is stable enough to close a gate, which is why stability criteria such as a minimum number of seeds beating the stationary baseline are registered separately from effect-existence criteria.

Two further rules protect confirmatory integrity. Seed count is not expanded after a near miss in order to push a proportion over its threshold, and the mechanism is not altered mid-confirmation; either move converts confirmation back into exploration and requires a new frozen protocol. And failure trajectories are analysed before new mechanisms are proposed: when a gate fails on stability, the next step is to understand which seeds failed and why, not to add machinery until the aggregate improves.

## 7 Capability Attribution Accounting

Every evaluation under the framework carries an attribution account. ADNL supports two development routes equally — importing an existing model for further development, and designing an individual from scratch — and hybrid individuals combining spiking, Transformer, or mixture-of-experts components, memory systems, and external tools. This flexibility is legitimate only if sources remain distinguishable. Each model record therefore carries an origin field, imported (with source and licence) or native; continued development of an imported base is accounted as an increment over the base, and the base's pretrained capability is never reported as developmental achievement.

The same accounting covers interventions during development. Teacher guidance, curriculum design, and checkpoint selection are scaffolding: permitted, often necessary, always logged, and excluded from autonomous scores, which are measured with scaffolding removed. External language-model or tool participation through an interface is labelled and counted separately; a hybrid individual's score is reported with its composition, so a reader can tell what the individual did and what it called. AI assistance in designing experiments or architectures is likewise governed: proposals arrive as reviewable command sequences, high-impact changes require human approval, and no aggregate score alone declares an evolutionary or architectural improvement — independent test sets, reproducible records, and baseline comparisons are required.

Attribution failure is treated as a validity failure. A result whose capability sources cannot be separated may still be interesting engineering, but it cannot support a developmental claim, and the framework requires it to be reported in those terms.

## 8 Status Vocabulary and Reporting Rules

Table 2 defines the status vocabulary. The vocabulary is deliberately small and its terms are not interchangeable.

**Table 2.** Status vocabulary for ADNL claims.

| Status | Meaning |
|---|---|
| VERIFIED | Criterion met under the declared protocol, with traceable records |
| PASS | A gate's frozen criteria all met |
| PARTIAL | Some sub-criteria met, others not; gate remains open |
| Prototype-level closure | Mechanism implemented and tested at prototype scope; capability claims beyond that scope not established |
| NOT VERIFIED | Claimed or targeted, but the required measurement has not been performed or has not met criterion |
| NOT_MEASURED | No measurement exists; the quantity must not be estimated, implied, or averaged over |

Reporting rules follow from the vocabulary. Numbers are reported with their conditions: seed roles, control comparisons, selection procedure, and hardware where performance is claimed. Scale claims use fixed fields — neuron and synapse counts, model level, timestep, plasticity, physics complexity, threads, memory, and simulation-rate ratio — and a target tier is called a target until measured on a reference machine; the Phase 0 anchor of approximately 5.5× real time on a virtual-machine CPU, for instance, describes a small prototype and verifies no larger tier. Implemented is never reported as verified. A learning effect is never reported as a learned skill: measurable behavioural change, improvement over controls, and reliable task success are three different claims, and the report states which one the evidence supports. Finally, no status term in this framework speaks to consciousness or genuine emotion; those are not quantities the framework measures, and functional vocabulary — memory, motivation, decision — names subsystems, not inner states.

## 9 First Application: The Phase 0 Learning Gate

The framework's first full application was the Phase 0 sensorimotor prototype: a spiking neural individual coupled to a simulated two-joint arm in a reaching task, developed under teacher guidance and evaluated autonomously. Gate A (mechanical closure) and Gate B (neural closure, via disconnect controls returning behaviour to baseline) passed. Gate C (learning closure) was tested first exploratorily, where a measurable plasticity effect and above-baseline generalisation appeared alongside substantial seed variance and training instability, and then confirmatorily under a frozen protocol with twenty confirmatory seeds that had taken no part in tuning.

The confirmatory outcome illustrates the framework's intent. The median improvement over the stationary baseline was 10.7%, with a bootstrap 95% confidence interval of [3.9%, 25.5%] excluding zero, and the plastic system beat its frozen control on 18 of 20 seeds — the learning effect is real and attributable to plasticity. However, it beat the stationary baseline on only 15 of 20 seeds against a pre-registered threshold of 16, total autonomous successes were 22 of 400 evaluation episodes, and the post-training median endpoint error of 0.272 m, while better than the stationary 0.304 m, represents weak reaching rather than a learned skill. Gate C therefore remained PARTIAL and was not closed. The seed count was not expanded and the mechanism was not altered to chase the threshold; the directed next step was failure-trajectory analysis. A companion paper reports these results in full.

## Discussion

The framework's costs are real. Control batteries multiply compute. Frozen confirmatory protocols slow iteration and occasionally strand a team one seed short of a threshold it believes it could pass with minor changes. Strict status vocabulary makes reports sound less triumphant than the underlying engineering may deserve. These costs are accepted because the alternative — developmental claims that cannot be distinguished from scaffolding, selection, or seed luck — would make the project's central question unanswerable. A PARTIAL verdict under this framework is more valuable than an unqualified success claim under a weaker one, because it states exactly what is known, what is not, and what would change the verdict.

The framework also has limits. It validates functional behaviour and its causes; it does not validate biological fidelity, which requires separate equation-level and cross-backend comparison, nor does it speak to consciousness or emotion, which it explicitly excludes. Its statistical machinery assumes seeds are the unit of variability, which suits current scale but will need extension for population and evolutionary experiments. And its enforcement depends on records being kept honestly; the architecture makes dishonesty visible, but no architecture makes it impossible.

## Conclusion

Validation in ADNL is designed so that the strongest claim available is always the claim the evidence supports: causation tested by controls, thresholds frozen before confirmation, selection quarantined from held-out evaluation, attribution separated by source, and status words used as technical terms. Applied to its first learning gate, the framework confirmed a real developmental effect and simultaneously refused to close the gate, because stability fell one seed short of the registered standard. That combination — credit where measured, refusal where not — is the framework working as intended, and it is the standard to which subsequent ADNL results, favourable or not, will be held.

## References

This paper draws on internal ADNL Studio Project technical reports and design documents, cited as project records rather than peer-reviewed publications: the v0.1 architecture and validation design documents; the v0.2 revision on AI Creator, independent AI entities, and bidirectional embodiment transition (internal document 11); the remediation record for external design-review actions ADNL-01 to ADNL-10, including control-battery, gate, reproducibility, and scale-reporting requirements (internal document 12); the Phase 0 prototype report, including exploratory and confirmatory Gate C results; and the project status record dated 2026-12-18. Companion papers in this series report the runtime architecture and the Phase 0 empirical results in full.
