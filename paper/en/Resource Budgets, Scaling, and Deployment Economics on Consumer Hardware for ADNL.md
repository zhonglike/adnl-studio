# Resource Budgets, Scaling, and Deployment Economics on Consumer Hardware for ADNL

Author: zhonglike, ADNL Studio Project

First edited: December 18, 2026

## Abstract

ADNL, the Artificial Developmental Neural Life System, is an architecture whose primary object is the Independent AI Entity — an individual with identity, persistent memory, developmental history, and lineage — and ADNL Studio is the development platform through which such individuals are created, built, trained, and observed. This paper treats resources not as an implementation detail discovered after design, but as a first-class architectural contract. We present ADNL's resource-budget framework for consumer hardware: scale tiers T0–T3 (approximately 1k, 10k, 100k, and 1M neurons) stated as planning targets rather than commitments and subject to measurement; a Simulation Budget Manager that admits, schedules, and degrades work against declared budgets; per-Entity and per-Instance budgets spanning CPU, memory, graphics memory, disk, and permissions; an explicit degradation policy that prefers logged, reversible reductions over silent failure; graded simulation-rate reporting; and a fixed set of performance-report fields without which a speed claim is incomplete. Deployment economics are developed under a hard zero-budget constraint: local execution on an ordinary computer is the baseline, a GPU is an optional accelerator rather than a prerequisite, and cloud execution is analyzed as a cost and reproducibility trade-off rather than assumed. The only measured performance anchor cited is the Phase 0 small closed loop at approximately 5.5 times real time in its current configuration, which must not be extrapolated to larger tiers. The only confirmatory learning result cited remains Gate C PARTIAL: across twenty confirmation seeds, median improvement of 10.7 percent, 95 percent confidence interval [3.9, 25.5] percent, outperforming a frozen control in 18 of 20 seeds and a stationary baseline in 15 of 20 seeds against a threshold of 16, with 22 successes in 400 autonomous episodes. Resource claims, like capability claims, are therefore bounded by measurement, and capability is attributed across four accounts — pretrained base, human design, individual learning, and individual development — so that buying compute is never mistaken for developmental achievement. No claim of consciousness or genuine emotion is made.

**Keywords:** ADNL; resource budgets; scaling; consumer hardware; deployment economics; simulation budget; degradation; performance reporting; zero budget

## 1 Introduction

Developmental systems are unusually exposed to resource illusions. A demonstration that runs once, on one machine, with recording disabled and a single favorable configuration, can look like a platform capability. A larger network that completes an overnight batch can be described in language borrowed from real-time interaction. A cloud run that finishes quickly can hide the fact that the intended user cannot afford to repeat it. Each illusion has the same structure: performance is reported without the conditions that made it possible, and the reader is left to assume those conditions are generally available.

ADNL is designed for the opposite default. Its reference deployment is an ordinary consumer computer, its budget constraint is zero, and its small-scale CPU path is a hard requirement rather than a fallback for users without better hardware. These are not temporary limitations awaiting a larger grant; they shape the architecture. If an individual can only exist when a discrete GPU, a paid cloud account, or an unrecorded amount of memory is available, then that dependency belongs in the individual's definition, its experiment record, and every claim made about it.

This paper consolidates that position. Section 2 states the deployment constraints. Section 3 defines scale tiers as planning targets. Section 4 introduces the Simulation Budget Manager. Section 5 specifies per-Entity and per-Instance budgets. Section 6 defines degradation. Section 7 grades simulation rate and fixes performance-report fields. Section 8 develops the cost model under zero budget. Section 9 gives the measurement discipline for scaling, including capability attribution. Sections 10 and 11 discuss open problems and conclude.

## 2 Deployment Constraints: Ordinary Hardware First

Four constraints govern every resource decision in ADNL.

First, CPU small-scale execution is mandatory. The smallest embodied and non-embodied individuals, the editor and observation path, checkpointing, and the confirmatory experiment discipline must all function without a discrete GPU. Integrated graphics may accelerate visualization, and a discrete GPU may accelerate suitable batch work, but neither may become a silent prerequisite for creating, running, inspecting, or reproducing an individual at the baseline tier. A feature that only works with a GPU is therefore an optional extension with its own budget and report, not a replacement for the CPU path.

Second, the reference hardware is an ordinary computer, not a laboratory workstation. "Ordinary" is deliberately a deployment class rather than a single benchmark machine: a consumer CPU, integrated or entry-level graphics, memory and storage typical of a personal machine, and an operating system shared with everyday applications. Because this class is heterogeneous, ADNL does not promise that a tier verified on one reference machine runs identically on every consumer machine. It promises instead that reports identify the machine class and configuration actually measured, so that portability is assessed from evidence rather than from a tier label.

Third, the budget is zero. Tooling, libraries, and the baseline execution path must not require paid licenses, paid cloud compute, or metered external services. Zero budget does not mean resources are free in every sense: electricity, storage wear, researcher time, and the opportunity cost of occupying a personal machine overnight are real. It means the architecture may not solve its problems by assuming purchases the project has excluded. Economics in Section 8 therefore compares total cost and repeatability, not merely elapsed time.

## 3 Scale Tiers T0–T3 as Planning Targets

ADNL organizes native neural scale into four planning tiers: T0 at approximately 1k neurons, T1 at approximately 10k, T2 at approximately 100k, and T3 at approximately 1M. The tiers exist to coordinate design, budgeting, and measurement. They are not commitments, guarantees, or verified capabilities, and a tier name must never be used as evidence that a configuration runs in real time, fits in memory, or preserves behavior at that scale. Each tier becomes a claim only after measurement on stated hardware under the reporting rules of Section 7.

T1 is the principal consumer-hardware target: an individual intended for interactive or near-interactive closed-loop work on an ordinary computer, with observation and recording enabled at declared levels. Whether a given T1 configuration achieves real-time or near-real-time operation is an empirical question per configuration, because neuron count alone does not determine cost. Connectivity, activity rates, plasticity rules, body and environment complexity, sensor resolution, logging, and checkpoint frequency can each dominate. T1 therefore names a design center to be verified, not a performance promise.

T2 is the offline enlargement tier. Configurations at approximately 100k neurons are planned as batch, fast-forward, or overnight work in which wall-clock interactivity is traded for scale, longer histories, or population evaluation. Offline does not mean unbudgeted: memory ceilings, disk growth from checkpoints and recordings, thermal and noise costs on a personal machine, and restartability after interruption become more important, not less, when a run lasts hours.

T3, at approximately 1M neurons, is a batch-processing planning tier that may require larger memory or GPU acceleration and is explicitly non-real-time in intent. It is included so that data structures, checkpoint formats, and budget accounting do not paint the architecture into a corner, not to imply that T3 individuals are a near-term consumer deployment. Human-brain-scale simulation is outside this ladder entirely and is not assumed to be feasible on ordinary computers.

| Tier | Approximate neurons | Intended mode | Status |
|---|---|---|---|
| T0 | 1k | Teaching, debugging, prototypes | Planning target; measure per configuration |
| T1 | 10k | Interactive closed loop on ordinary computer | Planning target; real-time status to be verified |
| T2 | 100k | Offline, fast-forward, or overnight batch | Planning target; budget memory and disk explicitly |
| T3 | 1M | Large batch; GPU may assist | Planning target; non-real-time; not a consumer promise |

Table 1: Scale tiers. Neuron counts are approximate planning magnitudes, not verified performance claims.

## 4 The Simulation Budget Manager

The Simulation Budget Manager is the component that turns budgets from documentation into enforcement. Every subsystem that consumes resources — neural kernel, body and physics, environment, sensors, learning rules, memory stores, recording, visualization, plugins, and external interfaces — declares its expected consumption and its permitted reductions before a run begins. The manager admits the combined configuration only if the declarations fit the run budget, schedules work within that budget during execution, and records every occasion on which reality departs from declaration.

Declaration has five parts. A subsystem states its compute demand as a function of configuration, its memory footprint including growth over time, its disk production rate under the selected recording and checkpoint policy, its timing requirements and tolerance for slower-than-real-time execution, and its degradation options in priority order. Declarations are estimates, and the manager treats them as such: admission control uses them to reject configurations that cannot plausibly fit, while runtime accounting measures actual consumption and revises the record. An estimate that repeatedly under-predicts is a defect in the subsystem's declaration, not a surprise to be absorbed silently.

During execution the manager performs three functions. It allocates: CPU threads, memory ceilings, graphics memory, disk quota, and recording bandwidth are assigned per Entity and per Instance as specified in Section 5, so that one individual's visualization or plugin cannot starve another individual's closed loop. It monitors: sustained overruns, growth trends, and approaching quotas are detected early enough to degrade gracefully rather than crash. And it accounts: actual consumption, degradations applied, and time spent below target simulation rate are written to the run record, where they become part of provenance.

The manager also owns admission decisions that researchers might otherwise make informally. Starting a second individual, enabling full recording, raising sensor resolution, or attaching a population evaluation are budget events. Each is either admitted within the current budget, admitted with a declared degradation elsewhere, queued until resources free, or refused with a stated reason. Refusal is a legitimate outcome. A platform that always says yes and then fails unpredictably is less useful, and less honest, than one that says a configuration exceeds the declared budget on this machine.

## 5 Per-Entity and Per-Instance Budgets

ADNL distinguishes the Entity — the enduring individual with identity and history — from an Instance, a particular running realization of that individual. Budgets attach to both. The Entity budget governs what the individual may accumulate over its lifetime: persistent memory growth, checkpoint retention, lineage and branching storage, and the resource envelope within which its development is expected to remain reproducible. The Instance budget governs a single run: threads, memory ceiling, graphics memory, disk quota for the session, wall-clock limit, and permissions.

Five budget dimensions are mandatory. CPU budget covers thread allocation, priority relative to interactive and background work, and whether deterministic execution is required. Memory budget covers resident footprint, growth allowance for plastic or structural change, and the behavior on approaching the ceiling. Graphics-memory budget covers visualization and any GPU-accelerated component separately from system memory, because exhausting one does not imply exhausting the other and because the CPU baseline must remain viable when graphics memory is absent or fully used by other applications. Disk budget covers checkpoints, recordings, logs, and derived artifacts, with retention and cleanup rules declared in the experiment definition rather than applied silently. Permission budget covers what the Instance may do at all: file access scope, network access, external processes, plugin capabilities, and external model or tool calls. Permissions are a resource in the strict sense that granting them consumes safety margin, and they are therefore budgeted, defaulted to least privilege, and logged when exercised.

| Dimension | Entity-level concern | Instance-level concern |
|---|---|---|
| CPU | Lifetime envelope for reproducible development | Threads, priority, deterministic mode |
| Memory | Persistent growth and retention | Resident ceiling and growth allowance |
| Graphics memory | Optional-acceleration dependency, if any | Visualization and GPU component allocation |
| Disk | Checkpoints, lineage, archives | Session quota, recording and log production |
| Permissions | Standing capabilities of the individual | Granted scope for this run; least privilege by default |

Table 2: Budget dimensions at Entity and Instance level.

## 6 Degradation Policy: Logged, Ordered, Reversible

When demand exceeds budget, something must give. ADNL's policy is that what gives is chosen in advance, applied in a declared order, logged when it happens, and reversible where possible. Silent degradation — dropped recording, skipped plasticity, reduced sensor fidelity, or stretched time steps that nobody recorded — is prohibited, because it converts a resource event into an unmarked change in the individual's experience and invalidates comparison with other runs.

The preferred order protects the closed loop and the scientific record first. Visualization richness and refresh rate degrade before simulation fidelity, because observation must not consume the resources of the thing observed. Recording granularity degrades next, from full event capture toward downsampled or partitioned recording, with the reduction and its effect on later analysis stated in the record. Checkpoint frequency may be reduced within declared retention limits, trading restart granularity for disk and time, provided full-state checkpoint integrity is preserved when checkpoints are taken. Background and population work is queued or paused before interactive work is slowed. Only after these does the manager reduce simulation rate itself, allowing the run to proceed slower than real time at a measured ratio rather than distorting step sizes or fidelity to pretend otherwise.

## 7 Simulation Rate and the Performance Report

ADNL reports speed as a simulation-rate ratio, R: simulated time advanced divided by wall-clock time consumed, measured over a stated interval under stated conditions. R greater than 1 is faster than real time, R equal to 1 is real time, and R below 1 is slower than real time. The ratio is graded in reporting so that qualitative language cannot drift: interactive claims require sustained R at or near 1 with observation enabled; near-real-time claims state the measured band; offline claims state R without borrowing interactive vocabulary; and batch claims report throughput and total wall-clock cost rather than implying interactivity at any ratio.

The single measured anchor available to this paper illustrates the discipline. The Phase 0 small closed loop ran at approximately 5.5 times real time in its current configuration. That number describes that configuration — its scale, step settings, subsystem mix, recording level, and hardware — and nothing larger. It must not be extrapolated to T1, T2, or T3, divided into tier neuron counts to predict future speed, or cited as evidence that any tier is real-time capable. Its legitimate uses are narrow: it shows the smallest loop is not bound by real time in that configuration, and it provides a regression anchor against which later changes to the same configuration can be compared.

A performance report is complete only when it contains fixed fields: neuron and synapse counts as configured and as measured where they differ; body, environment, and sensor configuration; fidelity settings for neural and physical simulation; step sizes and scheduling rates for each subsystem; plasticity and learning configuration, including whether learning was enabled; recording and checkpoint policy in effect; thread count and determinism mode; hardware class and relevant configuration; memory and graphics-memory high-water marks; disk produced; wall-clock duration and simulated duration; measured R with its measurement interval; degradations applied; and software version. A report missing fields is labeled incomplete, and comparisons between reports with different fields are made field by field rather than by headline ratio.

| Field group | Required contents |
|---|---|
| Scale | Neuron and synapse counts, configured and measured |
| Configuration | Body, environment, sensors, fidelity, step sizes, learning on or off |
| Observation cost | Recording level, checkpoint policy, visualization state |
| Execution | Threads, determinism mode, hardware class, software version |
| Consumption | Memory and graphics-memory peaks, disk produced |
| Outcome | Wall-clock and simulated duration, measured R and interval, degradations |

Table 3: Fixed performance-report fields. A speed claim without these fields is incomplete.

## 8 Cost Model and Deployment Economics Under Zero Budget

The cost of an ADNL run has five components: hardware amortization, energy, storage, human time, and repeatability cost. On consumer hardware already owned, amortization is sunk for the individual researcher but not irrelevant to deployment claims, because a configuration requiring a new purchase is a different deployment proposition from one running on the machine already present. Energy and storage are small per run and significant across populations, seed sweeps, and retained checkpoints. Human time is frequently the binding constraint: a configuration that runs quickly but requires constant supervision, manual restart, or post-hoc reconstruction of unlogged conditions is expensive in the currency that matters most. Repeatability cost is the price of running the experiment again — for controls, confirmation seeds, or a skeptical reader — and any deployment model that makes repetition unaffordable undermines the evidence discipline.

Local execution on an ordinary computer scores well on repeatability and marginal cost. Once the platform is installed, an additional seed, control condition, or confirmation run costs time and electricity rather than metered fees, which is precisely what confirmatory discipline needs. Local execution also keeps individuals, histories, and checkpoints under the researcher's control and avoids network dependency. Its costs are ceiling and contention: memory and CPU limits are fixed, long runs compete with everyday use of the machine, and overnight batch work imposes noise, heat, and interruption risk that budgets must acknowledge.

Cloud execution inverts the profile. It offers larger memory, GPU acceleration, and parallelism without purchase, at the price of metered cost, data transfer, environment reconstruction, and the risk that a result depends on a configuration the researcher cannot afford to repeat. Under a hard zero-budget constraint, paid cloud is excluded as a baseline and cannot be assumed in tier definitions, roadmap commitments, or reproducibility claims. Where free or already-available remote capacity exists, it may be used opportunistically for batch exploration, but results obtained there carry their environment in the performance report and must be labeled as not yet reproduced on the reference deployment if that is the case. A capability demonstrated only on rented hardware is a finding about that hardware configuration, not yet a consumer deployment.

## 9 Measurement Discipline for Scaling and Attribution

Scaling claims follow the same discipline as learning claims: pre-registered expectations, controls, multiple conditions, and honest verdicts including PARTIAL and not verified. Before a tier configuration is measured, the expected budget, target R band, recording level, and acceptance criteria are written down. Measurement then proceeds from the smallest configuration upward, changing one dimension at a time where feasible — scale, connectivity, activity, fidelity, recording, checkpointing, threads — so that cost drivers are identified rather than guessed. A tier is advertised only with its completed performance report attached, and a failed or partial measurement remains in the record with the same permanence as a success.

The current learning evidence shows why this discipline matters and what it permits. Gate C remains PARTIAL: across twenty confirmation seeds, median improvement was 10.7 percent with a 95 percent confidence interval of [3.9, 25.5] percent, the plastic system outperformed the frozen control in 18 of 20 seeds and the stationary baseline in 15 of 20 seeds against a pre-registered threshold of 16, and autonomous evaluation recorded 22 successes in 400 episodes. Learning is therefore credited as a real but unstable effect, reaching competence is not claimed, and no scaling argument may borrow competence that has not been established at small scale. Enlarging a system whose learning is unstable produces a larger unstable system at higher cost; stabilizing and understanding the small system is the economically rational next step.

Attribution completes the discipline. Every capability observed at any tier is assigned across four accounts: pretrained base, human design, individual learning, and individual development. Compute belongs to none of these accounts as a capability source. More resources can enable larger bases, richer designs, longer learning, or more development, but the resulting capability must still be credited through baselines and controls: as-imported evaluation for bases, versioned design objects and scaffold-off evaluation for human design, frozen counterparts for learning, and longitudinal transition records for development. A scaling result that improves performance by importing a larger pretrained component is a base-account result with a larger resource bill, and reporting it as developmental progress would be an accounting error regardless of its engineering merit.

## 10 Discussion

The framework's central bet is that constraints, stated early and enforced mechanically, produce more knowledge than abundance assumed and discovered missing. Consumer hardware forces mechanism-level clarity: at T0 and T1 scales, a researcher can inspect the whole loop, run the controls, and afford the confirmation seeds. Zero budget forces economic clarity: every run's repeatability cost is visible because there is no metered budget to absorb waste invisibly. Tier labels disciplined as planning targets force linguistic clarity: scale is described by measurement, not by aspiration.

Open problems remain substantial. Budget declarations for plastic and structurally changing systems are inherently uncertain, because an individual that grows synapses or experts changes its own cost profile as it develops; the manager must handle growth as a developmental event with budget consequences, not as a leak. Degradation choices involve genuine trade-offs between recording completeness and simulation rate that no fixed order resolves for every research question, which is why the order is declared per experiment rather than hidden in defaults. Deterministic parallel execution at larger tiers may impose costs that change which configurations are interactive, and the honest response is to report both modes rather than quietly dropping determinism. Finally, whether developmental mechanisms validated at small scale remain effective at T2 or T3 is unknown, and the framework is designed to make that an empirical finding rather than a marketing assumption in either direction.

## 11 Conclusion

ADNL treats resources as part of the architecture: scale tiers T0–T3 as planning targets awaiting measurement, a Simulation Budget Manager that admits, allocates, monitors, and accounts, per-Entity and per-Instance budgets across CPU, memory, graphics memory, disk, and permissions, degradation that is ordered and logged rather than silent, simulation rate reported as a graded ratio with fixed performance-report fields, and deployment economics evaluated under a hard zero-budget constraint in which local consumer execution is the baseline, GPU acceleration is optional, and paid cloud cannot be assumed. The measured anchors are deliberately narrow — approximately 5.5 times real time for the Phase 0 small closed loop in its current configuration, not extrapolable, and a Gate C PARTIAL learning result that credits a real but unstable effect without claiming competence. Within those bounds, the framework's promise is repeatability: an individual created, developed, and evaluated on an ordinary computer, with its resource history and capability accounts recorded well enough for someone else to run it again and check.

## References

This paper is based on internal technical reports of the ADNL Studio Project, cited as project documentation rather than peer-reviewed literature. Design statements are statements of intent and constraint; empirical statements are limited to the Phase 0 performance anchor and the confirmatory Gate C results cited in Sections 7 and 9. Scale tiers are planning targets pending measurement.

[1] ADNL Studio Project. Document 11: AI Creator, Independent AI Entities, and Bidirectional Embodiment Transition (v0.2 architecture revision), including the two development routes, Transformer/MoE support, CPU small-scale requirement, and the ADNL/ADNL Studio naming distinction. Internal technical report, 2026-12-18.

[2] ADNL Studio Project. Document 12: Remediation ADNL-01 to ADNL-10 — responsibility boundaries, interface contracts, multi-rate scheduling, reproducibility grading, body topology migration, control conditions, fidelity grading, scale tiers, brain-scale estimation, Simulation Budget Manager, and plugin governance. Internal technical report, 2026-12-18.

[3] ADNL Studio Project. Design documents 01–10: requirements, architecture, module dependencies, data structures, world–neural interaction, training and visualization workflow, phased roadmap, technology selection, and feasibility and resource estimation. Internal technical reports, 2026-12-18.

[4] ADNL Studio Project. Phase 0 README: headless minimal closed loop, acceptance gates, control conditions, performance anchor, and the twenty-seed confirmatory experiment for Gate C. Internal technical report, 2026-12-18.

[5] ADNL Studio Project. STATUS: project status, decision record, entity foundation and embodiment transition prototypes, and Gate C PARTIAL verdict. Internal status report, 2026-12-18.
