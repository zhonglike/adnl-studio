# ADNL: The Architecture of the Artificial Developmental Neural Life System

## A System Architecture for the Creation, Learning, Development, and Embodied Migration of Independent Artificial Intelligence Entities

zhonglike

**English Name:** Artificial Developmental Neural Life System  
**Architecture Name:** ADNL  
**Development Platform:** ADNL Studio  
**Nature of Document:** Architecture paper and draft technical specification  
**Version:** v0.4  
**Status:** Under research and engineering development  
**First edited:** December 18, 2026

> ADNL is an artificial intelligence system architecture centred on the independent artificial intelligence entity. Through a configurable computational architecture, memory, learning, developmental rules, and an optional embodied environment, it enables an entity to run continuously, accumulate experience, change its own state and structure, and migrate between different bodies or interfaces.
>
> ADNL Studio is the development platform for creating, building, running, observing, experimenting with, and managing ADNL entities.

---

# Abstract

ADNL (Artificial Developmental Neural Life System) is a system architecture oriented toward independent artificial intelligence entities. It does not simply equate an artificial intelligence system with a model file, a single inference process, or a chat session; rather, it defines the artificial intelligence entity as a persistent entity possessing an independent identity, a life cycle, memory, a learning process, a developmental state, and an optional body.

This paper presents the core architecture of ADNL, including the Independent AI Entity, AI Creator, bidirectional embodiment transition, mechanisms of memory and learning, developmental mechanisms, the integration of Transformer/MoE brains, the native SNN developmental route, the runtime kernel, the experimental validation system, and the rules for capability attribution.

ADNL manages Model, Entity, Instance, and Version separately, so that the same model can give rise to multiple mutually independent entities, and so that the same entity can retain a traceable identity and history when it is paused, resumed, migrated, given a different body, or moved to a different runtime environment.

This paper also distinguishes base capability, human design, the entity's learning achievement, and the entity's developmental achievement. Capabilities obtained after importing a pre-trained Transformer or MoE belong to the model or base capability; new memories, skills, and behavioural changes formed by the entity through its own experience may count toward the entity's learning achievement; only structural changes formed under explicit developmental rules and through a traceable autonomous process may count toward the entity's developmental achievement.

The current prototype has completed prototype-level validation of the Entity Foundation and Embodiment Transition. The Phase 0 learning experiments provide evidence that a learning effect exists, but the Gate C confirmatory experiment remains PARTIAL: across 20 independent confirmatory seeds, the median improvement was 10.7%, the Bootstrap 95% confidence interval was [3.9%, 25.5%], it outperformed the frozen control in 18/20 cases, it outperformed the stationary baseline in 15/20 cases, and the total number of successes was 22/400. Because the directional threshold for the stationary baseline requires at least 16/20, Gate C has not yet been passed.

This paper does not claim that ADNL has produced consciousness, genuine emotion, or life in the biological sense. The goal of ADNL is to establish an architecture for artificial intelligence entities that can be created, run, observed, validated, and studied over the long term.

**Keywords:** ADNL; Independent AI Entity; AI Creator; developmental system; embodiment transition; Transformer; MoE; SNN; online learning; artificial intelligence entity

---

# Chapter 1: Architectural Definition and Motivation

## 1.1 Why ADNL Is Needed

Traditional artificial intelligence development is usually organised around the model.

A model can be copied, loaded, used for inference, fine-tuned, and deployed. The model file itself usually does not contain a complete entity identity, long-term experience, developmental history, or bodily state.

In research on long-lived artificial intelligence entities, however, a model alone is not sufficient. We also need to answer:

- Who is this running system?
- Is it the same entity as the one that ran last time?
- To whom does its memory belong?
- When did it learn what?
- Has it changed its body?
- Do its capabilities come from pre-training, from human design, or from its own experience?
- Has it undergone structural development?
- After a failure, can it recover to a previous state?
- After it is copied or branched, is the new system still the original entity?

These questions cannot be answered by the model file alone.

The goal of ADNL is to establish a unified architecture for artificial intelligence entities, so that an entity can be created, run, observed, migrated, experimented with, and managed over the long term.

## 1.2 The Definition of ADNL

ADNL is:

> **ADNL = Artificial Developmental Neural Life System**
>
> Chinese name: **人工发育神经生命系统**

ADNL is not a particular kind of neural network.

It is an architecture that specifies:

- how an artificial intelligence entity is created;
- how an entity possesses an independent identity;
- how an entity uses different brain architectures;
- how an entity forms and preserves memory;
- how an entity learns online;
- how an entity develops and changes its structure;
- how an entity connects to or disconnects from a body;
- how an entity runs in different environments;
- how an entity's capabilities are attributed;
- how an entity's experimental results are validated.

## 1.3 The Distinction Between ADNL and ADNL Studio

| Name | Nature | Responsibility |
| --- | --- | --- |
| ADNL | Architecture | Defines the rules governing the constitution, operation, learning, development, identity, and embodiment transition of artificial intelligence entities |
| ADNL Studio | Development platform | Creates, builds, runs, observes, experiments with, and manages ADNL entities |

ADNL Studio is responsible for providing the tools.

ADNL is responsible for defining the rules and the runtime model.

The relationship between the two can be summarised as follows:

> ADNL defines how artificial intelligence entities are constituted and how they run; ADNL Studio provides the tools for creating, researching, and managing these entities.

## 1.4 Design Goals

The principal goals of ADNL include:

1. **Independent entity identity**  
   Each Entity has an independent ID, life cycle, and historical record.

2. **Multi-architecture brain**  
   Support for Transformer, MoE, SNN, and hybrid neural architectures.

3. **Persistent memory**  
   The entity is able to store and invoke working memory, episodic memory, semantic memory, procedural memory, and bodily memory.

4. **Online learning**  
   The entity is able to change its state, parameters, strategy, or memory on the basis of experience.

5. **Developmental mechanisms**  
   The entity is able to change its neural structure, module organisation, or body topology under controlled rules.

6. **Bidirectional embodiment transition**  
   The entity can transition between non-embodied and embodied forms, and between different bodies.

7. **Observability**  
   The user is able to observe the entity's state, neural activity, bodily state, and experimental process.

8. **Reproducibility**  
   Experimental definitions, random seeds, checkpoints, and results can be recorded in full.

9. **Capability attribution**  
   Base capability, human design, entity learning, and entity development are distinguished.

10. **Controllable resources**  
    The operation of an entity must have explicit budgets for computation, memory, and permissions.

## 1.5 Non-Goals

ADNL does not currently take the following matters as established goals:

- proving that artificial intelligence has produced consciousness;
- proving that artificial intelligence possesses genuine emotion;
- replicating the complete human brain;
- replacing all existing model development frameworks;
- enabling an ordinary computer to run a human-brain-scale neural system in real time;
- equating the copying of a model directly with the continuation of life;
- packaging pre-trained capability as the outcome of the entity's autonomous learning.

---

# Chapter 2: The Core Object Model

## 2.1 The Four Core Objects

ADNL distinguishes at least four kinds of object:

| Object | Meaning |
| --- | --- |
| Model | A neural network or other computational model |
| Entity | An artificial intelligence entity possessing an independent identity and life cycle |
| Instance | A running instance of an Entity in a given environment |
| Version | A version record of a model, an entity definition, or an experimental configuration |

## 2.2 Model

A Model is a computational structure or model asset.

It may be:

- a Transformer model;
- an MoE model;
- an SNN model;
- a hybrid neural architecture;
- a traditional machine learning model;
- a system combining rules and neural networks;
- a memory, perception, or motor module.

A Model in itself is not equivalent to an Entity.

The same Model can be used to create multiple Entities.

## 2.3 Entity

The Entity is the core object of ADNL.

It represents an independent artificial intelligence entity.

An Entity contains at least:

- an Entity ID;
- its origin of creation;
- its life-cycle state;
- its brain configuration;
- its memory state;
- its learning state;
- its developmental state;
- its body configuration;
- its relations to the environment;
- its version history;
- its experimental history;
- its checkpoints and recovery strategy.

An Entity can be paused, resumed, migrated, and given a different body.

These operations do not automatically change the Entity ID.

## 2.4 Instance

An Instance is a running instance of an Entity in a specific environment.

The same Entity can have multiple Instances at different times.

For example:

- the Entity runs in a simulated environment;
- the Entity is restarted after being paused;
- the Entity is migrated to another machine;
- the Entity runs again after changing its body.

An Instance can end, but the Entity's identity and history are still retained.

## 2.5 Version

A Version records changes to a Model, an Entity definition, a memory structure, developmental rules, or an experimental configuration.

All important changes should have a version record.

For example:

- updates to model weights;
- changes in brain structure;
- changes in memory structure;
- changes in body topology;
- changes in developmental rules;
- changes in experimental configuration.

Version is used to track how the system changes, rather than silently overwriting the old state.

## 2.6 Relations Among the Objects

```text
Model
  |
  v
Entity
  |
  v
Instance
  |
  v
Version
```

This is not a strictly unidirectional dependency graph. In an actual system, one Entity can reference multiple Model components, and one Model can also be shared by multiple Entities.

# Chapter 3: The Relation Between ADNL and Transformer and MoE

## 3.1 ADNL Is Not Equivalent to a Particular Neural Network

ADNL is an architecture, not a neural network algorithm.

It does not require the use of an SNN, nor does it require the use of a Transformer.

What ADNL concerns itself with is how an artificial intelligence entity is created, how it runs, how it accumulates experience, how it changes itself, and how it maintains its identity and history.

Transformer, MoE, and SNN are different computational architectures that can be incorporated into ADNL.

ADNL can therefore have multiple routes for brain research and development.

## 3.2 The Transformer Route

A Transformer can serve as the brain foundation of an ADNL entity.

Its advantages include:

- mature sequence-modelling capability;
- the ability to process text, images, and other modalities;
- a relatively mature ecosystem for pre-training and fine-tuning;
- the ability to make use of existing open-source models;
- the ability to connect to external tools, memory, and environment interfaces.

The principal question for the Transformer route is not whether it can serve as a brain, but how to avoid packaging an ordinary model as an independent entity.

Only after a Transformer model has been connected to independent Entity state, persistent memory, life-cycle management, learning records, and a controlled environment interface can it constitute a brain component within an ADNL system.

## 3.3 The MoE Route

MoE is a sparse expert computational architecture.

Multiple expert networks can each process different types of input or task, and a routing module decides which experts to activate.

MoE can serve as the brain structure of ADNL, and it can also serve as the internal organisation of a Transformer brain.

Potential uses include:

- different experts processing different sensory modalities;
- different experts processing language, space, action, or planning;
- selecting different computational paths through the routing mechanism;
- expanding specialised capability where resources permit.

However, the division of labour among MoE experts does not in itself amount to entity development.

If the expert networks and the router are entirely human-designed and pre-trained, then these capabilities belong to the model or base capability.

Only when the entity forms, changes, or stabilises a particular division of labour among experts in a clearly recorded process of autonomous learning or development can the corresponding change be listed as an entity developmental or learning achievement.

## 3.4 The Native SNN Developmental Route

An SNN expresses neural activity through discrete spike events.

Unlike a traditional ANN, an SNN can employ:

- LIF neurons;
- AdEx neurons;
- Izhikevich neurons;
- STDP;
- short-term synaptic plasticity;
- homeostatic plasticity;
- three-factor learning rules;
- developmental mechanisms for connection generation and pruning.

The SNN route can begin at a relatively small scale and study neural activity, learning, and structural change in a simulated environment.

It must be made clear, however:

**An SNN does not automatically amount to a simulation of the biological brain. Using spiking neurons does not mean that the biological nervous system has been reproduced, and still less can consciousness be claimed to have arisen on that basis.**

ADNL regards the SNN as a computational brain architecture that can be studied, not as a tool for proving consciousness.

## 3.5 The Hybrid Brain Route

ADNL permits hybrid architectures.

For example:

```text
ADNL Entity
       |
  Brain System
       |
+------+------+
|      |      |
Transformer   MoE   SNN
|      |      |
+------+------+
       |
Memory / Learning / Body Interface
```

A hybrid brain may have a Transformer responsible for high-level semantics and planning, an SNN responsible for part of the low-latency state processing or for research into online plasticity, and MoE responsible for sparse expert routing.

This is merely an optional design, not a mandatory structure of ADNL.

There must be explicit interfaces, data contracts, clocks, and state-management rules between modules.

# Chapter 4: The Independent AI Entity and Entity Identity

## 4.1 Why an Independent Entity Object Is Needed

If a system has only Model and Instance, it is difficult to express long-term identity clearly.

For example:

A model runs on Monday, stops on Tuesday, and is run again on Wednesday after being moved to a different machine.

These three stages of running may belong to the same persistent entity, or they may be three mutually independent experimental instances.

If the system has no Entity object, it can only rely on external conventions to determine the relations among them.

ADNL takes the Entity ID as the stable identifier of entity identity, and separates running state from identity.

## 4.2 Identity Rules for the Entity

The following rules are recommended:

1. A newly created entity must have a new Entity ID.
2. Pausing and resuming the same Entity does not change its ID.
3. Changing the body of the same Entity does not automatically change its ID.
4. The transition of the same Entity from embodied to non-embodied does not automatically change its ID.
5. When an independent entity is copied or branched from an Entity, a new ID must be created.
6. A branch must record the source Entity, the time of branching, and a state snapshot.
7. A model upgrade must record the version change and must not silently overwrite history.
8. A failed migration must preserve the original state and support rollback.

## 4.3 Branching and Copying

When copying an entity, the system must distinguish among:

- copying the model;
- copying the entity definition;
- copying the memory;
- copying the current running state;
- copying the developmental history;
- branching from a specified checkpoint.

These operations are not equivalent.

For example, creating a new entity from a complete checkpoint of an existing Entity:

```text
Entity A
  |
  | Branch at Checkpoint 1200
  |
  +------> Entity B
```

Entity B has a new Entity ID, but it can retain its provenance relation and the state at the moment of branching.

The subsequent learning and development of the two Entities must be recorded independently.

## 4.4 The Boundary Between Identity and Consciousness

The Entity ID, memory continuity, and state continuity are attributes that can be managed in engineering terms.

They cannot prove:

- that the entity has subjective experience;
- that the entity possesses self-consciousness;
- that the entity has genuine emotion;
- that the entity retains continuity of subjective experience after copying;
- that the entity shares the same mechanisms of consciousness as biological life.

ADNL does not treat these unproven propositions as established facts of the architecture.
# Chapter 5: AI Creator — A System for Creating Artificial Intelligence Entities

## 5.1 The Role of AI Creator

AI Creator is one of the core functional domains of ADNL Studio.

It is responsible for helping users create new artificial intelligence entities, rather than merely loading models or running existing inference services.

AI Creator can create:

- entities that use an existing Transformer;
- entities that use an MoE;
- native SNN entities;
- entities with hybrid neural architectures;
- non-embodied entities;
- virtually embodied entities;
- entities that will in the future be connected to real robots or external devices.

## 5.2 Two Modes of Creation

### Mode A: Creation Based on an Existing Model

The user imports an existing model and configures:

- the model version;
- the runtime environment;
- the memory system;
- online learning capabilities;
- sensory interfaces;
- motor interfaces;
- developmental rules;
- the entity's initial state.

This mode is suitable for leveraging the capabilities of existing models and reducing the cost of developing from scratch.

### Mode B: Creation from an Architectural Blueprint

The user selects or designs a neural architectural blueprint, and the platform then builds the corresponding brain structure.

Examples include:

- Transformer architectural blueprints;
- MoE architectural blueprints;
- SNN architectural blueprints;
- hybrid brain blueprints.

The platform can generate the model structure, connectivity relationships, parameter initialization schemes, and training configurations.

However, generating a structure does not mean that the entity has already developed autonomously.

## 5.3 AI Architect

AI Architect is an assistive design agent within AI Creator.

Based on the user's goals, it can propose:

- brain structure schemes;
- sensory configurations;
- body designs;
- memory structures;
- learning rules;
- developmental rules;
- resource budgets;
- experimental schemes.

AI Architect is not the brain of the entity being created.

The structures it generates are artifacts of human design and must be recorded separately from changes produced autonomously by the entity.

## 5.4 Safety and Review

AI Architect should not be granted unlimited permission to directly modify core runtime state.

The recommended workflow is:

```text
User Requirements
   |
   v
AI Architect
   |
   v
Design Scheme
   |
   v
Schema / Resource / Safety Validation
   |
   v
Diff Review
   |
   v
Approval
   |
   v
ADNL Core
```

All structural modifications must:

- pass Schema validation;
- pass resource budget checks;
- pass permission checks;
- produce a reviewable diff;
- support versioning;
- support rollback;
- record the source of the modification.

# Chapter 6: Memory, Learning, and Developmental Mechanisms

## 6.1 Four Types of Change Must Be Accounted for Separately

ADNL divides system change into four categories:

1. online learning;
2. development;
3. consolidation;
4. evolution.

These four mechanisms can cooperate with one another, but they must not be conflated.

## 6.2 Online Learning

Online learning is the process by which an entity changes its computational state on the basis of experience during operation.

It may include:

- changes in synaptic weights;
- parameter updates;
- memory writes;
- strategy adjustments;
- changes in routing preferences;
- local structural adjustments permitted by the learning rules.

For a Transformer, online learning may employ:

- external memory updates;
- retrieval and index updates;
- LoRA or other parameter-efficient updates;
- controlled incremental training;
- updates to independent strategy modules;
- reviewable routing or adapter updates.

For an SNN, the following may be employed:

- STDP;
- three-factor learning rules;
- short-term synaptic plasticity;
- homeostatic plasticity;
- local weight updates.

All updates should record:

- the time at which the update occurred;
- the triggering experience;
- the learning rule used;
- the state before and after the update;
- whether human intervention was involved;
- whether the update passed validation.

## 6.3 The Memory System

ADNL memory cannot be understood merely as a chat-history file.

A layered design is recommended:

### A. Working Memory

Stores the current task, short-term context, active goals, and temporary state.

### B. Episodic Memory

Stores the events, environmental states, actions, and outcomes that the entity has experienced.

### C. Semantic Memory

Stores facts, concepts, and knowledge relationships formed from experience.

### D. Procedural Memory

Stores repeatable skills, action strategies, and task workflows.

### E. Body and Environment Memory

Stores body structure, sensor characteristics, motor capabilities, environmental regularities, and historical interaction records.

### F. Developmental History

Stores the structural changes, capability changes, and learning processes that the entity has undergone at different stages.

The memory system must support provenance tracking and version management.

Knowledge from model pre-training cannot automatically be classified as the entity's own lived experience.

## 6.4 Developmental Mechanisms

Development differs from online learning.

Online learning primarily changes the parameters or state of an existing system; development, by contrast, can change the system's structure, capability composition, and mode of organization.

ADNL developmental mechanisms may include:

- neurogenesis;
- neuronal pruning;
- synaptogenesis;
- synaptic pruning;
- formation of local networks;
- formation of functional modules;
- expansion of sensory channels;
- changes in body structure;
- critical periods;
- adjustments to developmental rules.

Developmental rules should be versioned, and the cause and result of each structural change should be recorded.

For Transformer/MoE systems, brain-structure development may adopt more conservative approaches:

- adding adapters;
- adding experts;
- adjusting expert routing;
- expanding memory modules;
- generating new task modules;
- changing the connections or invocation relationships between modules.

Whether such operations constitute entity development depends on whether they are produced by the entity's developmental rules or autonomous processes, not merely on the fact that an engineer modified the model.

## 6.5 Consolidation Mechanisms

Consolidation is the process of transforming short-term experience into more stable long-term capabilities.

It may include:

- experience replay;
- memory organization;
- selection of important events;
- knowledge integration;
- parameter updates;
- skill compression;
- handling of conflicting memories.

Consolidation should not overwrite the original records of experience.

The original data, processing results, and final memory should all remain traceable.

## 6.6 Evolutionary Mechanisms

Evolution occurs primarily across multiple entities or multiple genomic schemes.

It may include:

- genome encoding;
- encoding of developmental rules;
- creation of entity populations;
- selection mechanisms;
- mutation;
- recombination;
- multi-generational controlled experiments.

ADNL does not recommend, by default, directly inheriting all of an adult entity's learned weights to the next generation.

Priority should be given to studying inheritable structural encodings, developmental rules, and initial parameter schemes.

Evolutionary results must record the parents, offspring, selection pressures, and experimental conditions.

# Chapter 7: The Bidirectional Embodiment Transition System

## 7.1 Embodiment Is Not the Entity's Identity Itself

In ADNL, the body is one of the interfaces through which an entity interacts with the environment, and one of its runtime carriers.

The Entity and the body should be managed separately.

This makes it possible to support:

- connecting a non-embodied entity to a virtual body;
- replacing a virtual body;
- removing a body;
- reconnecting to a new body;
- migrating from a simulated environment to other interfaces;
- transferring capabilities between different bodies.

## 7.2 Two Modes of Creation

### Non-Embodied Entities

These do not possess a virtual or physical body, but can receive information and produce outputs through text, images, sound, APIs, or other digital interfaces.

### Embodied Entities

These possess one or more body interfaces.

A body may include:

- visual sensors;
- auditory sensors;
- tactile sensors;
- proprioception;
- joints;
- actuators;
- motor control interfaces;
- environment interaction interfaces.

## 7.3 Bidirectional Transition

ADNL should support:

```text
Non-Embodied
   |
   v
Connect to a Body
   |
   v
Embodied
   |
   v
Replace the Body
   |
   v
Newly Embodied
   |
   v
Detach from the Body
   |
   v
Non-Embodied
```

These transitions should not create a new Entity by default.

However, a transition may cause part of the state to become non-transferable or lost.

## 7.4 The Five-Step Transition Protocol

A five-step protocol is recommended:

1. Snapshot: save the entity's current state.
2. Compatibility Analysis: analyze the compatibility between the old and new bodies and the internal state.
3. State Mapping: perform state mapping.
4. Validation: check the migrated data and behavioral interfaces.
5. Commit or Rollback: commit or roll back.

## 7.5 The Four-Level State Preservation Classification

During a transition, state should be classified as follows:

| Classification | Meaning |
| --- | --- |
| Preserved | Can be preserved as-is |
| Transformed | Can be mapped, but its form of representation changes |
| Inaccessible | The state still exists, but the current body or interface cannot access it |
| Lost | The state cannot be preserved or recovered |

Inaccessible and Lost must be distinguished.

For example, an entity may originally possess touch-related state; after switching to a body without tactile sensors, that state may be temporarily inaccessible, but it has not necessarily been lost.

## 7.6 State Preservation Does Not Equal Behavioral Continuity

A migration report must record separately:

- State Preservation;
- Behavioral Continuity.

Successful state preservation does not mean that behavioral capability is necessarily continuous.

For example, an entity's memory and parameters may migrate in full, while the new body's joint layout, range of motion, and sensor distribution may be entirely different.

Behavioral continuity therefore requires independent experimental measurement and cannot be judged solely on the basis of successful data migration.

## 7.7 Current Prototype Status

According to the prototype acceptance report currently submitted:

- non-embodied to embodied transition has completed prototype validation;
- embodied to new-body transition has completed prototype validation;
- embodied to non-embodied transition has completed prototype validation;
- the five-step protocol has been implemented;
- the four-level state classification has been implemented;
- failure rollback has been verified;
- the Entity ID remains unchanged throughout the transition process;
- Behavioral Continuity is still marked as NOT_MEASURED.

Embodiment Transition can therefore currently be marked as closed at the prototype level, but this does not warrant the claim that behavioral capability has achieved lossless migration between different bodies.

# Chapter 8: The Sensory, Motor, and Environment Closed Loop

## 8.1 Sensory Input Discipline

An ADNL entity should not directly read the complete true state of the environment during normal autonomous operation.

The following structure is recommended:

```text
Environment
    |
    v
Sensor System
    |
    v
Sensory Encoding
    |
    v
Brain
```

The environment may possess a true state, but the entity can obtain information only through its configured sensory interfaces.

This prevents the model from directly reading the answers during experiments.

## 8.2 Motor Output Discipline

Motor output should pass through independent decoding and execution interfaces:

```text
Brain
  |
  v
Motor Decoding
  |
  v
Body Controller
  |
  v
Environment
```

The brain cannot directly modify the true state of the environment or the body during normal autonomous operation.

If an experiment requires direct intervention, it must be marked as an experimental intervention and written to the log.

## 8.3 Reward and Modulation

Reward, intrinsic motivation, and other modulatory signals should enter the learning system through explicit interfaces.

Reward must not be written directly into parameter weights and then claimed as autonomous learning by the entity.

The following should be recorded:

- the source of the reward;
- the method of computation;
- the time of input;
- the scope of effect;
- whether it constitutes external expert guidance;
- whether it participates in model selection.
# Chapter 9: The Runtime Kernel and Engineering Architecture of ADNL

## 9.1 Overall Three-Layer Architecture

ADNL is recommended to adopt a three-layer structure:

### Layer 1: ADNL Core

The core simulation and entity runtime kernel.

It is primarily responsible for:

- Entity state;
- Model scheduling;
- Instance lifecycle;
- Simulation Clock;
- The sensory-motor closed loop;
- Learning and development;
- State transitions;
- Checkpoints;
- Event recording.

The Core is the sole holder of simulation truth.

### Layer 2: Runtime Adapters

Responsible for connecting different models, physics engines, runtime environments, and external devices.

For example:

- Transformer Runtime Adapter;
- MoE Runtime Adapter;
- SNN Runtime Adapter;
- MuJoCo Adapter;
- External robot interfaces;
- File and data adapters.

Adapters should not become independent holders of simulation truth.

### Layer 3: ADNL Studio

Responsible for project management, creation, observation, experimentation, debugging, and visualization.

Studio should not directly modify the Core's internal memory.

It must communicate with the Core through well-defined APIs and command interfaces.

## 9.2 Command, Event, Snapshot, Query

Communication is recommended to be divided into four categories:

| Type | Role |
| --- | --- |
| Command | Requests that the system perform an operation |
| Event | Reports an event that has already occurred |
| Snapshot | Provides a snapshot of the state at a given moment |
| Query | Queries read-only information |

For example:

- Creating an Entity: Command;
- Entity creation completed: Event;
- Current Entity state: Snapshot;
- Querying the Entity list: Query.

Both the AI Architect and Studio should follow the same command discipline.

## 9.3 Deterministic Simulation Clock

ADNL should adopt a unified Simulation Clock.

It is recommended to use integer ticks, with an initial baseline of 0.1ms.

Different subsystems may adopt different operating cycles, but they must declare their cycle multiples.

Data exchange across subsystems should be completed at explicit tick boundaries.

The wall clock must not be allowed to directly determine simulation results.

## 9.4 Reproducibility

It is recommended to define three reproducibility levels:

- R1: Bit-for-bit identical under the same build environment;
- R2: Run across hardware, with results satisfying predefined tolerances;
- R3: Statistical comparison across backends.

Checkpoints should at least save:

- Entity state;
- Model and parameter versions;
- Memory state;
- Random number generator state;
- Event queue;
- Developmental state;
- Task state;
- Body topology;
- Experiment configuration.

## 9.5 Data Storage

It is recommended to adopt a project directory together with multi-layered data formats:

- TOML: project definitions and configuration;
- Content-addressed binary: large models, states, and checkpoints;
- SQLite: metadata and indexing;
- Parquet: time-series experimental data.

Experiment identity should be bound to the definition hash.

This can prevent different experiment configurations from being mistaken for the same experiment.

# Chapter 10: The Experimental Validation System

## 10.1 Why Independent Validation Is Needed

Artificial intelligence systems easily perform well in demonstration environments, yet fail to repeat their success under new conditions.

Therefore, ADNL must make experimental validation part of the architecture.

Experiments should distinguish among:

- The training set;
- The validation set;
- The final test set;
- Exploratory experiments;
- Confirmatory experiments.

The final test set must not be used to repeatedly select models or adjust parameters.

## 10.2 Requirements for Reproducible Experiments

Each experiment should at least record:

- Entity ID;
- Model Version;
- Experiment Definition Hash;
- Kernel Seed;
- Training Seed;
- Evaluation Seed;
- Environment configuration;
- Body configuration;
- Training process;
- Proportion of expert guidance;
- Test conditions;
- Definition of success;
- Result statistics;
- Checkpoint provenance.

Different types of random seeds must be managed separately; a single integer label cannot be treated as a complete randomness control scheme.

## 10.3 Reporting of Results

It is recommended to report:

- The mean;
- The median;
- The standard deviation;
- The interquartile range;
- The paired effect size;
- Confidence intervals;
- The success rate;
- Confidence intervals for the success rate;
- The individual results for each random seed;
- Failure cases.

Presenting only the best seed or the best checkpoint is not permitted.

## 10.4 Discipline Regarding Human Intervention

The training phase may use expert guidance, but its proportion and source must be recorded.

The final autonomous test must disable real-time expert action input.

If the final test still has actions provided by an expert, then what is being tested is not the entity's ability to complete the task autonomously.

# Chapter 11: Current Experimental Status of Phase 0 and Gate C

## 11.1 The Goal of Phase 0

The goal of Phase 0 is to validate a minimal closed loop:

- A simple body;
- A runnable environment;
- A set of sensory encodings;
- A set of motor decodings;
- A small-scale nervous system;
- A learning mechanism;
- A repeatably executable task;
- Checkpoints and replay;
- Quantifiable experimental metrics.

It is not intended to prove that complete artificial life has already been achieved.

## 11.2 Initial Baseline Results

Early Phase 0 experimental reports showed:

- The complete system exhibited behavioral improvement after training;
- Performance remained essentially unchanged when learning was disabled;
- After sensory and motor decoding were disconnected, results degraded to near the stationary baseline;
- Sensory velocity encoding and learning-rule adjustments brought measurable changes;
- Some curriculum and learning-rule experiments did not bring stable gains, and were therefore not adopted.

Early Gate A and Gate B achieved PASS, while Gate C was PARTIAL.

## 11.3 The Gate C Confirmatory Experiment

This version adopts independent confirmatory seeds and held-out testing.

According to the currently submitted results:

| Item | Result |
| --- | --- |
| Kernel Seeds | 100–119, 20 in total |
| Held-out Seed | 555 |
| Final expert intervention | None |
| Post median | 0.272m |
| Median improvement | 10.7% |
| Bootstrap 95% CI | [3.9%, 25.5%] |
| Better than the frozen control | 18/20 |
| Better than the stationary baseline | 15/20 |
| Total number of successes | 22/400 |
| Overall success rate | 5.5% |

## 11.4 Gate C Adjudication

The current results support the following conclusions:

1. The complete learning system shows a positive difference relative to the frozen control.
2. The median improvement of the paired results reaches 10.7%.
3. The Bootstrap 95% confidence interval excludes zero improvement.
4. Among the 20 independent confirmatory seeds, 18 are better than the frozen control.
5. Among the 20 independent confirmatory seeds, 15 are better than the stationary baseline.
6. The directional threshold for the stationary baseline requires at least 16/20, so this item did not pass.
7. The overall success rate is only 5.5%, indicating that actual task-completion capability remains limited.

Therefore:

**Gate C remains PARTIAL.**

Recommended status:

```text
GATE_C_PARTIAL_LEARNING_EFFECT_SUPPORTED
GATE_C_CONFIRMATORY_STABILITY_NOT_PASSED
```

This means that the current experiment has already provided evidence for the existence of a learning effect, but has not demonstrated that the learning effect meets the acceptance standard under the predetermined cross-seed stability threshold.

PARTIAL must not be rewritten as PASS.

## 11.5 Arrangements for the Next Stage

Follow-up research on Gate C and Phase 1 can proceed in parallel.

The Phase 1 read-only observer should not wait for Gate C to pass completely.

Subsequent research on learning mechanisms should:

- Preserve the current experimental version;
- Analyze failure trajectories;
- Examine differences across seeds;
- Study the stability of the learning mechanism;
- Design new independent confirmatory experiments;
- Maintain isolation of the final test;
- Not overwrite the existing confirmatory results.

# Chapter 12: The Positioning and Functional Domains of ADNL Studio

## 12.1 ADNL Studio Is Not ADNL Itself

ADNL is the architecture.

ADNL Studio is a development platform based on ADNL.

Studio is responsible for creating, configuring, running, and observing ADNL entities, but it cannot replace the Core as the source of system runtime truth.

## 12.2 Principal Functional Domains

It is recommended to include:

1. Project Explorer: project management.
2. AI Creator: creation of artificial intelligence entities.
3. Entity Explorer: browsing and management of entities.
4. Brain Architect: brain architecture design.
5. Neural Viewer: observation of neural activity and structure.
6. Memory Studio: memory system management.
7. Development Studio: developmental rules and structural changes.
8. Embodiment Studio: management of the body and embodiment interfaces.
9. Simulation Monitor: monitoring of runtime state.
10. Experiment Studio: experiment configuration and result analysis.
11. Model Integration: integration of models such as Transformer, MoE, and SNN.
12. Version & Checkpoint Manager: version and checkpoint management.

## 12.3 The Phase 1 Minimal Observer

Phase 1 should give priority to implementing:

- Project Explorer;
- Entity Explorer;
- Neural Viewer;
- Body Viewer;
- Simulation Monitor;
- Experiment Viewer.

In the initial stage, all advanced features should not be crammed into Studio.

The goal of the first stage is reliable observation and management of the existing Core, rather than first building a huge editor shell.

## 12.4 Isolation Between the UI and the Core

The UI may obtain data only through Query, Snapshot, and Event.

Future features such as Pause, Resume, Step, Save Checkpoint, and Create Entity must go through the Command Gateway.

UI lag must not change the simulation step size.

A UI crash must not corrupt Core state.

# Chapter 13: Design for Integrating Transformer/MoE Brains with ADNL

## 13.1 General Principles

ADNL should not treat Transformer or MoE as the entire entity.

They are brain computation components.

An ADNL entity using Transformer/MoE requires at least:

- An independent Entity;
- Persistent memory;
- Input and output interfaces;
- An online learning or adaptation mechanism;
- Lifecycle management;
- Versions and checkpoints;
- A traceable experimental history.

## 13.2 Recommended Architecture

```text
ADNL Entity
                        |
              Entity State Manager
                        |
        +---------------+---------------+
        |               |               |
   Brain System     Memory System   Development System
        |               |               |
 Transformer / MoE   Episodic / Semantic   Rules / Structure
        |               |               |
        +---------------+---------------+
                        |
              Sensory-Motor Interface
                        |
                  Body / Environment
```

This is a logical structure; it does not require every module to run in the same process.

## 13.3 Connecting Transformer/MoE to Memory

A Transformer/MoE brain can use long-term memory through the Memory API.

It is recommended to distinguish among:

- The current context;
- Working memory;
- Episodic memory;
- Semantic memory;
- Procedural memory;
- Body memory.

Memory reads and writes must record their provenance.

The fact that a model already knew something during pretraining must not be recorded as an event that the Entity itself experienced.

## 13.4 Online Learning for Transformer/MoE

Online learning can adopt a layered design.

### Layer 1: No Modification of Base Parameters

Adaptation is achieved through external memory, retrieval, state variables, and task experience.

The advantages are safety, rollback capability, and lower resource cost.

However, this should not be mischaracterized as learning having occurred in the weights of the base neural network.

### Layer 2: Local Parameter Updates

LoRA, adapters, or other parameter-efficient fine-tuning techniques are used.

All parameter updates must have version, checkpoint, and validation records.

### Layer 3: Structural Changes

Under the permitted developmental rules:

- Adding experts;
- Deleting or deactivating experts;
- Adjusting expert routing;
- Adding modules;
- Changing module connections;
- Adjusting the memory structure.

Structural changes must pass resource and compatibility checks.

### Layer 4: Retraining or Base Model Upgrading

This is the highest-cost and highest-risk approach.

It may lead to behavioral changes, capability degradation, or forgetting.

It should not be executed without review during ordinary online operation.

## 13.5 Sensory and Motor Interfaces

A Transformer/MoE brain should not directly read the internal state of the physics engine.

A unified sensory and motor API should be used.

Sensory input:

```text
Environment
    |
Sensor Adapter
    |
Observation Schema
    |
Perception Encoder
    |
Brain
```

Motor output:

```text
Brain
    |
Action Schema
    |
Motor Decoder
    |
Body Controller
    |
Environment
```

For multimodal Transformers, visual, audio, spatial, or other encoders may be used.

For text-based Transformers, interaction may also take place through structured text or digital interfaces, but it must be made clear that this constitutes a digital interface and is not equivalent to real visual or tactile perception.

## 13.6 Embodiment Transition for Transformer/MoE

When the body is changed, it should not be assumed that the brain's internal state can automatically be compatible with the new body.

For example:

- The old body has two robotic arms;
- The new body has only one robotic arm;
- The old body has vision and touch;
- The new body has only vision;
- The old body uses a continuous action space;
- The new body uses a discrete action space.

Action mappings, sensor mappings, and capability validation need to be re-established.

Memory can be retained, but the original action policies may need to be relearned.

Therefore, a body migration report must separately record:

- Memory retention;
- Model state retention;
- Input interface mapping;
- Output interface mapping;
- Action capability validation;
- Behavioral continuity.
# Chapter 14: Distinguishing Model Capability, Individual Learning, and Developmental Achievement

This is a core research discipline that ADNL must enforce strictly.

## 14.1 Base Capability

The following capabilities ordinarily belong to the model or the base:

- pre-trained language capability;
- pre-trained visual capability;
- pre-trained audio capability;
- pre-existing knowledge;
- pre-existing reasoning capability;
- expert specialization formed during pre-training;
- manually preset network structures;
- manually designed body controllers.

These capabilities may be used by an individual, but they cannot be counted directly as achievements of the individual's autonomous learning.

## 14.2 Individual Learning Achievement

The following changes may, after rigorous controlled comparison, be counted as individual learning achievements:

- new memories formed by the individual from its own experience;
- improvement in task performance achieved by the individual through online learning;
- new action strategies formed by the individual;
- adjustments in behavior made by the individual in a new environment;
- updates to local parameters made by the individual through experience;
- improvement in the individual's prediction of environmental regularities.

Before-and-after controls, records of experiential provenance, and independent tests are required.

## 14.3 Individual Developmental Achievement

The following changes may, when the conditions concerning developmental provenance are satisfied, be counted as individual developmental achievements:

- changes in neural structure;
- formation of new modules;
- reorganization of network connections;
- autonomous formation of expert structures;
- new capabilities produced by developmental rules;
- changes in body topology;
- expansion of the sensory system;
- capability changes resulting from long-term development.

If such changes are created directly by engineers, they should be recorded as manual design rather than as the individual's autonomous development.

## 14.4 Recommended Attribution Table

| Phenomenon | Default Attribution |
| --- | --- |
| Language capability acquired after importing a pre-trained Transformer | Base capability |
| Expert routing present after importing a pre-trained MoE | Base capability |
| An expert module added manually | Manual design |
| Memory changed by the individual's experience | Individual learning |
| Task performance improved by the individual through controlled training | Individual learning |
| New connections formed by the individual in accordance with developmental rules | Individual development |
| Network manually restructured by engineers | Manual design |
| Actions relearned by the individual after changing bodies | Individual learning |
| A new body structure formed by the individual through developmental rules | Individual development |
| A new Entity produced by copying a model | Creation of a new individual; not equivalent to autonomous development |

# Chapter 15: Resource Budgets and Scaling

## 15.1 Starting at Small Scale

ADNL should not assume that an ordinary computer can run a human-brain-scale neural system in real time.

The current engineering objective is first to establish small-scale individuals that can be run, observed, and reproduced.

Early scale tiers may serve as references for experimental planning:

| Tier | Neuron Scale | Synapse Scale | Role |
| --- | --- | --- | --- |
| T0 | Approximately 1,000 | Model-dependent | Toy-scale closed-loop validation |
| T1 | Approximately 10,000 | Approximately 1,000,000 | Target tier awaiting empirical measurement |
| T2 | Approximately 100,000 | Approximately 10,000,000 | Offline or constrained operation |
| T3 | Approximately 1,000,000 | Approximately 100,000,000 | Batch-processing research target |

These figures are planning tiers, not commitments regarding performance already achieved.

## 15.2 CPU First

ADNL should retain the ability to run at small scale on a CPU.

A GPU may serve as an optional acceleration backend, but it should not be an absolute prerequisite for running the minimal system.

Performance reports should include:

- CPU model;
- memory;
- GPU model;
- number of neurons;
- number of synapses;
- simulation speed-up factor;
- simulated ticks per second;
- memory usage;
- checkpoint size;
- experimental throughput.

The simulation speed-up factor of the existing Phase 0 environment is approximately 5.5×. This represents only an empirical anchor for the current configuration and cannot be extrapolated to larger networks or other model architectures.

## 15.3 Resource Budget Management

Each Entity and Instance should have an explicit resource budget.

This includes:

- CPU time;
- memory;
- GPU memory;
- disk space;
- model loading cost;
- memory storage;
- network permissions;
- plugin permissions.

When resources are insufficient, the system should be able to reduce its operating frequency, pause tasks, or refuse creation, rather than allowing the entire Studio to crash.

# Chapter 16: Safety, Traceability, and System Governance

## 16.1 Plugin Isolation

The plugin system should support:

- process isolation;
- permission declarations;
- resource quotas;
- crash recovery;
- version compatibility checking;
- data interface validation.

Process isolation does not mean that licensing obligations are automatically resolved.

## 16.2 Review of AI-Generated Artifacts

Structures, code, model configurations, and developmental rules produced by AI Creator and AI Architect should undergo:

1. sandbox validation;
2. schema checking;
3. resource checking;
4. permission checking;
5. difference review;
6. versioning;
7. execution after approval;
8. rollback-capable record-keeping.

## 16.3 Experimental Traceability

All important state changes should have a provenance:

- user operations;
- AI Architect;
- automatic learning;
- developmental rules;
- environmental events;
- experimental interventions;
- model upgrades.

The system must be able to answer:

**When did a given capability appear? By what data or event was it triggered? Was it created manually, or did it form autonomously within the individual? Has it been validated in independent tests?**

# Chapter 17: Limitations and Open Problems

## 17.1 The Problem of Consciousness

ADNL does not provide a proof of the emergence of consciousness.

Even if the current system possesses:

- an independent identity;
- long-term memory;
- continuous operation;
- online learning;
- embodied interaction;
- self-state recording;

it cannot thereby be proven to possess subjective experience.

These attributes are engineering functions, not sufficient evidence of consciousness.

## 17.2 The Problem of Emotion

The system can establish emotional-state variables, value-modulation mechanisms, and behavioral-tendency models.

Such implementations, however, cannot automatically prove that the system possesses genuine emotional experience identical to that of humans.

Research reports should distinguish among:

- emotion simulation;
- emotional-state modeling;
- behavioral modulation;
- subjective emotional experience.

The last of these cannot at present be confirmed directly through ADNL's engineering acceptance procedures.

## 17.3 The Problem of Autonomous Development

Current prototype validation principally covers object lifecycles, state transitions, and small-scale learning closed loops.

It has not yet been demonstrated that a complex brain can, over long-term operation, autonomously form organizational structures analogous to those of biological neural systems.

## 17.4 The Problem of Cross-Body Transfer

State preservation has already received prototype-level validation.

Behavioral continuity, however, still requires independent testing.

## 17.5 The Problem of Online Learning in Transformers and MoE

Continual learning in Transformers and MoE faces:

- catastrophic forgetting;
- the cost of parameter updates;
- data contamination;
- behavioral drift;
- changes in safety boundaries;
- version compatibility problems;
- instability in expert routing.

ADNL needs to control these risks through hierarchical memory, local updates, versioning, and rollback mechanisms.

## 17.6 The Problem of Scale

The success of a small-scale CPU system cannot prove that a large system can run in real time.

Complex relationships exist among the number of neurons, the number of synapses, the number of model parameters, and simulation speed.

Scaling must be governed by actual benchmark tests.

# Chapter 18: Future Research and Development Roadmap

## 18.1 Phase 0: Minimal Closed Loop

Objectives:

- establish a runnable minimal individual;
- complete a sensorimotor closed loop;
- validate basic learning mechanisms;
- establish experiments and checkpoints;
- validate basic reproducibility.

Current status:

- Gate A: PASS;
- Gate B: PASS;
- Gate C: PARTIAL;
- C++ Core migration: partially validated.

## 18.2 Phase 1: Minimal Studio

Objectives:

- project loading;
- Entity Explorer;
- read-only Snapshot;
- Neural Viewer;
- Body Viewer;
- Simulation Monitor;
- Experiment Viewer;
- Command Gateway;
- event subscription and error isolation.

In its early stage, Phase 1 will center on a read-only observer.

## 18.3 Phase 2: Expansion of Memory, Sensation, and Development

Objectives:

- a more complete memory system;
- multimodal sensation;
- more complex bodies;
- developmental rules;
- enhanced state transitions;
- richer experimental tools.

## 18.4 Phase 3: Individual Populations and Evolution

Objectives:

- multi-Entity management;
- genome encoding;
- inheritance of developmental rules;
- selection and variation;
- multi-generational controlled experiments.

## 18.5 Phase 4: Multiple Architectures and Scaling

Objectives:

- Transformer integration;
- MoE integration;
- hybrid brains;
- larger-scale SNNs;
- multiple runtime backends;
- cross-body and cross-environment transfer;
- larger-scale experiments.

The stages above constitute a plan; they do not imply that all functions have already been implemented or have passed acceptance.

# Chapter 19: Conclusion

ADNL proposes a system architecture centered on independent artificial-intelligence individuals.

It manages Model, Entity, Instance, and Version separately, and incorporates memory, learning, development, consolidation, evolution, and embodiment transition into a unified lifecycle system.

ADNL does not require the brain to adopt any single neural network. Transformers, MoE, SNNs, and hybrid neural architectures can all serve as the computational basis of the brain.

This design enables the platform to support two principal research and development routes simultaneously:

1. Using existing advanced models to create artificial-intelligence individuals with independent identities, memories, and lifecycles.
2. Starting from basic neural structures to investigate native neural activity, learning, and developmental mechanisms.

The two routes can coexist, but base capability, manual design, individual learning achievement, and individual developmental achievement must be distinguished.

The current prototype has already provided prototype-level validation of the core objects and protocols of Entity Foundation and Embodiment Transition. The Phase 0 learning experiments have also provided positive evidence of a learning effect, but Gate

The true value of ADNL does not lie in prematurely announcing that artificial life has been born, but in establishing a unified technical framework within which artificial-intelligence individuals can be created, run, observed, validated, and studied continuously.

Whether future ADNL systems can form more complex capacities for autonomous learning, structural development, and cross-environment adaptation still needs to be demonstrated progressively through independent, rigorous, and reproducible experiments.

**ADNL is the architecture of artificial-intelligence individuals. ADNL Studio is the platform for creating and studying these individuals.**

Together, the two constitute a research and development system oriented toward the long-term study and engineering realization of artificial-intelligence individuals.

# Appendix A: Glossary

| Term | Definition |
| --- | --- |
| ADNL | Artificial Developmental Neural Life System |
| ADNL Studio | A development platform based on the ADNL architecture |
| Model | A neural network or other computational model |
| Entity | An artificial-intelligence individual possessing an independent identity and lifecycle |
| Instance | A running instance of an Entity in a given environment |
| Version | A version record of a model, an individual definition, or an experimental configuration |
| AI Creator | The functional domain for creating artificial-intelligence individuals |
| AI Architect | An intelligent tool that assists in designing artificial-intelligence individuals |
| Embodiment | Interaction with the environment through a body and sensors |
| Non-embodied | Non-embodied interaction through digital interfaces or similar means |
| SNN | Spiking Neural Network |
| Transformer | A neural-network architecture based on the attention mechanism |
| MoE | Mixture of Experts |
| STDP | Spike-Timing-Dependent Plasticity |
| Gate C | The experimental gate in Phase 0 for confirmatory validation of learning effects and stability |
| State Preservation | State preservation |
| Behavioral Continuity | Behavioral continuity |

# Appendix B: Summary of Current Status

| Item | Current Status |
| --- | --- |
| Entity Foundation | PASS — PROTOTYPE CLOSED |
| Embodiment Transition | PASS — PROTOTYPE CLOSED |
| Gate A | PASS |
| Gate B | PASS |
| Gate C | PARTIAL |
| C++ Core Migration | PARTIAL PASS |
| Phase 1 Read-only Observer | APPROVED TO START |
| Behavioral Continuity | NOT MEASURED |
| Full Phase 0 Closure | NOT CLOSED |

**Important note:**

The prototype acceptance results and experimental results in this paper are drawn from project submission reports. The paper summarizes them at the architectural level; this does not amount to the author of this paper having independently run all of the tests or reviewed the complete source code. Subsequent engineering acceptance should still be based on reproducible tests, source-code review, and formal experimental records.

<!-- Note: In Chapter 19, the original text is truncated at "but Gate"; it has been retained as-is. -->
