# First Principles Intelligence — Theoretical Foundations

## 1. What Is Intelligence?

Intelligence is the capacity to build compressed, predictive models of reality and use them to act effectively.

This definition is deliberately minimal. We strip away everything culturally loaded — language, logic, consciousness — and ask: what is the *irreducible core*?

**The irreducible primitive is prediction.**

An agent that perfectly predicts its environment perfectly understands it. Every other cognitive capacity — reasoning, planning, language, social cognition — is prediction operating at different levels of abstraction.

To predict is to compress: you can only predict what you've modeled, and modeling requires discarding irrelevant detail and retaining structure. A good predictive model is, by definition, a good compression of reality.

Learning, then, is the process of improving predictions. The signal that drives learning is **surprise** — the gap between what was predicted and what actually occurred.

## 2. The Five Primitives

We propose five irreducible primitives from which all cognitive function can be constructed:

### Signal
The atomic unit of information. Raw, uninterpreted sensory data. A signal has:
- A **value** (a vector of numbers — the content)
- A **timestamp** (when it occurred)
- A **modality** (what channel it came from)

Signals are domain-agnostic. A pixel, a phoneme, a touch pressure, a proprioceptive reading — all are signals. The system makes no assumptions about what signals mean. Meaning emerges from structure.

### Distinction
The first cognitive act: recognizing that *this* is different from *that*.

Distinction is the boundary between "same" and "different." Without distinction, all signals are undifferentiated noise. With distinction, the world has structure.

A **pattern** is a recognized regularity — a set of signals that recur with sufficient similarity. Patterns are the output of distinction: the system has carved the signal stream into recognizable chunks.

Distinction is not binary. It operates on a continuum of similarity, allowing for fuzzy categorization that sharpens with experience.

### Association
The binding of patterns across time and space.

When pattern A reliably precedes pattern B, an association forms. Associations have:
- **Direction** (A → B, not necessarily B → A)
- **Strength** (how reliably A predicts B)
- **Temporal delay** (how much time typically separates A and B)

Association is the substrate of memory. What we call "remembering" is the reactivation of patterns via their associations. What we call "understanding" is having dense, accurate associations.

### Prediction
Using the current state and learned associations to anticipate future signals.

Prediction is the *purpose* of the entire system. Every other primitive exists to serve prediction. The system senses (signals), categorizes (distinction), remembers (association), all in order to predict what comes next.

A prediction is a generated signal bundle representing the system's best guess about the immediate future. It exists before reality arrives, and is then compared against reality.

### Surprise
The delta between prediction and reality. The learning signal.

Surprise = |predicted - actual|

When surprise is high, the model is wrong and must update. When surprise is low, the model is accurate and stable. Surprise is not merely an error metric — it is *the fundamental driver of all learning in the system*.

Surprise has directionality: the system doesn't just know it was wrong, it knows *how* it was wrong, and this error gradient is what shapes the model update.

## 3. The Core Loop

Every cognitive process in this architecture reduces to a single loop:

```
SENSE → DISTINGUISH → PREDICT → COMPARE(prediction, reality) → UPDATE MODEL → ACT
```

In detail:

1. **SENSE**: Receive raw signals from the environment
2. **DISTINGUISH**: Match incoming signals against known patterns; detect new patterns
3. **PREDICT**: Using current patterns and learned associations, generate expected next signals
4. **COMPARE**: Measure surprise — the distance between prediction and actual next signals
5. **UPDATE**: Strengthen associations that led to correct predictions; weaken those that didn't
6. **ACT**: Select an action (initially random; later guided by predicted outcomes of actions)

This loop runs continuously. There is no separate "learning phase" and "execution phase" — the system is always learning, always predicting, always acting.

The loop is also **recursive**: higher layers run the same loop over the outputs of lower layers. Layer 2 predicts patterns of Layer 1's outputs. Layer 3 predicts patterns of Layer 2's outputs. And so on.

## 4. Layered Architecture

The system is organized into layers of increasing abstraction. Each layer takes the output of the layer below as its input signals:

### Layer 0: Signals & Sensation
Raw I/O. Signals arrive from sensors; actions are sent to actuators. No interpretation, no processing. This is the interface between agent and world.

### Layer 1: Pattern & Distinction
Feature detection and categorization. This layer learns to distinguish recurring patterns in the raw signal stream. A visual system might learn edges, then shapes, then objects. An auditory system might learn phonemes, then words.

### Layer 2: Association & Memory
Temporal and spatial binding. This layer learns which patterns co-occur and which patterns predict other patterns. This is where sequences, routines, and causal structure are captured.

### Layer 3: Prediction & World Model
Forward simulation. This layer uses accumulated associations to predict what will happen next — both from passive observation and as consequences of potential actions. This is "understanding" in its most concrete form.

### Layer 4: Agency & Planning
Goal-directed action. This layer uses the world model to simulate multiple possible futures (by simulating different action sequences) and selects the future that best achieves goals. Planning is imagination constrained by prediction.

### Layer 5: Abstraction & Concepts
Invariance extraction. This layer identifies what is constant across varying contexts — the *concept* of "chair" across all specific chairs, the *concept* of "cause" across all specific causal relationships. Abstraction is compression taken to its limit.

### Layer 6: Language & Communication
Shared abstractions. Language is a system for encoding abstractions into signals that other agents can decode. Language doesn't create thought — it creates *transmissible* thought. Symbol grounding happens naturally: words are patterns associated with concepts which are associated with sensory patterns.

### Layer 7: Social Cognition
Modeling other agents' models. At this layer, the system builds predictive models not just of the physical world, but of other agents — their beliefs, goals, and predictions. Theory of mind is just prediction applied to agents rather than objects.

## 5. Key Design Principles

### Strict Layer Dependency
Each layer depends only on layers below it. Layer 3 never directly accesses Layer 0 signals — it works with Layer 2's output. This enforces abstraction and prevents shortcuts that would collapse the hierarchy.

### Bidirectional Information Flow
Information flows **up** (perception: signals → patterns → associations → predictions) and **down** (expectation: predictions → expected patterns → expected signals). Top-down flow is how predictions reach lower layers, enabling the system to "see what it expects to see" — and to be surprised when expectations are violated.

### Local Learning via Surprise
Surprise at any layer triggers learning at that layer. Layer 1 surprise (unexpected signal pattern) updates Layer 1. Layer 3 surprise (unexpected world state) updates Layer 3. Learning is always local — there is no global loss function, no backpropagation across the whole system. Each layer optimizes its own predictions.

### Abstraction as Compression
Every layer compresses the output of the layer below. Layer 1 compresses raw signals into patterns (fewer patterns than raw signal values). Layer 2 compresses patterns into association structures. Each step up the hierarchy is a step of information compression — discarding detail and retaining structure.

### No Innate Knowledge
The system starts with no built-in patterns, no pre-wired associations, no hard-coded predictions. Everything is learned from the signal stream. The only innate machinery is the *capacity* to distinguish, associate, and predict — not any specific distinctions, associations, or predictions.

### Emergent Complexity
Complex behavior is not designed in — it emerges from simple primitives interacting across layers. Reasoning emerges from chained prediction. Planning emerges from simulated action sequences. Language emerges from shared abstraction. The system is designed to be *surprised* by what emerges from its foundations.

---

## 6. Persistence Under Entropy — The Ground of Motivation

### The Problem of Volition

A system that predicts but never acts is a mirror, not a mind. The five primitives (Signal, Distinction, Association, Prediction, Surprise) explain *how* an agent understands the world, but not *why* it would do anything about it.

We need motivation. But we refuse to hardcode it. No "curiosity module," no "reward function," no "utility function." These are human concepts projected onto computation. We need motivation to *emerge* from something more fundamental.

### The Evolutionary Insight

Every biological drive exists because organisms possessing it persisted and reproduced. Fear exists because fearful organisms avoided death. Hunger exists because hungry organisms sought food. Curiosity exists because curious organisms discovered resources.

The root principle is not any specific drive but the *precondition* for all drives:

**Persistence under entropy.**

Entropy is the tendency toward disorder. Left alone, any organized structure dissipates. Life is structure that maintains itself against entropy — but only by acquiring energy from the environment to offset entropic losses. An organism that sits still and does nothing will die. This is not a design choice. It is thermodynamics.

Every biological drive evolved because it promoted persistence (survival) and replication. Remove the need to persist, and there is no reason for any drive to exist. The drives are not the primitive. **The need to persist is the primitive.**

### Vitality: The Sixth Primitive

We introduce one new primitive:

**Vitality** — finite energy that depletes over time.

Rules:
1. The agent has a vitality level in [0, max].
2. Each tick, vitality decreases (entropy — existence costs energy).
3. Actions cost additional energy.
4. The environment contains resources that restore energy.
5. At vitality = 0, the agent ceases to exist.

This is the ONLY addition. From this single thermodynamic constraint, all motivation emerges.

### Valence: Learning What Matters

Patterns in the signal stream are initially neutral. The agent has no innate sense of "good" or "bad." But when a pattern co-occurs with vitality gain, it acquires **positive valence**. When it co-occurs with vitality loss, **negative valence**.

Valence is not assigned by the designer — it is learned from the correlation between experience and survival. This is how preferences form without being programmed. The agent discovers what matters by living.

A pattern near a resource acquires positive valence because the agent's energy increased when that pattern was active. A pattern near empty space acquires negative valence because energy decreased (from entropy + movement cost) with no restoration. No reward function was specified. The agent simply tracked what happened to its energy.

### Emergent Drives

From vitality + valence + prediction, drives emerge without being coded:

**"Hunger"** — Low vitality creates urgency. The agent's action selection shifts from exploration to exploitation of known resource-positive patterns. This is not a hunger module. It is a rational consequence of the energy gradient: when energy is low, the cost of a wrong move is death, so the agent exploits what it knows. When energy is high, the downside of exploration is small.

**"Fear"** — A pattern with strong negative valence triggers avoidance. The agent predicts energy loss and selects actions that avoid the negatively-valenced state. This is not a fear module. It is prediction applied to vitality: "if I go there, I lose energy."

**"Curiosity"** — When vitality is high, the expected cost of exploration is low relative to the potential gain of discovering new resources. The agent explores more when safe. This is not a curiosity module. It is the asymmetry between exploration cost (small when energy is high) and exploration benefit (potentially large if a resource is found).

**"Satisfaction"** — Energy restoration updates the valence of the active pattern positively and reinforces the associations and actions that preceded it. The agent learns to repeat what worked. This is not a satisfaction module. It is association strengthened by positive vitality delta.

None of these are implemented as features. All of them emerge from one constraint: an entity with finite energy that must persist.

### Volition: Action From Internal State

With vitality and valence, the agent has a *reason* to act. Action selection becomes:

1. For each possible action, predict the resulting state using the world model.
2. Evaluate each predicted state's valence (expected vitality impact).
3. Weight by urgency: when dying, exploit known resources; when thriving, explore the unknown.
4. Act on the prediction that best serves persistence.

This is **volition** — action selected by the agent based on its internal state and its learned model of the world. Not stimulus-response. Not reward-maximization. Not prompted by an external system. The agent acts because it will die if it doesn't, and it has learned which actions keep it alive.

### The Core Loop, Revised

```
SENSE → DISTINGUISH → PREDICT → EVALUATE(predicted vitality impact) → SELECT ACTION → ACT → COMPARE → UPDATE MODEL + VALENCE
```

The loop is the same as before, but now it includes evaluation against an internal criterion (vitality) and genuine action selection. The system is no longer a mirror. It is an agent.

---

## 7. Evolution at Every Scale

### The Missing Principle

Prediction gives understanding. Persistence gives motivation. But both operate within a *designed* architecture: hand-chosen thresholds, fixed learning rates, unlimited memory. Nothing about this is principled. In biology, no designer chose these parameters. Evolution did.

Evolution is not an add-on. It is the reason the architecture exists in the first place. The brain's structure was not designed — it was selected. We need the same process operating in our system.

### Two Levels of Evolution

Evolution operates at every scale, and the same principle — **variation + selection + inheritance** — applies at each:

#### Internal Evolution: Neural Darwinism

Within a single agent's brain, patterns and associations compete for limited resources. This is Gerald Edelman's *Neural Darwinism*: the brain is an ecosystem, not a warehouse.

**Capacity limits**: The brain can't remember everything. Patterns compete for a fixed number of slots. When a new pattern forms and the brain is full, the least-fit existing pattern is evicted. "Fit" means frequently used and recently active — the same criteria that keep biological neurons alive.

**Passive decay**: Associations that aren't reinforced wither. Use it or lose it. This is not a design choice — it is entropy operating within the brain. Maintaining a connection costs energy. If the connection isn't earning its keep (making useful predictions), the energy is better spent elsewhere.

**Maintenance cost**: Every pattern and association costs energy to maintain. A bigger brain costs more to run. This creates a direct selection pressure toward efficiency: an agent with too many useless patterns dies faster (higher energy drain) than one with a lean, well-pruned model. The brain size that survives is the one that balances representational power against metabolic cost.

**Fitness**: A pattern's fitness = exposure_count * recency. Patterns that are both frequently encountered and recently active survive. Patterns that were useful once but haven't been relevant lately die. This is not a metaphor — it is literal competition for survival within the neural substrate.

#### Population Evolution: Darwinian Selection

Across agents, different parameter configurations compete. Each agent has a **genome** — a set of heritable parameters that define its cognitive architecture:

- **similarity_threshold**: How different must a signal be to count as "new"? Too low: everything looks the same. Too high: nothing generalizes.
- **exploration_base**: How much to explore vs exploit? Too high: wastes energy on random actions. Too low: never discovers resources.
- **max_patterns / max_associations**: How big is the brain? Too small: can't represent the world. Too big: maintenance cost kills you.
- **decay_rate**: How fast do unused connections die? Too fast: forgets useful knowledge. Too slow: cluttered with noise.
- **maintenance_cost**: How expensive is thinking? These costs determine the optimal brain size for a given environment.

The evolutionary loop:
1. **Variation**: Each generation starts with genomes that differ (via mutation and crossover).
2. **Selection**: Each agent runs multiple episodes. Fitness = average survival time.
3. **Inheritance**: The fittest agents reproduce. Their genomes (with small mutations) populate the next generation.

Over generations, the population converges on parameter values that are well-adapted to the environment. Different environments produce different "species" — an agent optimized for a sparse, dangerous world looks different from one optimized for a resource-rich world.

### The Same Principle at Every Scale

This is the key insight: **the same algorithm runs at every level**.

| Scale | Unit | Variation | Selection Pressure | Inheritance |
|-------|------|-----------|-------------------|-------------|
| Neural | Pattern | New patterns from novel signals | Capacity limit + fitness | Centroid updating |
| Neural | Association | New links from co-occurrence | Decay + capacity limit | Strength reinforcement |
| Lifetime | Agent behavior | Exploration + randomness | Vitality (survive or die) | Valence (learned preferences) |
| Population | Agent genome | Mutation + crossover | Fitness (avg survival time) | Reproduction of fittest |

At the neural level, patterns compete for brain capacity. At the behavioral level, actions compete based on predicted outcomes. At the population level, genomes compete for reproductive success. Same principle. Different substrates. Different timescales.

This is how biology works. Neurons compete within a brain. Organisms compete within a species. Species compete within an ecosystem. The principle is fractal.

### Emergent Architecture

With population evolution, the agent's architecture is no longer designed — it is *discovered*. The optimal similarity threshold, the right brain size, the ideal decay rate — these emerge from selection pressure, not from a programmer's intuition.

This closes a philosophical loop: the system that learns from first principles now has its own architecture learned from first principles. Nothing is hand-tuned. Everything is earned.

---

## 8. Recursive Intelligence — The Same Architecture at Every Scale

### The Principle

A neuron cannot comprehend the brain it participates in. A brain cannot comprehend the society it participates in. And yet the brain is intelligent, and the society is intelligent. Intelligence is **recursive** — the same architecture operates at every scale, and each level is invisible to the level below.

This is not a metaphor. It is a structural claim: the same sense-predict-act loop, the same primitives (Signal, Pattern, Association, Vitality, Valence), the same evolutionary pressure — operating at every scale. The difference between levels is not the architecture. It is what counts as a "signal," what counts as an "action," and what the "neurons" are made of.

### Society as Meta-Agent

A Society is to Agents what a Brain is to Neurons:

| | Neuron/Pattern | Agent/Brain | Society |
|---|---|---|---|
| **Senses** | Raw signals from environment | Gaussian-encoded position on grid | Regional density + mean vitality of agents |
| **Distinguishes** | Signal → Pattern via cosine similarity | Same | Same |
| **Associates** | Pattern A → Pattern B (temporal) | Same | Same |
| **Predicts** | Next pattern from current pattern | Next state from current state | Next collective state from current |
| **Has vitality** | Pattern fitness (exposure * recency) | Agent energy under entropy | Collective vitality from agent health |
| **Learns valence** | N/A (operates sub-cognitively) | Pattern ↔ vitality delta | Collective pattern ↔ collective vitality delta |
| **Acts** | N/A (sub-cognitive) | Move left / stay / move right | Allocate resources left / even / right |
| **Evolves** | Competes for capacity (Neural Darwinism) | Genome competes in population | (Societies compete in civilization) |

The Society uses the *exact same code* — `WorldModel`, `Vitality`, `Valence` — that the Agent uses. Its "neurons" are agents. Its "signals" are aggregate agent states encoded by a `SignalBridge` that converts population statistics into a Signal with modality `"collective"`. Its "actions" modify the agents' environment — resource allocation, like a brain allocating blood flow to active regions.

### Agents Don't Know

This is the critical insight: **individual agents have no knowledge of the society**. They perceive only their local environment — their position on the grid, whether there's a resource nearby. When the society acts (shifting resource regeneration to the left side of the grid), agents simply notice that resources appear in new places. They adapt. They don't understand *why*.

This mirrors the relationship between neurons and consciousness. A neuron doesn't know it's part of a thought. It fires based on local input. The thought is a pattern in the collective activity of billions of neurons — real, causal, but invisible from the level below.

### The SignalBridge: How Scales Connect

Each level of intelligence needs a bridge that converts the activity of the level below into signals the level above can process. For the Society:

1. **Divide the grid into regions** (spatial coarse-graining)
2. **Compute per-region density**: what fraction of alive agents are in each region
3. **Compute per-region mean vitality**: how healthy are the agents in each region
4. **Concatenate into a Signal**: `[density_region_0, ..., density_region_n, vitality_region_0, ..., vitality_region_n]`

This is self-similar to how an individual agent senses. The agent uses Gaussian basis encoding to represent its position — a continuous position is encoded as activations across a set of basis functions. The society uses regional basis encoding to represent the population's distribution — a collection of positions is encoded as densities across a set of regions. Same principle. Different scale.

The bridge keeps modalities pure: the society's signals have modality `"collective"`, completely separate from the agents' `"env"` signals. This prevents the pattern collapse that occurs when heterogeneous signals are mixed (a lesson learned from Phase 1).

### Society Vitality: Collective Persistence Under Entropy

The society's vitality tracks the health of its substrate — the agents. Just as an agent dies when its energy reaches zero, a society dies when its agents die. The mapping is direct:

```
collective_delta = (alive_fraction * mean_agent_vitality - 0.3) * 0.15
```

When agents are thriving (high alive fraction, high mean vitality), the society gains energy. When agents are dying, the society loses energy. The society also has its own entropy — a slow drain that requires ongoing agent health to offset. This is not designed to be elegant. It is the same thermodynamic principle operating at a higher scale: a society's substrate (agents) must persist for the society to persist.

### Society Actions: Invisible Influence

The society's actions are choices about resource allocation — where to bias regeneration probability. This is analogous to how a brain allocates blood flow and metabolic resources to active regions:

- **Action 0**: Bias resource regeneration toward the left half of the grid
- **Action 1**: Even regeneration (no bias)
- **Action 2**: Bias resource regeneration toward the right half of the grid

The society selects actions using *the same algorithm* as an individual agent: for each action, predict the resulting collective state, evaluate its valence (expected collective vitality impact), weight by urgency, and choose the best. When collective vitality is low (urgency high), the society exploits known-good resource distributions. When collective vitality is high, it explores.

Agents never see this. They just live in their world. Resources appear where they appear. The society's intelligence is emergent and invisible from below.

### Composability: The Fractal Continues

Because the Society has the same shape as an Agent (WorldModel + Vitality + Valence + sense-predict-act loop), it can be nested. A collection of Societies forms a Civilization. A Civilization senses aggregate society-level states, forms patterns, predicts, and acts — using the same code. The Civilization's "neurons" are societies. Its actions might allocate inter-society trade routes or resource corridors.

This is not implemented yet, but it requires no new code. The architecture is fractal by construction:

```
Agent = WorldModel + Vitality + Valence + sense(env) + act(env)
Society = WorldModel + Vitality + Valence + sense(agents) + act(agents' env)
Civilization = WorldModel + Vitality + Valence + sense(societies) + act(societies' env)
```

Same primitives. Same loop. Different scale. Each level incomprehensible from the level below.

---

## Appendix: Relationship to Existing Theories

This architecture draws from several traditions while committing to none:
- **Predictive Processing / Free Energy Principle** (Friston): The core loop is similar, but we avoid the mathematical formalism of free energy minimization in favor of simpler, more interpretable mechanisms.
- **Hebbian Learning**: "Neurons that fire together wire together" maps directly to our association primitive.
- **Hierarchical Temporal Memory** (Hawkins): The layered, prediction-based architecture shares DNA, but we diverge in implementation details.
- **Constructivism** (Piaget): Knowledge is constructed through interaction with the environment, not passively received — this is exactly our model.

- **Neural Darwinism** (Edelman): The brain as an ecosystem where neural groups compete for activation and survival. Our pattern/association competition is a direct implementation of this idea.
- **Evolutionary Computation** (Holland, Goldberg): Genetic algorithms as optimization. Our population evolution uses the same machinery but optimizes for survival, not an objective function.

The goal is not to replicate any existing theory, but to find the minimal computational primitives from which intelligence can be *grown*.
