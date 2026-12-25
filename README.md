# THOTH

THOTH is a framework to train agents in two-sided, turn-based games. A game is a plug-in: its own package, which describes the game through the framework's protocols and registers it, and the framework trains both its sides by PPO and imitation, compares settings in selections, runs self-play leagues and records every evaluated game as a trace, without importing any game. Its main game is **Letters from Whitechapel** (Jack against the police), with its rules engine, a pygame board, a game server and a React client; its test game is the **toy chase**, a small game the framework's own tests play.

### Technologies
- Game rules: Python, a state machine that follows the rulebook; the police belief as a particle filter
- Learning: a PettingZoo environment, PyTorch and PyTorch Geometric (graph networks), Tianshou (masked PPO), TensorBoard
- Server and clients: Flask-SocketIO, ReactJS, pygame
- Graph editor: https://www.yworks.com/products/yed

### Getting started
The Python code is a [uv](https://docs.astral.sh/uv/) workspace (Python 3.11 or later): one package per job under `packages/`. The framework's packages are in the `thoth` namespace (`thoth.core`, `thoth.train`, ...), and each game is in its own: Whitechapel's in `whitechapel` (`whitechapel.env`, `whitechapel.play`, ...), the toy chase in `toychase`. [`doc/architecture.md`](doc/architecture.md) shows how they fit.

```bash
make setup        # every package (CPU torch included) and the React client's dependencies
make test-fast    # the tests without the slow ones (make test: all of them; make lint: the checks)
make play         # watch a game on the pygame board, or get suggestions at a physical board
make train        # one training run (packages/train/config/train.toml)
make select ARGS="--config packages/train/config/selections/<name>.toml"  # which value of a setting trains best
make league       # the warm-up, then the self-play league (packages/train/config/league.toml)
make tensorboard  # training curves at http://localhost:6006
make help         # every task
```

Commands read their settings from their package's `config/<command>.toml`, and `ARGS` adds flags for one run (`ARGS=--help` lists them). What they produce goes to `training/`.

### Documentation

| Doc | What it answers |
|---|---|
| [Architecture](doc/architecture.md) | how the framework is assembled: packages, layers, a run end to end, plug-in points, outputs and telemetry |
| [How-to](doc/howto.md) | short recipes: set up, play, train, select, run a league, read results, add a bot, shaper, selector, game or auxiliary head |
| [Selectors](doc/selectors.md) | the selector pattern, the run config's keys, the selection kinds and their report |
| [Training manual](doc/training-manual.md) | operating a league: setting it up, running it on the training machine, checking it, taking its result |
| [The learning design](doc/rl-review.md) | why the training works as it does, and where it stands (start at "Where we are") |
| [Imitation learning](doc/imitation-learning.md) | how a network copies a teacher, DAgger's rounds |
| [Auxiliary heads](doc/auxiliary-heads.md) | networks that also learn what their side can't see |
| [Reading a league](doc/diagnostics.md) | the measurements, the run diagnostics, and what they point to |
| [Reading a run in TensorBoard](doc/tensorboard.md) | what each chart of a training run means, which to read first and which to leave alone |
| [Telemetry](doc/telemetry.md) | the design for game traces (what every played game records) and probes built over them |
| [When a side stops learning](doc/stalled-learning.md) | the candidate causes, ranked, and what was measured |
| [Guidelines](doc/guidelines.md) | how code here is written: layout, naming, limits, tests, lint |

### Using the game or the trainer in another project
The packages install on their own from this repository (uv's `git` sources with a `subdirectory`, e.g. `packages/env`); a package needs the workspace packages it depends on (`thoth-*`, `whitechapel-*`), from the same commit:
- **the game alone:** `whitechapel-env` with `thoth-core` and `thoth-telemetry` (the probe framework its own probes plug into), no torch. `whitechapel.env.rl.env.WhitechapelEnv` is a PettingZoo AEC environment ([`packages/env/README.md`](packages/env/README.md)).
- **the trainer on another game:** `thoth-train` trains any game that implements `thoth.core.game.Game` and registers it under the `thoth.games` entry points; a run config names it by that name (`game = "<name>"`). [How-to](doc/howto.md#add-a-game).
- **the trained players:** `thoth-agents` loads a checkpoint as a policy of its game ([`packages/agents/README.md`](packages/agents/README.md)).
- **games' traces:** `thoth-telemetry` with `thoth-core`, no torch: reads a run's evaluation traces and replays their games, and holds the probe framework ([`packages/telemetry/README.md`](packages/telemetry/README.md)).
- **probes over traces:** `thoth-probes` with `thoth-agents`, `thoth-telemetry` and `thoth-core`: the `probe` command and the probes that ask networks ([`packages/probes/README.md`](packages/probes/README.md)).

`make test-env` tests core, the game and telemetry the way another project gets them: alone, without torch, with the newest dependencies they allow (CI runs it on Python 3.11 to 3.13).

### Contributing
Code follows [`doc/guidelines.md`](doc/guidelines.md). `make lint` and `make test` pass before every push.

## Letters from Whitechapel

### Why?
>It’s not a sense of justice. Figuring out difficult cases is my hobby. If you measured good and evil deeds by current laws, I would be responsible for many crimes. The same way you all like to solve mysteries and riddles, or clear video games more quickly. For me too, its simply prolonging something I enjoy doing. It’s not justice at all. And if it means being able to clear a case, I don’t play fair, I’m a dishonest, cheating human being who hates losing .. L Lawliet 

So, this is started as little(ahem cheaty) utility to help me play that game. Or at least how it started, now it's MARL (Multi-Agent reinforcement learning) with DP(Dynamic programming) graph problem.

- The goal is to give a human player few tools to help him/her plan a strategy without the need for memorization of possible spots Jack might be located an any given time.According to this [thread](https://www.reddit.com/r/boardgames/comments/3e8sjo/what_are_your_tips_for_the_police_in_letters_from/), it seems human players do think that memorizing/guessing is the spirit of the game, and they scolded one player for reducing the need of memory by marking spots on several copies of the map!. 
- Tools for planning shortest paths, looking into the future, keeping track of the last possible hideouts given the last night(s), graph min-cuts to see the minimum number of spots to search to cut a set of nodes from source.

- Some tools were made by human player feedback, like showing at which move(s) a spot was searched.

- The idea is to give the players all the tools they need, watch how they integrate them to drive a plan , and then make the machine learn/derive similar or more efficient plan, given game constraints.

- For those human players who may call it cheating, well check the quote above.

### Standing on the shoulders of the Giants

The work of Richard Ernest Bellman, and Edsger W. Dijkstra stands out as foundation for some algorithms used in this tool. A modification to Bellman Equation is used to estimate Q values in RL.DP is used to estimate reward per spot

### Current AI work
The learning design, its decisions and the current leagues are in [`doc/rl-review.md`](doc/rl-review.md), from "Where we are".



### AI notes:
The problem's analysis as a graph search and an MDP; the networks and the league that train the players are in [`doc/rl-review.md`](doc/rl-review.md).

- We define $G_g$ as the original graph, then we derive $G_p$ as a graph for police movement and $G_j$ as graph for Jack movements
- At each time step $t$ we generate $G_{nav}$ as the corresponding Navigation tree from Kill(s) to any possible spot Jack might be at any time $t$

- Problem can be modeled as Markov decision process(MDP) as follows:
    - $S_t$: Set of states, for a single police $|S|=234$
    - $A_t$: Set of possible actions from a crossing as defined in $Gp$
    - $P_{ss'}=P[S_{t+1}=s'|S_t=s]$:transition model. In our case we can reduce the noise and stochastic factor to 1, as all transitions are defined by $Gp$ 
    - $R_t$:
        - On Average a node degree in $G_j$ $\approx10$, and jack has $\approx 20$ moves for a night, that leaves complexity of number of possible paths Jack can make around $10^{20}$. Definitely not a trivial search space by brute force. To put it in prespective: $\approx 2.3\times$ the number of arrangements of a Rubik's cube. Let's call that number $P_{all}$
        - Define $P_k(u,v)$: number of paths starting from $u$ and ending with $v$ that contain exactly $k$ edges
            - This can be solved by DP as the following recurrence:
                - $P_k(u,v)= \sum_{\forall adj:i->v}P_{k-1}(u,i) , P_k(u,u)=0$
        - $R_{v}$: A metric of the utility of a spot if searched, it tries to capture how many paths we could elemeniate from the search space if we know if it was a clue or empty
            - $P_{through}(v)=P_l(u,v)_{incoming}* \sum_{\forall x \in G_p}P_{k-l}(v,x)_{outgoing}$
            - $R_t(v)= p_{clue}\times \frac{P_{all}-P{through}(v)}{P_{all}} + (1-p_{clue}) \times \frac{P{through}(v)}{P_{all}}$
                - $p_{clue}^k:$ Probability a node lies on a clue path that Jack has left given k movements. Generally $p_{clue}^k=\frac{k}{|G_{nav}^k|}$ 
           - We also take into account that when an agent reaches a node with distance $k$ steps in the future the reward should adjust for that time spent, so $R_t(v)$ is time sensitive. All future steps defaults to normal Jack move. This is the modification to the Bellman equation used in training the AI  

    - Now we can define the problem to be solved by AI as follows
        - $G_t=r_{t+1}+\gamma r_{t+2}+\gamma^2 r_{t+2}\dots = r_{t+1}+\gamma(G_{t+1})$
        - A value $V$ function estimates how good it is for the Agent to be in a given state. In our case the state for a single agent at a crossing is the sum of it's adjacent searchable rewards $\sum_{\forall adj_v:G_g}:R_t(v)$
        - We can focus on $Q(s,a)$ to learn a policy $\pi$, that hopefully maximizes the agent rewards. 
            - $Q_{\pi}(s,a)=E[r_0+\gamma r_1+\gamma^2 r_2 \dots |s_0=s,a+0=a]$
        - For a single agent , value iteration is possible with $|S|=|G_p|=234$. Algorithm converges in about 200 iterations.
        - We select next action based on $argmax_a$ to move the police agent according to the optimal policy learned $\pi^*$
        - Currently I opted to play each agent separately, and adjust for successor agents in turn to make the expected reward for position searched by previous moved agent as 0, since little is to be expected from a spot searched twice (unless it's a clue-arrest scenario) 
        - The case can be generalized to treat $S_t$ as a vector of size $|police|=5$, each can land on $|G_p|$ states but that exponentially makes the state space $234^5$!. To put this in prespective, it's $2.3\times$ the number of stars in our galaxy, and $6.5\times$ number of people who ever lived! [wolfram alpha](https://www.wolframalpha.com/input/?i=234%5E5). Again definitely not tractable by value iteration or any tabular method per se. 

### Final remarks
Current work is investigating using functional approximation techniques and/or involving deep neural network. Which makes me wander, if there's such an optimal policy to place all the 5 agents at the same time during all the steps of the game, why it's not so trivial for the machine while some humans can have intuition about this function shape. From what I noticed, the human player use some guessing and some logical deductions. Can we capture the semantic of the problem with some metric that put this intuition into a formula easy enough for the machines. Or better, apply Temporal difference based learning $TD(\lambda)$ so the machine can just learn by playing and figure the rules/plan by itself. I'd like to call it the common-sense formula. But alas, common sense is not so common after all.  

# Early design notes
The ideas below came before the current design in [`doc/rl-review.md`](doc/rl-review.md).

apply PPO (Schulman et al. 2017). The premise of cliping with better sample efficency might prove useful for theis problem.
Reformulation:
Insteald of MARL we treat a single agent who has K states the MDP becomes

$S_,r=env(action sampled with PPO log prop)$ , apply critic to evaluate new state
in tandum use curriculum training to start with simple adversary then train another model for Jack ( it's not partially observable in this case from this client prespective,

#minimax games persuite evasion:
train both jack and police as adversarial 

zero sum game:
-	timelimit is currency award +1 to jack and -1 for police for each step spent without capture
- award +100 for capture to police , -100 to jack
- award -100 for timeout to police , +100 to jack

### self play : 
https://github.com/ray-project/ray/issues/6669
https://www.deepmind.com/blog/alphastar-grandmaster-level-in-starcraft-ii-using-multi-agent-reinforcement-learning

# levels of AI
- Evader(jack) base line policy:
	- pick dest <=moves away 
	- follow shortest path from source to dest
	- no evading , risk getting arrested

- Single agent pursuer (Police) in fully observable MDP

- Single agent POMDP  against base line evader
- single agent POMDP adverserial training against Evader 
	- learn advanced policies for both
	- define new base for Evade/pursue
- MA DEC-POMDP
	- BaseLine: Multiagent with dummy factorization (no coordination), just argmax for each agent
	- learn a good joint policy! QTRAN  paper
	
Finite-horizon problems can be solved by adding the number
of steps left to the state.

# Possible solutions to DEC-POMDP
- MAPPO (muti agent PPO) 
- MADDPG 
- function factorization like QMIX 

## designing ENV for PPO

Action {L,R,U,D,LL,RR,UU,DD,NA} :9 (discreet)
State:
	- |200| mutibinary flag for police current location
	- |5| selected police (active turn)
	- nights left ?? , movements left ??
	- Possible jack destinations form last night ? |245|
	- Graph representation of possible jack movements:
		-   
-reward shaping:
	- (-ve) for each move, pressure to move and not waste a move
	- (+ve) for each shrink in jack possible graph size 
	- (large +ve) if jack is arrested (WIN)
	- (large -ve) if night is over jack has escaped(WIN)


[Deep Reinforcement Learning Doesn't Work Yet](https://www.alexirpan.com/2018/02/14/rl-hard.html)

https://www.ri.cmu.edu/pub_files/2009/7/HollingerRSS09.pdf

https://www.cs.cmu.edu/~ggordon/780-fall07/lectures/POMDP_lecture.pdf
https://arxiv.org/pdf/1910.00120.pdf
