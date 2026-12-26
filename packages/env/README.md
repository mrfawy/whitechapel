# Letters from Whitechapel

The board game as a THOTH plug-in: Jack against the police, its rules, its players and its clients. It registers itself into the framework's entry points (`thoth.games`, `thoth.policies`, `thoth.probes`), and the framework trains it as it trains any game ([the repository's README](../../README.md), [architecture](../../doc/architecture.md)).

| Package | What it is |
|---|---|
| `packages/env` (`whitechapel.env`, this one) | the rules engine (a state machine that follows the rulebook, [`doc/Letters_From_whitechapel_rulebook.pdf`](doc/Letters_From_whitechapel_rulebook.pdf)), the board, the police's belief tracker (a particle filter), the game as a PettingZoo environment, its bots, its reward shapers, its probes |
| `packages/play` (`whitechapel.play`) | play sessions: a game with a seat per side, which every client drives |
| `packages/ui` (`whitechapel.ui`) | the pygame board: watch two players, play a side with suggestions at a physical board, replay a trace (`make play`, `make replay TRACE=<trace> GAME_NUMBER=<n>`) |
| `packages/api` (`whitechapel.api`), `packages/web` | the game server (Flask-SocketIO) and the React client |

Its docs: [training its players](doc/learning.md) (what each side sees and does, its rewards, bots and clients, and where its training stands), [when a side stops learning](doc/stalled-learning.md), the board's images and data (`doc/board/`), the framework's [learning design](../../doc/learning-design.md), [the training manual](../../doc/training-manual.md) (its leagues), [auxiliary heads](../../doc/auxiliary-heads.md).

## The engine and the environment

Letters from Whitechapel: the rules engine (a state machine that follows the rulebook), the board, the police's belief tracker, and the game as a PettingZoo (AEC) environment. It needs no torch.

- `engine.py`, `fsm/`, `commands/`, `events/`, `components/`: the engine and the board; `board/`: its data.
- `rl/env.py` (`WhitechapelEnv`), `rl/whitechapel_game.py` (`WhitechapelGame`, registered as `whitechapel`), `rl/graph.py`: the environment, the game as the trainer sees it, each side's graph.
- `rl/policies/`: the bots; `rl/shaping/`: the reward shapers. Both register by side and name, through the entry points in `pyproject.toml`.
- `rl/probes/`: Whitechapel's own probes over traces ([telemetry](../../doc/telemetry.md#probes)), `jack-spot` and `shaper-moves`, registered in telemetry's `PROBES` through the `thoth.probes` entry point; the one thing it takes from `telemetry`.

```python
from whitechapel.env.rl.env import WhitechapelEnv
from whitechapel.env.rl.episode import Episode

env = WhitechapelEnv(Episode.night)  # one night per episode; the whole game by default
env.reset(seed=3)
observation = env.observe(env.agent_selection)  # {"observation": ..., "action_mask": ...}
```

How it fits with the other packages: [architecture](../../doc/architecture.md); its training: [training its players](doc/learning.md).

## Why this project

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
Where the training stands, and what comes next, is in [`doc/learning.md`](doc/learning.md), from "Where it stands".



### AI notes:
The problem's analysis as a graph search and an MDP; the networks and the league that train the players are in the [learning design](../../doc/learning-design.md) and [`doc/learning.md`](doc/learning.md).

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
The ideas below came before the current design ([`doc/learning.md`](doc/learning.md)).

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
