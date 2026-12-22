# The research loop, simply

## What it is for

For weeks, training went like this: a person started a generation of the league, waited most of a day, read the results, decided whether to change something (a learning rate, a budget, a reward), made the change, and started the next generation. The league itself was never the slow part. **The slow part was waiting for that person.** At night, or on a busy day, the league sat idle or ran on with settings that weren't working.

The research loop does that person's job, so the league never waits for anyone. It does **not** change how the league trains:
- each generation is the same generation `make league` would run: the same mains, exploiters, matches, Nash mix and deployment pick ([The league, step by step](league-step-by-step.md));
- the league still makes all its own choices by its own rules (whom to train against, who joins, who is pruned, what to deploy);
- the loop only does what the person did between generations: look, think, and maybe change one thing.

Think of the league as a long experiment running in a lab, and the loop as the team of researchers looking after it in shifts, around the clock. They write you a note after every shift, and ask you only what only you can answer.

## Who is on the team

| Who | In plain words | Is it an AI? |
|---|---|---|
| **Trainer** | Presses "run" for one generation, waits until it's done, then stops the league | no, a program |
| **Evaluator** | Reads the scoreboard: did each side's main get better than the best one before it? | no, it reads the league's own verdict |
| **Crew** | The researcher who decides: carry on, change one thing, keep or drop an earlier change, or stop. When it needs to know *why* a side isn't improving, it runs the diagnostic tools itself | yes (Claude Code) |
| **Gate** | The safety check: a change must not touch what's off limits, and the tests must pass | no, a program |
| **Reporter** | Writes you a short note about what happened and what was decided | no, a program |
| **Orchestrator** | The shift manager: calls each of the above in turn, in the same order every time | no, a program |
| **You** | Read the notes when you like, answer a question now and then, steer the crew by editing its instructions | yes, a person |

## One shift, step by step

A shift starts when a generation finishes. Here is one, with made-up numbers.

**1. Train.** The trainer has just run generation 7 of league `fast5`. The league is now stopped, waiting.

**2. Evaluate.** The evaluator reads the scoreboard the league wrote at step 4 of the generation, where each side's new main played the best main before it on the same games against the fixed pool:
- Jack: **better**, 34% against 29% (± 4%);
- police: **level**, 71% against 70% (± 5%).

"Better" means the difference is bigger than the noise. "Level" means it isn't.

**3. Decide.** The crew reads the scoreboard and the ledger (a list of every change tried so far and what came of it). The police have been level for a while, so it wants to know why, and runs the tools that answer that ([Reading a league](diagnostics.md)):
- the run diagnostics: "the police runs change their moves a lot but win no more: the updates are mostly noise";
- the critic probe: "a fresh critic explains 10% of the police's results, our critic 2%: the critic is the weak part, not the game".

When the scoreboard says all is well, it skips this: looking costs machine time, and nothing needs explaining. Then it does three things:
- **Settles changes whose trial is over.** Say the learning rate was lowered after generation 5, with a two-generation trial. The police have been level ever since, just as before the change, so the crew **discards** it and writes why. The loop takes it back out of the code before the next generation.
- **Picks at most one new change.** Following what it found, it gives the police's critic more training passes. It makes that change as one git commit, with its hypothesis ("the critic learns more from the same games") and what would show it worked ("the police better beyond noise within two generations").
- **Picks what runs next:** generation 8.

Most shifts the crew changes nothing. A league that is still learning needs time, not tweaks.

**4. Gate.** The gate checks the change:
- it doesn't touch the off-limits parts (below);
- a reward change keeps the shaping rules;
- lint and tests pass.

If the change fails, the crew is told why and tries again. After three failures, generation 8 runs without a change.

**5. Note, then run.** The reporter writes the note for generation 7. The discarded change is reverted, and the trainer starts generation 8 with the new change in. The next shift starts when it finishes.

## How a change is judged

The crew judges its own changes, like a researcher would. The one trap it has to watch for:

> A child given vitamins grows taller. But children grow anyway, so the vitamins only get the credit for growing *faster than before*.

A league that is still learning improves without any change. So after a change, the crew compares the gain with **the trend before the change**. A gain no bigger than that trend is no evidence for the change. When a change matters, the crew tests it directly with the match probe: the same network trained with and without the change, on the same games.

A change the crew can't show helped is discarded, and the loop reverts it (a git revert) before the next generation, so a dropped change never keeps training by accident. Its reason goes on the ledger, so you can read why every change was kept or dropped. Changes are never tried twice without a new reason.

## What the crew can and can't touch

**It can change** anything that shapes how well the networks learn: the league's settings (budgets, PPO settings, network shapes, the shares of opponents), the rewards and their shaping, the networks, the training code.

**It can't change** the **harness**, the things that keep the scoreboard honest:
- how a generation's verdict is played and its settings;
- the fixed pools and benchmarks (the yardstick);
- the game's rules.

So it can never make things look better by moving the yardstick. The gate rejects any change that tries.

## When something goes wrong

| What happens | What the loop does |
|---|---|
| The crew's answer is missing or garbled | It asks once more. If that fails too, it uses the safe default: run the next generation unchanged. |
| The gate rejects a change three times | It runs the next generation unchanged. |
| A generation crashes | It stops that line and asks you. Once you answer, it runs the generation again. |
| The crew decides to stop | It asks you what next, and waits. |
| The machine restarts | Everything is recorded as it happens, so the loop and the league pick up where they left off. |

Every change is a git commit on the study's own branch (`research/<study>`), so any change can be read, undone or cherry-picked later. Nothing reaches `dev` unless a person merges it.

## What you do

Mostly nothing. When you want to look in:
- **The notes:** `training/research/<study>/notes/`, one per generation, e.g. `fast5-generation-7.txt`: the verdicts, the decision (with the crew's reasons for keeping or dropping changes), what's waiting for you, and the changes tried so far.
- **The status:** `make remote-research-status` shows the last shift's messages, the questions waiting for you, and the ledger.
- **Custom probes:** when the crew needs a measurement the framework lacks, it writes a script in `training/research/<study>/probes/` and the note lists it with what it found. The ones that keep proving useful are worth adding to the framework.
- **A question:** the crew asks only what only you can give (a bigger budget, new hardware, a change to the harness), and carries on with a default meanwhile. Answer with `make remote-research-answer QUESTION=<id> TEXT="..."`.
- **Steering:** edit the crew's instructions (`packages/research/src/whitechapel/research/instructions/crew.md`), for example "try network shapes before rewards". They hint; they don't limit.

How to set it up and start it: [the training manual](training-manual.md), section 9. The full design: [the universal trainer](universal-trainer.md).
