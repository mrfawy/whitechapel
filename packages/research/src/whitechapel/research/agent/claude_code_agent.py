import json
import subprocess
from dataclasses import dataclass

from whitechapel.research.agent.agent_error import AgentError
from whitechapel.research.agent.agent_job import AgentJob

ANSWER = (
    "Finish with your answer as one JSON object, alone in a ```json block, as the instructions describe it: "
    "it is checked against a contract, and an answer that breaks it is asked again once."
)


@dataclass(frozen=True)
class ClaudeCodeAgent:
    """An agent run as headless Claude Code (`claude -p`), unrestricted in its
    job's working directory (the gate checks what it changes): its prompt is the
    job's instructions, inputs and commands; its answer, the last JSON object of
    its final message. Any model with tool use can stand in its place (agent.py)."""

    command: str = "claude"

    def run(self, job: AgentJob) -> str:
        try:
            done = subprocess.run(
                [self.command, "-p", prompt(job), "--output-format", "json", "--dangerously-skip-permissions"],
                cwd=job.workdir,
                capture_output=True,
                text=True,
                timeout=job.deadline.total_seconds(),
                check=False,
            )
        except subprocess.TimeoutExpired as e:
            raise AgentError(f"no answer within {job.deadline}") from e
        except OSError as e:
            raise AgentError(f"can't run {self.command}: {e}") from e
        if done.returncode != 0:
            raise AgentError(f"{self.command} failed: {done.stderr.strip()[-500:]}")
        return lastJson(json.loads(done.stdout).get("result", ""))


def prompt(job: AgentJob) -> str:
    """The job as one prompt: the instructions, the inputs, the commands it may run, and how to answer."""
    inputs = "\n\n".join(f"## {name}\n{text}" for name, text in job.inputs.items())
    commands = "\n".join(f"- {command}" for command in job.commands)
    return f"{job.instructions.read_text()}\n\n# Inputs\n\n{inputs}\n\n# Commands you may run\n\n{commands}\n\n{ANSWER}"


def lastJson(text: str) -> str:
    """The last JSON object of a message: a ```json block's, or the last {...}
    that parses; AgentError when there is none."""
    blocks = text.split("```json")
    if len(blocks) > 1:
        return blocks[-1].split("```")[0].strip()
    end = text.rfind("}")
    for start in (i for i in range(end, -1, -1) if text[i] == "{"):
        candidate = text[start : end + 1]
        if _parses(candidate):
            return candidate
    raise AgentError("its answer has no JSON object")


def _parses(text: str) -> bool:
    try:
        json.loads(text)
    except json.JSONDecodeError:
        return False
    return True
