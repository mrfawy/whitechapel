from dataclasses import dataclass

from thoth.research.config_changes import changes
from thoth.research.config_words import ConfigWords
from thoth.research.job_example import JobExample
from thoth.research.job_recipe import JobRecipe
from thoth.research.job_step import JobStep
from thoth.research.job_types import JOB_TYPES
from thoth.research.models import Job, JobKind
from thoth.research.study_setup import StudySetup
from thoth.train.benchmark.contestant import specName


@dataclass(frozen=True)
class JobLineage:
    """Where each of a study's done jobs comes from: the job whose agent it
    starts from, read from its recipe, so a job's step is the ideas it added
    there, whatever the jobs are named."""

    setup: StudySetup
    jobs: dict[str, Job]  # the done jobs, by label
    made: dict[str, str]  # each agent they made, by its spec, and its job's label
    words: ConfigWords
    examples: dict[JobKind, JobExample]

    def step(self, job: Job, number: int) -> JobStep:
        """The job as a step: its method, the job it started from, and what it changed from that job."""
        recipe = JOB_TYPES[job.kind].recipe(self.setup, job)
        parent = self.parentOf(recipe)
        example = self.examples[job.kind]
        base = self.jobs[parent].table if parent is not None else example.table
        starts = {specName(start) for start in recipe.starts}
        changed = changes(base, job.table, example.ignored)
        ideas = {
            key: value for key, value in changed.items() if example.isIdea(key, value) and not _startsAt(value, starts)
        }
        shown = {key: self.words.words(value) for key, value in ideas.items()}
        return JobStep(job.label, number, recipe.method, parent, shown)

    def parentOf(self, recipe: JobRecipe) -> str | None:
        """The job whose agent the recipe starts from, if it is one of the study's."""
        labels = (self.made.get(specName(start)) for start in recipe.starts)
        return next((label for label in labels if label is not None), None)


def _startsAt(value: object, starts: set[str]) -> bool:
    """Whether a value is a start the step shows as the job it starts from."""
    return isinstance(value, str) and specName(value) in starts
