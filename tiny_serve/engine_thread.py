import queue
import threading
import uuid
from concurrent.futures import Future
from dataclasses import dataclass, field

from tiny_serve.engine import InferenceEngine
from tiny_serve.sampling import GREEDY, SamplingParams


@dataclass
class Job:
    prompt: list[int]
    max_new_tokens: int
    sampling_params: SamplingParams
    answer: Future[list[int]] = field(default_factory=Future)


class EngineThread:
    """Runs the engine in its own thread, so new requests can arrive while it is busy.

    Only this thread touches the engine. Everyone else puts a job in the inbox and gets a future.
    """

    def __init__(self, engine: InferenceEngine):
        self.engine = engine
        self.inbox: queue.Queue[Job | None] = queue.Queue()
        self.unfinished: dict[uuid.UUID, Job] = {}
        self.thread = threading.Thread(target=self._run, name="engine", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        """Stop after the current step. Requests that are not finished get an error."""
        self.inbox.put(None)
        self.thread.join()

    @property
    def is_alive(self) -> bool:
        return self.thread.is_alive()

    def submit(
        self, prompt: list[int], max_new_tokens: int, sampling_params: SamplingParams = GREEDY
    ) -> Future[list[int]]:
        if not self.is_alive:
            raise RuntimeError("The engine is not running")
        job = Job(prompt, max_new_tokens, sampling_params)
        self.inbox.put(job)
        return job.answer

    def _run(self) -> None:
        error: Exception = RuntimeError("The engine was stopped")
        try:
            while self._take_jobs():
                self.engine.step()
                self._send_answers()
        except Exception as step_error:
            error = step_error
            raise
        finally:
            for job in self.unfinished.values():
                job.answer.set_exception(error)

    def _take_jobs(self) -> bool:
        """Give new jobs to the engine. Return False if it should stop."""
        # With nothing to do, get() sleeps until a job comes in
        while not self.unfinished or not self.inbox.empty():
            job = self.inbox.get()
            if job is None:
                return False
            # False if the client has already given up
            if not job.answer.set_running_or_notify_cancel():
                continue
            try:
                request_id = self.engine.add_request(
                    job.prompt, job.max_new_tokens, job.sampling_params
                )
            except ValueError as error:
                job.answer.set_exception(error)
            else:
                self.unfinished[request_id] = job
        return True

    def _send_answers(self) -> None:
        for request_id in self.unfinished.keys() & self.engine.answers.keys():
            self.unfinished.pop(request_id).answer.set_result(self.engine.answers.pop(request_id))
