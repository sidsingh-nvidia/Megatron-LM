"""mini-swe-agent environment that runs each task's commands in an OpenSandbox sandbox.

The agent loop (and every LLM call) stays in this process; only shell commands go
to the remote sandbox. Connection comes from OPENSANDBOX_DOMAIN / OPENSANDBOX_API_KEY,
and OPENSANDBOX_INSECURE_SKIP_TLS_VERIFY=true accepts self-signed certs.
"""

import atexit
import logging
import os
import platform
import shlex
import threading
from datetime import timedelta
from typing import Any

import httpx
from pydantic import BaseModel

from minisweagent.exceptions import Submitted
from minisweagent.utils.serialize import recursive_merge
from opensandbox.config.connection_sync import ConnectionConfigSync
from opensandbox.models.execd import RunCommandOpts
from opensandbox.sync.sandbox import SandboxSync

_live: set["OpenSandboxEnvironment"] = set()
_live_lock = threading.Lock()


@atexit.register
def _destroy_all():
    with _live_lock:
        envs = list(_live)
    for env in envs:
        env.cleanup()


class OpenSandboxEnvironmentConfig(BaseModel):
    image: str
    cwd: str = "/"
    env: dict[str, str] = {}
    forward_env: list[str] = []
    timeout: int = 30
    """Per-command timeout in seconds."""
    interpreter: list[str] = ["bash", "-lc"]
    sandbox_timeout_min: int = 180
    """Server-side TTL; the sandbox is deleted after this even if cleanup never runs."""
    ready_timeout_s: int = 1800
    """Budget for image pull + startup."""
    cpu: str = "1"
    memory: str = "8Gi"


def _connection_config() -> ConnectionConfigSync:
    insecure = os.getenv("OPENSANDBOX_INSECURE_SKIP_TLS_VERIFY", "").lower() in ("1", "true", "yes")
    domain = os.environ["OPENSANDBOX_DOMAIN"]
    protocol = "http" if domain.startswith("http://") else "https"
    domain = domain.removeprefix("https://").removeprefix("http://").rstrip("/")
    return ConnectionConfigSync(
        domain=domain,
        protocol=protocol,
        api_key=os.environ["OPENSANDBOX_API_KEY"],
        # Sandbox endpoints aren't routable from outside the cluster.
        use_server_proxy=True,
        transport=httpx.HTTPTransport(verify=not insecure),
    )


class OpenSandboxEnvironment:
    def __init__(self, *, config_class: type = OpenSandboxEnvironmentConfig,
                 logger: logging.Logger | None = None, **kwargs):
        self.logger = logger or logging.getLogger("minisweagent.environment")
        self.sandbox: SandboxSync | None = None
        self.config = config_class(**kwargs)
        self._start_sandbox()

    def get_template_vars(self, **kwargs) -> dict[str, Any]:
        return recursive_merge(self.config.model_dump(), platform.uname()._asdict(), kwargs)

    def serialize(self) -> dict:
        return {
            "info": {
                "config": {
                    "environment": self.config.model_dump(mode="json"),
                    "environment_type": f"{self.__class__.__module__}.{self.__class__.__name__}",
                    "sandbox_id": getattr(self.sandbox, "id", None),
                }
            }
        }

    def _start_sandbox(self):
        self.sandbox = SandboxSync.create(
            self.config.image,
            timeout=timedelta(minutes=self.config.sandbox_timeout_min),
            ready_timeout=timedelta(seconds=self.config.ready_timeout_s),
            resource={"cpu": self.config.cpu, "memory": self.config.memory},
            connection_config=_connection_config(),
        )
        with _live_lock:
            _live.add(self)
        self.logger.info(f"Started sandbox {self.sandbox.id} from {self.config.image}")

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict[str, Any]:
        command = action.get("command", "")
        assert self.sandbox, "Sandbox not started"
        envs = {k: v for k in self.config.forward_env if (v := os.getenv(k)) is not None}
        envs.update(self.config.env)
        # Merge stderr into stdout in-sandbox so output ordering matches docker exec.
        shell = shlex.join([*self.config.interpreter, command]) + " 2>&1"
        try:
            execution = self.sandbox.commands.run(
                shell,
                opts=RunCommandOpts(
                    working_directory=cwd or self.config.cwd,
                    timeout=timedelta(seconds=timeout or self.config.timeout),
                    envs=envs or None,
                ),
            )
            # Output arrives one line per message with the newline stripped (blank lines
            # as empty messages), so restore it per message. stderr is normally empty (2>&1).
            text = "".join(
                m.text if m.text.endswith("\n") else m.text + "\n"
                for m in execution.logs.stdout + execution.logs.stderr
            )
            returncode = execution.exit_code
            if returncode is None:
                returncode = (execution.error.exit_code if execution.error else None)
            if returncode is None:
                returncode = -1 if execution.error else 0
            output = {"output": text, "returncode": returncode, "exception_info": ""}
            if execution.error and execution.error.name not in ("", None):
                output["exception_info"] = f"{execution.error.name}: {execution.error.value}"
        except Exception as e:
            output = {
                "output": "",
                "returncode": -1,
                "exception_info": f"An error occurred while executing the command: {e}",
                "extra": {"exception_type": type(e).__name__, "exception": str(e)},
            }
        self._check_finished(output)
        return output

    def _check_finished(self, output: dict):
        lines = output.get("output", "").lstrip().splitlines(keepends=True)
        if lines and lines[0].strip() == "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" and output["returncode"] == 0:
            submission = "".join(lines[1:])
            raise Submitted(
                {
                    "role": "exit",
                    "content": submission,
                    "extra": {"exit_status": "Submitted", "submission": submission},
                }
            )

    def cleanup(self):
        sandbox, self.sandbox = getattr(self, "sandbox", None), None
        if sandbox is None:
            return
        with _live_lock:
            _live.discard(self)
        try:
            sandbox.kill()
            self.logger.info(f"Killed sandbox {sandbox.id}")
        except Exception as e:
            self.logger.warning(f"Failed to kill sandbox {sandbox.id}: {e}")
        finally:
            sandbox.close()
            # We passed our own transport, so the SDK leaves closing it to us.
            sandbox.connection_config.transport.close()

    def __del__(self):
        self.cleanup()
