"""Start the runtime image offline with a dummy key and verify SIGINT shutdown."""
import subprocess
import sys
import time
from uuid import uuid4


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


def main(image):
    name = f"metakat-worker-smoke-{uuid4().hex[:12]}"
    docker("run", "--detach", "--init", "--network", "none", "--name", name,
           "-e", "WORKER_KEY=container-smoke-test", "-e", "API_URL=http://127.0.0.1:9",
           "-e", "BASE_DIR=/tmp/worker-smoke", image)
    try:
        deadline = time.monotonic() + 45
        while "Worker started, polling for jobs" not in docker("logs", name):
            if docker("inspect", "--format", "{{.State.Running}}", name) != "true":
                raise RuntimeError("Worker exited before polling")
            if time.monotonic() >= deadline:
                raise RuntimeError("Worker did not start within 45 seconds")
            time.sleep(0.2)
        docker("stop", "--time", "10", name)
        assert docker("inspect", "--format", "{{.State.ExitCode}}", name) == "0"
        assert "Worker shutting down gracefully" in docker("logs", name)
        print("Offline worker startup and SIGINT shutdown passed")
    except BaseException:
        print(docker("logs", name), file=sys.stderr)
        raise
    finally:
        docker("rm", "--force", name)


if __name__ == "__main__":
    main(sys.argv[1])
