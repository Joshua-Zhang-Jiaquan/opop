from __future__ import annotations

import sys
import subprocess
from pathlib import Path

import pytest

from tests.gpu._fetch_laces_release_support import _isolated_python_env, SCRIPT


@pytest.mark.parametrize("interruption", ["keyboard", "exception"])
def test_download_removes_partial_file_on_interruption(
    tmp_path: Path,
    interruption: str,
) -> None:
    destination = tmp_path / "cache" / "artifact.bin"
    environment = _isolated_python_env(
        tmp_path,
        "import os\n"
        "import urllib.request\n"
        "class InterruptingResponse:\n"
        "    sent = False\n"
        "    def __enter__(self): return self\n"
        "    def __exit__(self, *args): return False\n"
        "    def read(self, size):\n"
        "        if not self.sent:\n"
        "            self.sent = True\n"
        "            return b'partial'\n"
        "        if os.environ['LACES_INTERRUPTION'] == 'keyboard':\n"
        "            raise KeyboardInterrupt\n"
        "        raise RuntimeError('interrupted')\n"
        "urllib.request.urlopen = lambda *args, **kwargs: InterruptingResponse()\n",
    )

    environment["LACES_INTERRUPTION"] = interruption
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from pathlib import Path; "
            "from fetch_laces_release import _download; "
            "_download('fixture/release', 'revision', 'artifact.bin', Path(sys.argv[1]))",
            str(destination),
        ],
        cwd=SCRIPT.parent,
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )

    assert result.returncode != 0
    assert not destination.exists()
    assert not destination.with_name(destination.name + ".partial").exists()
