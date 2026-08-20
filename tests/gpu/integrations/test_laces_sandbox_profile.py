from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from opop.gpu.integrations.laces_sandbox_profile import (
    ProfileSnapshot,
    SandboxProfileError,
    attest_worker_profile,
    profile_digest,
    validate_approved_bwrap,
)


_WORKER_DIGEST = "a" * 64


def _snapshot() -> ProfileSnapshot:
    # Given a fixture snapshot of the intended CPU-only Bubblewrap worker.
    return ProfileSnapshot(
        namespaces=(
            "user:[101]\nmnt:[102]\nnet:[103]\nipc:[104]\nuts:[105]\n",
            "user:[1]\nmnt:[2]\nnet:[3]\nipc:[4]\nuts:[5]\n",
        ),
        status="""Name:\tpython3
Uid:\t0\t0\t0\t0
Gid:\t0\t0\t0\t0
CapInh:\t0000000000000000
CapPrm:\t0000000000000000
CapEff:\t0000000000000000
CapBnd:\t0000000000000000
CapAmb:\t0000000000000000
NoNewPrivs:\t1
""",
        uid_map="         0       1000          1\n",
        gid_map="         0       1001          1\n",
        mountinfo="""20 1 0:20 / / ro - tmpfs tmpfs ro
21 20 0:21 / /usr ro - ext4 /dev/sda ro
22 20 0:22 / /app ro - ext4 /dev/sda ro
23 20 0:23 / /input.pt ro - ext4 /dev/sda ro
24 20 0:24 / /config.json ro - ext4 /dev/sda ro
25 20 0:25 / /tokenizer.json ro - ext4 /dev/sda ro
26 20 0:26 / /output rw - tmpfs tmpfs rw
27 20 0:27 / /tmp rw - tmpfs tmpfs rw
28 20 0:28 / /proc ro - proc proc ro
29 20 0:29 / /dev ro - tmpfs tmpfs ro
""",
        route="Iface\tDestination\tGateway \tFlags\tRefCnt\tUse\tMetric\tMask\tMTU\tWindow\tIRTT\n",
    )


def _proof() -> str:
    return profile_digest(_WORKER_DIGEST, host_uid=1000, host_gid=1001)


def test_attest_worker_profile_accepts_the_strict_fixture_snapshot() -> None:
    # Given a profile digest bound to the audited worker and exact host id map.
    snapshot = _snapshot()

    # When the worker attests the OS-backed snapshot.
    attest_worker_profile(snapshot, _proof(), _WORKER_DIGEST, host_uid=1000, host_gid=1001)

    # Then strict profile authorization succeeds.


@pytest.mark.parametrize(
    ("name", "snapshot"),
    [
        ("namespaces", replace(_snapshot(), namespaces=("user:[1]\nmnt:[2]\nnet:[3]\nipc:[4]\nuts:[5]\n", _snapshot().namespaces[1]))),
        ("uid map", replace(_snapshot(), uid_map="0 1000 2\n")),
        ("gid map", replace(_snapshot(), gid_map="0 1001 2\n")),
        ("effective capability", replace(_snapshot(), status=_snapshot().status.replace("CapEff:\t0000000000000000", "CapEff:\t0000000000000001"))),
        ("permitted capability", replace(_snapshot(), status=_snapshot().status.replace("CapPrm:\t0000000000000000", "CapPrm:\t0000000000000001"))),
        ("bounding capability", replace(_snapshot(), status=_snapshot().status.replace("CapBnd:\t0000000000000000", "CapBnd:\t0000000000000001"))),
        ("ambient capability", replace(_snapshot(), status=_snapshot().status.replace("CapAmb:\t0000000000000000", "CapAmb:\t0000000000000001"))),
        ("no new privileges", replace(_snapshot(), status=_snapshot().status.replace("NoNewPrivs:\t1", "NoNewPrivs:\t0"))),
        ("read only input", replace(_snapshot(), mountinfo=_snapshot().mountinfo.replace("/input.pt ro", "/input.pt rw"))),
        ("writable host bind", replace(_snapshot(), mountinfo=_snapshot().mountinfo + "30 20 0:30 / /host rw - ext4 /dev/sda rw\n")),
        ("gpu device", replace(_snapshot(), mountinfo=_snapshot().mountinfo + "31 20 0:31 / /dev/dxg rw - devtmpfs devtmpfs rw\n")),
        ("network route", replace(_snapshot(), route=_snapshot().route + "eth0\t00000000\t01010101\t0003\t0\t0\t0\t00000000\t0\t0\t0\n")),
        ("compiler bind", replace(_snapshot(), mountinfo=_snapshot().mountinfo + "32 20 0:32 / /usr/bin/gcc ro - ext4 /dev/sda ro\n")),
        ("credential bind", replace(_snapshot(), mountinfo=_snapshot().mountinfo + "33 20 0:33 / /home/user/.ssh ro - ext4 /dev/sda ro\n")),
        ("source bind", replace(_snapshot(), mountinfo=_snapshot().mountinfo + "34 20 0:34 / /source ro - ext4 /dev/sda ro\n")),
    ],
)
def test_attest_worker_profile_refuses_each_missing_security_property(
    name: str,
    snapshot: ProfileSnapshot,
) -> None:
    # Given one fixture deviation from the approved CPU-only profile.

    # When the worker validates its OS-backed proof.
    # Then it fails closed rather than authorizing a forged or expanded sandbox.
    with pytest.raises(SandboxProfileError, match=name):
        attest_worker_profile(snapshot, _proof(), _WORKER_DIGEST, host_uid=1000, host_gid=1001)


def test_attest_worker_profile_refuses_forged_worker_digest() -> None:
    # Given a valid-looking worker snapshot paired with a forged worker identity.

    # When the worker validates the bound profile digest.
    # Then it cannot borrow the proof issued for another worker.
    with pytest.raises(SandboxProfileError, match="profile digest"):
        attest_worker_profile(_snapshot(), _proof(), "b" * 64, host_uid=1000, host_gid=1001)


def test_validate_approved_bwrap_refuses_an_arbitrary_binary(tmp_path: Path) -> None:
    # Given an executable that is not the approved Bubblewrap release.
    bwrap = tmp_path / "bwrap"
    bwrap.write_text("#!/bin/sh\necho fake\n", encoding="ascii")
    bwrap.chmod(0o755)

    # When the outer launcher validates its identity.
    # Then a digest mismatch rejects the arbitrary executable before launch.
    with pytest.raises(SandboxProfileError, match="digest"):
        validate_approved_bwrap(bwrap)
