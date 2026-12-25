"""Saving notebook folders as a private Kaggle dataset (2026-11-29), against a fake Kaggle API
that unpacks the uploaded archives the way Kaggle may (the real layout is the layout test's)."""

from __future__ import annotations

import json
import tarfile
import zipfile
from pathlib import Path
from typing import Any

import pytest

from medcompress.utils import kaggle_dataset as kd


class FakeApi:
    """Keeps uploaded datasets in memory; unpacks each archive as ``unpack`` says: ``"src"``
    (into a folder named after the archive), ``"root"`` (at the dataset root)."""

    def __init__(self, unpack: str = "src", existing: tuple[str, ...] = (),
                 missing_answer: str = "404 Client Error: Not Found") -> None:  # fmt: skip
        self.unpack = unpack
        self.missing_answer = missing_answer  # Kaggle answers 403 for a name it does not show
        self.login_ok = True
        self.datasets: dict[str, dict[str, int]] = {r: {"x": 1} for r in existing}
        self.statuses: list[str] = []
        self.created: list[dict[str, Any]] = []
        self.page_size_seen: list[int] = []

    def dataset_list(self, mine: bool = False) -> list:
        if not self.login_ok:
            raise RuntimeError("401 Client Error: Unauthorized")
        return []

    def dataset_status(self, ref: str) -> str:
        if ref not in self.datasets:
            raise RuntimeError(self.missing_answer)
        return self.statuses.pop(0) if self.statuses else "ready"

    def _ingest(self, folder: str) -> tuple[str, dict[str, int]]:
        meta = json.loads((Path(folder) / "dataset-metadata.json").read_text())
        files: dict[str, int] = {}
        for archive in Path(folder).iterdir():
            if archive.name == "dataset-metadata.json":
                continue
            base = archive.stem + "/" if self.unpack == "src" else ""
            if archive.suffix == ".zip":
                with zipfile.ZipFile(archive) as z:
                    assert all(i.compress_type == zipfile.ZIP_STORED for i in z.infolist())
                    files.update({base + i.filename: i.file_size for i in z.infolist()})
            else:
                with tarfile.open(archive) as t:
                    files.update({base + m.name: m.size for m in t.getmembers() if m.isfile()})
        return meta["id"], files

    def dataset_create_new(self, folder: str, **kwargs: Any) -> Any:
        assert kwargs["public"] is False and kwargs["dir_mode"] == "skip"
        ref, files = self._ingest(folder)
        if ref in self.datasets:  # Kaggle's own guard
            slug = ref.split("/")[1]
            return {"status": "error", "ref": ref, "error": f'The requested slug "{slug}" is '
                    "already in use by a dataset. Please choose another slug."}  # fmt: skip
        self.created.append({"ref": ref, **kwargs})
        self.datasets[ref] = files
        return {"status": "ok", "error": None, "ref": ref}

    def dataset_create_version(self, folder: str, notes: str, **kwargs: Any) -> Any:
        ref, files = self._ingest(folder)
        self.datasets[ref] = files
        return {"status": "ok", "error": None}

    def dataset_metadata_update(self, ref: str, path: str) -> None:
        self.meta = json.loads((Path(path) / "dataset-metadata.json").read_text())

    def dataset_metadata(self, ref: str, path: str) -> str:
        Path(path).mkdir(parents=True, exist_ok=True)
        target = Path(path) / "dataset-metadata.json"
        info = {"isPrivate": self.meta["isPrivate"] and not getattr(self, "goes_public", False),
                "collaborators": self.meta["collaborators"]}  # fmt: skip
        target.write_text(json.dumps(info))
        return str(target)

    def dataset_list_files(self, ref: str, page_token: Any = None, page_size: int = 20) -> Any:
        self.page_size_seen.append(page_size)
        names = sorted(self.datasets[ref])
        start = int(page_token or 0)
        page = names[start : start + 2]  # two per page: the pages must be followed
        more = start + 2 < len(names)
        return {
            "files": [{"name": n, "total_bytes": self.datasets[ref][n]} for n in page],
            "next_page_token": str(start + 2) if more else None,
            "error_message": None,
        }


def _handoff(tmp_path: Path) -> Path:
    root = tmp_path / "handoff"
    for bundle in ("E7_seed0_B3_pruned", "E7_seed0_B3_outcomes"):
        (root / bundle / "pruned").mkdir(parents=True, exist_ok=True)
        (root / bundle / "bundle_manifest.json").write_text('{"kind": "x"}')
        (root / bundle / "pruned" / "model.safetensors").write_bytes(b"\0" * 3000)
    return root


def test_a_handoff_is_saved_private_and_checked_name_by_name(tmp_path: Path) -> None:
    api = FakeApi(unpack="src")
    api.statuses = ["pending", "ready"]
    slept: list[float] = []
    result = kd.save(api, "soheil", "e7-b3-seed0", [_handoff(tmp_path)], tmp_path / "staging",
                     sleep=slept.append)  # fmt: skip
    assert result.ref == "soheil/e7-b3-seed0" and result.files == 4 and result.bytes == 6000 + 26
    assert result.layout == "src/src/rel"  # the folder name inside the archive, then Kaggle's
    assert "handoff/handoff/E7_seed0_B3_pruned/bundle_manifest.json" in result.listed
    assert slept == [kd.READY_POLL_S] and not (tmp_path / "staging").exists()
    assert api.created[0]["convert_to_csv"] is False
    root = FakeApi(unpack="root")
    assert kd.save(root, "soheil", "e7-b3-seed0", [_handoff(tmp_path)], tmp_path / "s",
                   sleep=lambda s: None).layout == "src/rel"  # fmt: skip


def test_an_existing_name_stops_unless_a_new_version_is_asked(tmp_path: Path) -> None:
    api = FakeApi(existing=("soheil/e7-b3-seed0",))
    with pytest.raises(kd.DatasetError, match="already exists"):
        kd.save(api, "soheil", "e7-b3-seed0", [_handoff(tmp_path)], tmp_path / "s")
    assert api.datasets["soheil/e7-b3-seed0"] == {"x": 1}  # untouched
    result = kd.save(api, "soheil", "e7-b3-seed0", [_handoff(tmp_path)], tmp_path / "s",
                     new_version=True, sleep=lambda s: None)  # fmt: skip
    assert result.files == 4
    with pytest.raises(kd.DatasetError, match="does not exist"):
        kd.save(FakeApi(), "soheil", "other-name", [_handoff(tmp_path)], tmp_path / "s",
                new_version=True)  # fmt: skip


def test_a_listing_that_differs_from_the_source_is_an_error(tmp_path: Path) -> None:
    files = kd.source_files([_handoff(tmp_path)])
    good = {f"handoff/{f.rel}": f.size for f in files}
    assert kd.match_listing(good, files) == "src/rel"
    short = dict(good)
    short.pop(next(iter(short)))
    with pytest.raises(kd.DatasetError, match="missing"):
        kd.match_listing(short, files)
    resized = {k: v + 1 for k, v in good.items()}
    with pytest.raises(kd.DatasetError, match="bytes, source"):
        kd.match_listing(resized, files)
    flat = {f.rel: f.size for f in files}
    assert kd.match_listing(flat, files) == "rel"  # one source: the folder name may be dropped


def test_the_inputs_are_checked_before_anything_is_uploaded(tmp_path: Path) -> None:
    with pytest.raises(kd.DatasetError, match="6-50 characters"):
        kd.check_slug("E7_B3")
    assert kd.check_slug("e7-b3-seed0") == "e7-b3-seed0"
    with pytest.raises(kd.DatasetError, match="not found"):
        kd.source_files([tmp_path / "missing"])
    (tmp_path / "empty").mkdir()
    with pytest.raises(kd.DatasetError, match="empty"):
        kd.source_files([tmp_path / "empty"])
    holder = tmp_path / "with_zip"
    holder.mkdir()
    (holder / "results.zip").write_bytes(b"PK")
    with pytest.raises(kd.DatasetError, match="archive"):
        kd.source_files([holder])


def test_credentials_come_from_secrets_and_are_never_printed(monkeypatch, capsys) -> None:  # noqa: ANN001
    for key in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
        monkeypatch.delenv(key, raising=False)
    secrets = {"KAGGLE_USERNAME": "soheil", "KAGGLE_KEY": "s3cr3t-key"}
    assert kd.load_credentials(secrets.get) == "soheil"
    import os

    assert os.environ["KAGGLE_KEY"] == "s3cr3t-key"
    assert "s3cr3t" not in capsys.readouterr().out
    monkeypatch.delenv("KAGGLE_KEY")
    monkeypatch.delenv("KAGGLE_USERNAME")

    def only_token(key: str) -> str:
        if key != "KAGGLE_API_TOKEN":
            raise KeyError(key)  # a secret that is not there
        return "tok-123"

    assert kd.load_credentials(only_token) is None  # the new-style token, no user name
    assert os.environ["KAGGLE_API_TOKEN"] == "tok-123"

    class Api:
        config_values = {"username": "soheiljafarifard"}

    assert kd.api_user(Api(), None) == "soheiljafarifard" and kd.api_user(Api(), "x") == "x"
    monkeypatch.delenv("KAGGLE_API_TOKEN")
    with pytest.raises(kd.DatasetError, match="no Kaggle login"):
        kd.load_credentials(lambda key: None)


def test_a_403_for_the_new_name_is_not_visible_only_after_a_working_login(tmp_path: Path) -> None:
    """2026-12-01: Kaggle answers 403 Forbidden, not 404, for a name that does not exist."""
    api = FakeApi(missing_answer="403 Client Error: Forbidden for url")
    assert kd.dataset_exists(api, "soheil/new-name") is None
    result = kd.save(api, "soheil", "new-name", [_handoff(tmp_path)], tmp_path / "s",
                     sleep=lambda s: None)  # fmt: skip
    assert result.files == 4
    broken = FakeApi(missing_answer="403 Client Error: Forbidden")
    broken.login_ok = False
    with pytest.raises(kd.DatasetError, match="login does not work"):
        kd.save(broken, "soheil", "new-name", [_handoff(tmp_path)], tmp_path / "s")
    # an existing name the status call cannot see: Kaggle's refusal at creation is the guard
    hidden = FakeApi(missing_answer="403 Client Error: Forbidden")
    hidden.datasets["soheil/new-name"] = {"x": 1}
    hidden.dataset_status = lambda ref: (_ for _ in ()).throw(RuntimeError("403 Forbidden"))
    with pytest.raises(kd.DatasetError, match="already exists: Kaggle refused the name"):
        kd.save(hidden, "soheil", "new-name", [_handoff(tmp_path)], tmp_path / "s")
    assert hidden.datasets["soheil/new-name"] == {"x": 1}  # untouched
    with pytest.raises(RuntimeError, match="500"):
        kd.dataset_exists(FakeApi(missing_answer="500 Server Error"), "soheil/x")


def test_a_401_for_the_new_name_after_a_working_login_is_read_as_not_visible(
    tmp_path: Path,
) -> None:
    """2026-12-14 (the E5 activation B3 rerun): Kaggle answered "401 Client Error: Unauthorized"
    to GetDatasetStatus of a new name right after the login check had worked."""
    answer = "401 Client Error: Unauthorized for url: https://api.kaggle.com/v1/datasets"
    api = FakeApi(missing_answer=answer)
    assert kd.dataset_exists(api, "soheil/e5-act-b3-seed0-pruned") is None
    result = kd.save(api, "soheil", "e5-act-b3-seed0-pruned", [_handoff(tmp_path)],
                     tmp_path / "s", sleep=lambda s: None)  # fmt: skip
    assert result.files == 4 and "soheil/e5-act-b3-seed0-pruned" in api.datasets
    broken = FakeApi(missing_answer=answer)
    broken.login_ok = False  # a login that does not work still stops before anything
    with pytest.raises(kd.DatasetError, match="login does not work"):
        kd.save(broken, "soheil", "x-name", [_handoff(tmp_path)], tmp_path / "s")


def test_the_script_reports_ok_or_error(tmp_path: Path, monkeypatch, capsys) -> None:  # noqa: ANN001
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "save_dataset", Path(__file__).resolve().parents[1] / "scripts" / "save_dataset.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    api = FakeApi()
    monkeypatch.setattr(kd, "load_credentials", lambda: "soheil")
    monkeypatch.setattr(kd, "kaggle_api", lambda: api)
    monkeypatch.setattr(kd, "READY_POLL_S", 0)
    monkeypatch.setattr(kd, "share_with_default", lambda: [])
    handoff = _handoff(tmp_path)
    argv = ["--name", "e7-b3-seed0", "--src", str(handoff), "--staging", str(tmp_path / "st")]
    assert module.main(argv) == 0
    out = capsys.readouterr().out
    assert "DATASET OK soheil/e7-b3-seed0 (4 files" in out and "SHARE: not shared" in out
    assert module.main(argv) == 1  # the name exists now
    assert "DATASET ERROR: soheil/e7-b3-seed0 already exists" in capsys.readouterr().out

    # any other failure: a traceback, then a DATASET ERROR line (2026-12-14: none was printed)
    def crash(ref: str) -> str:
        raise ValueError("an unexpected answer")

    api.dataset_status = crash
    other = ["--name", "e5-act-b3-seed0-pruned", "--src", str(handoff), "--staging",
             str(tmp_path / "st2")]  # fmt: skip
    assert module.main(other) == 1
    captured = capsys.readouterr()
    assert captured.out.rstrip().splitlines()[-1] == (
        "DATASET ERROR: ValueError: an unexpected answer"
    )
    assert "Traceback" in captured.err
    del api.dataset_status
    assert module.main(["--layout-test", "layout-test-x", "--staging", str(tmp_path / "lt")]) == 0
    out = capsys.readouterr().out
    assert "flat_zip: layout src/rel" in out and "inside_zip: layout src/src/rel" in out
    assert "LAYOUT TEST DONE soheil/layout-test-x" in out


def test_sharing_keeps_the_dataset_private_and_reads_it_back(tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001
    api = FakeApi()
    kd.save(api, "soheil", "e7-b3-seed0", [_handoff(tmp_path)], tmp_path / "s",
            sleep=lambda s: None)  # fmt: skip
    notes = kd.share(api, "soheil/e7-b3-seed0", "e7-b3-seed0", ["amir", "acc3"], tmp_path / "sh")
    assert api.meta["isPrivate"] is True  # always sent: the update would make it public
    assert [c["role"] for c in api.meta["collaborators"]] == ["reader", "reader"]
    assert notes == ["shared (read) with amir, acc3"]
    api.goes_public = True
    with pytest.raises(kd.DatasetError, match="IS PUBLIC"):
        kd.share(api, "soheil/e7-b3-seed0", "e7-b3-seed0", ["amir"], tmp_path / "sh2")
    monkeypatch.setenv("MEDCOMPRESS_SHARE_WITH", " amir , acc3,")
    assert kd.share_with_default() == ["amir", "acc3"]
    monkeypatch.delenv("MEDCOMPRESS_SHARE_WITH")
    assert kd.share_with_default(lambda key: None) == []


def test_a_failed_share_never_hides_a_saved_dataset(tmp_path: Path, monkeypatch, capsys) -> None:  # noqa: ANN001
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "save_dataset", Path(__file__).resolve().parents[1] / "scripts" / "save_dataset.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    api = FakeApi()

    def broken(ref: str, path: str) -> None:
        raise RuntimeError("403 Forbidden")

    api.dataset_metadata_update = broken  # type: ignore[method-assign]
    monkeypatch.setattr(kd, "load_credentials", lambda: "soheil")
    monkeypatch.setattr(kd, "kaggle_api", lambda: api)
    monkeypatch.setattr(kd, "READY_POLL_S", 0)
    argv = ["--name", "e7-b3-seed0", "--src", str(_handoff(tmp_path)), "--share-with", "amir",
            "--staging", str(tmp_path / "st")]  # fmt: skip
    assert module.main(argv) == 0
    out = capsys.readouterr().out
    assert out.index("DATASET OK soheil/e7-b3-seed0") < out.index("SHARE ERROR: RuntimeError")

    # the client itself: prints the server's message, then exit(1) (round 2, 2026-12-17)
    def refuses(ref: str, path: str) -> None:
        print('The following collaborator usernames don\'t exist: "stamirr"')
        raise SystemExit(1)

    api.dataset_metadata_update = refuses  # type: ignore[method-assign]
    argv[1], argv[-1] = "e7-b2-seed2", str(tmp_path / "st2")
    assert module.main(argv) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[-2].startswith("DATASET OK soheil/e7-b2-seed2 (4 files")
    assert lines[-1] == (
        'SHARE ERROR: The following collaborator usernames don\'t exist: "stamirr"; the dataset '
        "is saved; share soheil/e7-b2-seed2 on Kaggle by hand"
    )
    assert kd.user_names("soheiljafarifard, Stamir,") == ["soheiljafarifard", "stamir"]


# ------------------------------------------------- PolypGen: shared with Soheil only (2026-12-20)


def _script(monkeypatch, api: FakeApi, user: str, secret: str | None) -> Any:  # noqa: ANN001
    """save_dataset.py with a fake client logged in as ``user`` and a fake Kaggle Secret
    ``MEDCOMPRESS_SHARE_WITH`` (no environment variable unless a test sets one)."""
    import importlib.util
    import sys
    import types

    spec = importlib.util.spec_from_file_location(
        "save_dataset", Path(__file__).resolve().parents[1] / "scripts" / "save_dataset.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    logins: list[str] = []

    def credentials() -> str:
        logins.append(user)
        return user

    secrets = types.ModuleType("kaggle_secrets")

    class UserSecretsClient:
        def get_secret(self, key: str) -> str | None:
            return secret if key == "MEDCOMPRESS_SHARE_WITH" else None

    secrets.UserSecretsClient = UserSecretsClient  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kaggle_secrets", secrets)
    monkeypatch.delenv("MEDCOMPRESS_SHARE_WITH", raising=False)
    monkeypatch.setattr(kd, "load_credentials", credentials)
    monkeypatch.setattr(kd, "kaggle_api", lambda: api)
    monkeypatch.setattr(kd, "READY_POLL_S", 0)
    module.logins = logins
    return module


def _polypgen_raw(tmp_path: Path) -> Path:
    root = tmp_path / "polypgen-raw" / "PolypGen2021_MultiCenterData" / "data_C1" / "images_C1"
    root.mkdir(parents=True)
    (root / "a.jpg").write_bytes(b"\xff" * 100)
    return tmp_path / "polypgen-raw"


AMIR_SECRET = "soheiljafarifard,alexbd79"  # Amir's Kaggle Secret as it is (2026-12-20)


def test_polypgen_data_is_refused_with_amirs_secret_before_any_login_or_upload(
    tmp_path: Path,
    monkeypatch,
    capsys,  # noqa: ANN001
) -> None:
    api = FakeApi()
    script = _script(monkeypatch, api, "stamir", AMIR_SECRET)
    argv = ["--name", "polypgen-raw", "--src", str(_polypgen_raw(tmp_path)),
            "--staging", str(tmp_path / "st")]  # fmt: skip
    assert script.main(argv) == 1
    out = capsys.readouterr().out
    assert "DATASET ERROR: polypgen-raw holds PolypGen data" in out
    assert "not soheiljafarifard, alexbd79" in out and "Nothing was saved" in out
    assert api.created == [] and script.logins == []  # refused before the credentials
    assert "a.jpg" not in out  # no file name of the release

    # an explicit --share-with naming account 3 is refused the same way
    assert script.main([*argv, "--share-with", "soheiljafarifard,alexbd79"]) == 1
    # so is an empty list (the rule is "exactly soheiljafarifard") and anyone else
    for value in ("", "stamir", "alexbd79"):
        monkeypatch.setenv("MEDCOMPRESS_SHARE_WITH", value)
        assert script.main(argv) == 1
    assert api.created == [] and script.logins == []
    capsys.readouterr()

    # the cell's own line: MEDCOMPRESS_SHARE_WITH=soheiljafarifard beats the Secret
    monkeypatch.setenv("MEDCOMPRESS_SHARE_WITH", "soheiljafarifard")
    assert script.main(argv) == 0
    out = capsys.readouterr().out
    assert "DATASET OK stamir/polypgen-raw" in out
    assert "SHARE OK shared (read) with soheiljafarifard" in out
    assert [c["username"] for c in api.meta["collaborators"]] == ["soheiljafarifard"]
    assert [c["ref"] for c in api.created] == ["stamir/polypgen-raw"]


def test_polypgen_data_under_another_name_or_from_another_account_is_refused(
    tmp_path: Path,
    monkeypatch,
    capsys,  # noqa: ANN001
) -> None:
    api = FakeApi()
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    (frozen / "external_test.csv").write_text("sample_id,image\n")
    release = tmp_path / "release" / "sequenceData" / "positive" / "seq1"
    release.mkdir(parents=True)
    (release / "b.jpg").write_bytes(b"\xff" * 10)
    script = _script(monkeypatch, api, "stamir", AMIR_SECRET)
    for name, src in (("my-frozen-set", frozen), ("my-release", tmp_path / "release")):
        assert script.main(["--name", name, "--src", str(src)]) == 1
        assert f"DATASET ERROR: {name} holds PolypGen data" in capsys.readouterr().out
    # the right list, but saved from Soheil's or account 3's account: refused after the login
    monkeypatch.setenv("MEDCOMPRESS_SHARE_WITH", "soheiljafarifard")
    for user in ("soheiljafarifard", "alexbd79"):
        other = _script(monkeypatch, api, user, AMIR_SECRET)
        monkeypatch.setenv("MEDCOMPRESS_SHARE_WITH", "soheiljafarifard")
        assert other.main(["--name", "polypgen-external-set", "--src", str(frozen)]) == 1
        assert "saved from Amir's account (stamir) only" in capsys.readouterr().out
    assert api.created == []
    # sharing by hand later is guarded by the name too
    with pytest.raises(kd.DatasetError, match="holds PolypGen data"):
        kd.share(api, "stamir/polypgen-raw", "polypgen-raw", ["alexbd79"], tmp_path / "sh")
    assert kd.polypgen_kind("e7-b3-seed0", kd.source_files([_handoff(tmp_path)])) is None


def test_polypgen_outcomes_go_to_the_authors_accounts_only(
    tmp_path: Path,
    monkeypatch,
    capsys,  # noqa: ANN001
) -> None:
    api = FakeApi()
    handoff = tmp_path / "handoff" / "E2_seed0_external_outcomes"
    handoff.mkdir(parents=True)
    (handoff / "outcomes_external.npz").write_bytes(b"\0" * 64)
    src = str(tmp_path / "handoff")
    assert kd.polypgen_kind("e2-s0-external", kd.source_files([Path(src)])) == "outcomes"
    script = _script(monkeypatch, api, "soheiljafarifard", AMIR_SECRET)
    assert script.main(["--name", "e2-s0-external", "--src", src]) == 1
    assert "holds PolypGen outcomes" in capsys.readouterr().out
    monkeypatch.setenv("MEDCOMPRESS_SHARE_WITH", "stamir")
    assert script.main(["--name", "e2-s0-external", "--src", src]) == 0
    assert "SHARE OK shared (read) with stamir" in capsys.readouterr().out
    third = _script(monkeypatch, api, "alexbd79", AMIR_SECRET)
    monkeypatch.setenv("MEDCOMPRESS_SHARE_WITH", "soheiljafarifard")
    assert third.main(["--name", "e2-s1-external", "--src", src]) == 1
    assert "saved from an author's account only, not alexbd79" in capsys.readouterr().out
    assert [c["ref"] for c in api.created] == ["soheiljafarifard/e2-s0-external"]


def test_the_sharing_check_reads_only_and_names_each_gap(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """RC-X2S: the owner sees whom a dataset lacks, the reader whether it is visible."""
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "check_sharing.py"
    spec = importlib.util.spec_from_file_location("check_sharing", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    settings = {"soheil/both": (True, ["stamir", "other"]), "soheil/one": (True, ["other"]),
                "soheil/open": (False, ["stamir"])}  # fmt: skip
    answers = {"third/hidden": "403 Client Error: Forbidden for url",
               "third/none": "404 Client Error: Not Found for url",
               "third/busy": "500 Server Error for url",
               "third/login": "401 Client Error: Unauthorized for url"}  # fmt: skip

    class Api:
        def dataset_list(self, mine: bool = False) -> list:
            return []

        def dataset_status(self, ref: str) -> str:  # the owner's only (2026-12-25)
            raise RuntimeError("403 Client Error: Forbidden for url")

        def dataset_list_files(self, ref: str, page_token: Any = None, page_size: int = 20) -> Any:
            if ref in answers:
                raise RuntimeError(answers[ref])
            if ref == "third/refused":  # the client can hand the refusal back as a field
                return {"files": None, "error_message": "403 Forbidden"}
            names = [] if ref == "third/empty" else ["a.npz", "b.npz"]
            return {"files": [{"name": n, "total_bytes": 1} for n in names]}

        def dataset_metadata(self, ref: str, path: str) -> str:
            private, users = settings[ref]
            Path(path).mkdir(parents=True, exist_ok=True)
            target = Path(path) / "dataset-metadata.json"
            target.write_text(json.dumps(
                {"info": {"isPrivate": private, "collaborators": [{"username": u} for u in users]}}
            ))  # fmt: skip
            return str(target)

    # no update, creation or download exists on this client: any such call would fail
    monkeypatch.setattr(kd, "load_credentials", lambda: "soheil")
    monkeypatch.setattr(kd, "kaggle_api", Api)
    assert script.main(["--with", "Stamir", "both", "soheil/one", "open"]) == 1
    out = capsys.readouterr().out
    assert "SHARED soheil/both: private, shared with other, stamir" in out
    assert "GAP soheil/one: not shared with stamir" in out
    assert "GAP soheil/open: IT IS PUBLIC" in out and "3 datasets checked: 2 gaps" in out
    assert script.main(["third/seen", "both"]) == 0
    # shared to read: the status is refused, the file listing is not
    assert kd.dataset_exists(Api(), "third/seen") is None
    assert "READABLE third/seen: this account (soheil) can read it (2 files)" in (
        capsys.readouterr().out)  # fmt: skip
    assert script.main(["third/hidden", "third/none", "third/refused"]) == 1
    out = capsys.readouterr().out
    assert "GAP third/hidden: this account (soheil) cannot see it" in out
    assert "(listing its files: RuntimeError: 403 Client Error: Forbidden for url)" in out
    assert "3 datasets checked: 3 gaps, 0 not read" in out
    assert script.main(["third/busy", "third/login", "third/empty", "third/seen"]) == 2
    assert "4 datasets checked: 0 gaps, 3 not read" in capsys.readouterr().out
    assert script.main(["gone", "both"]) == 2  # a failed reading is not a gap and not an OK
    assert "ERROR gone" in capsys.readouterr().out
