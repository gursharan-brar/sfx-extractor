from typer.testing import CliRunner

from captioncut.cli import app
from conftest import needs_tools

pytestmark = needs_tools
runner = CliRunner()


def test_cli_list_verify_readme_dedupe(extracted):
    lib, work = str(extracted["library"]), str(extracted["work"])
    r = runner.invoke(app, ["list", "--library", lib])
    assert r.exit_code == 0 and "reel_a" in r.output and "p1" in r.output
    r = runner.invoke(app, ["list", "reel_a", "--library", lib])
    assert r.exit_code == 0 and "p1_01_gears.wav" in r.output
    r = runner.invoke(app, ["verify", "--library", lib])
    assert r.exit_code == 0 and "cuts checked" in r.output
    r = runner.invoke(app, ["readme", "--library", lib])
    assert r.exit_code == 0 and "README.md" in r.output
    r = runner.invoke(app, ["dedupe", "reel_c", "--library", lib, "--work", work])
    assert r.exit_code == 0 and "duplicate of reel_a" in r.output
    r = runner.invoke(app, ["review", "reel_b", "--library", lib, "--work", work])
    assert r.exit_code == 0 and "contact.png" in r.output


def test_cli_extract_and_extract_all(fixtures, tmp_path):
    folder = tmp_path / "in"
    folder.mkdir()
    (folder / "Reel B.mp4").write_bytes(fixtures["videos"]["reel_b"].read_bytes())
    lib, work = str(tmp_path / "library"), str(tmp_path / "work")
    r = runner.invoke(app, ["extract-all", str(folder), "--creator", "@x", "--library", lib, "--work", work])
    assert r.exit_code == 0, r.output
    assert "reel_b" in r.output and "p1" in r.output
    r = runner.invoke(app, ["extract", str(fixtures["videos"]["reel_b"]), "--pack", "again", "--prefix", "p1",
                            "--library", lib, "--work", work])
    assert r.exit_code == 1 and "already used" in r.output


def test_cli_missing_file_exit_code(tmp_path):
    r = runner.invoke(app, ["extract", str(tmp_path / "missing.mp4")])
    assert r.exit_code != 0
