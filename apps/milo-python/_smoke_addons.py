"""Offline smoke for addons.py (/addons).

Redirects docs.DOCS_DIR and every data file addons and skills write to temp
dirs and asserts the real desktop Skills folder and data/ files are
untouched. Imports only stdlib, docs, skills and addons: no audio, no LLM, no
network, so it runs anywhere.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import addons
import docs
import skills

REAL_SKILLS = docs.DOCS_DIR.expanduser() / skills.SKILLS_REL


def check(label: str, cond: bool, detail: object = "") -> None:
    print(("  OK  " if cond else "  FAIL ") + label + (f"  -> {detail!r}" if detail and not cond else ""))
    if not cond:
        sys.exit(1)


def raises(fn, *args) -> str:
    try:
        fn(*args)
    except (addons.AddonError, skills.SkillsError) as e:
        return str(e)
    return ""


def _snapshot(p: Path) -> list[tuple[str, int]]:
    if not p.exists():
        return []
    return sorted((str(f.relative_to(p)), f.stat().st_mtime_ns) for f in p.rglob("*"))


SKILL = '---\nname: {n}\ndescription: "{d}"\nwhen: "{w}"\n---\n\n# Steps\n1. do {n}\n'


def make_zip(path: Path, files: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, text in files.items():
            zf.writestr(name, text)
    return path


def two_skill_zip(where: Path, addon: str = "house-pack", a: str = "lights", b: str = "garage") -> Path:
    return make_zip(where / f"{addon}.zip", {
        f"{addon}/ADDON.md": f'---\nname: {addon}\ndescription: "Home bits"\nversion: 2\nauthor: Sam\n---\n',
        f"{addon}/{a}/SKILL.md": SKILL.format(n=a, d="Turn the lights on", w="lights on; lamp"),
        f"{addon}/{a}/scripts/on.py": "print('on')\n",
        f"{addon}/{b}/SKILL.md": SKILL.format(n=b, d="Open the garage", w="garage"),
        f"{addon}/{b}/notes.txt": "not a skill file",
    })


def test_install(tmp: Path) -> None:
    print("== install ==")
    z = two_skill_zip(tmp)
    msg = addons.install(str(z))
    check("install says what went in", "house-pack 2 by Sam" in msg and "lights" in msg, msg)
    check("install mentions the script okay", "okay" in msg, msg)
    check("install names skipped files", "garage/notes.txt" in msg, msg)
    names = [s.name for s in skills.scan()]
    check("both skills scan", {"lights", "garage"} <= set(names), names)
    lights = skills.find("lights")
    check("when: phrases kept", lights.when == ("lights on", "lamp"), lights.when)
    check("script came along", lights.scripts == ("on.py",), lights.scripts)
    check("notes.txt not copied", not (lights.dir.parent / "garage" / "notes.txt").exists())
    pending = skills.pending_approval("lights", "on")
    check("installed script still needs an okay", pending is not None)
    check("run refuses without the okay", "okay" in raises(skills.run_script, "lights", "on"))
    reg = json.loads(addons.REGISTRY.read_text())
    check("registry entry", reg["house-pack"]["skills"] == ["garage", "lights"]
          and reg["house-pack"]["author"] == "Sam", reg)
    check("addon_of", addons.addon_of("lights") == "house-pack" and addons.addon_of("nope") == "")
    check("lines lists it", addons.lines() == ["house-pack 2 by Sam: garage, lights"], addons.lines())
    audit = skills.AUDIT_LOG.read_text(encoding="utf-8")
    check("install audited", "\tINSTALL\tlights\t-\thouse-pack\t" in audit, audit)


def test_refusals(tmp: Path) -> None:
    print("== refusals ==")
    again = raises(addons.install, str(two_skill_zip(tmp)))
    check("same addon twice refused", "already installed" in again, again)

    other = tmp / "other"
    other.mkdir()
    clash = raises(addons.install, str(two_skill_zip(other, addon="other-pack", a="lamp", b="garage")))
    check("skill name clash refused", "garage" in clash and "never overwrite" in clash, clash)
    check("nothing from the clashing addon written", "lamp" not in [s.name for s in skills.scan()])

    evil = make_zip(tmp / "evil.zip", {
        "evil/x/SKILL.md": SKILL.format(n="x", d="x", w="x"),
        "../evil.py": "print('out')\n",
    })
    msg = raises(addons.install, str(evil))
    check("zip that climbs out refused", "won't unpack" in msg, msg)
    check("nothing landed outside", not (tmp.parent / "evil.py").exists())

    absolute = make_zip(tmp / "abs.zip", {"/etc/x/SKILL.md": "x"})
    check("absolute member refused", "won't unpack" in raises(addons.install, str(absolute)))

    bad = make_zip(tmp / "bad.zip", {
        "bad/ok/SKILL.md": SKILL.format(n="ok", d="fine", w="ok"),
        "bad/broken/SKILL.md": SKILL.format(n="broken", d="broken", w="b"),
        "bad/broken/scripts/x.py": "def (:\n",
    })
    msg = raises(addons.install, str(bad))
    check("a script that doesn't compile refuses the whole addon", "syntax error" in msg, msg)
    check("...and writes none of it", "ok" not in [s.name for s in skills.scan()])

    big = tmp / "big.zip"
    with zipfile.ZipFile(big, "w") as zf:
        for i in range(addons.MAX_ADDON_FILES + 1):
            zf.writestr(f"big/s/f{i}.txt", "x")
    check("too many files refused", "at most" in raises(addons.install, str(big)))

    empty = make_zip(tmp / "empty.zip", {"empty/readme.txt": "hi"})
    check("no skills refused", "no skills" in raises(addons.install, str(empty)))
    check("missing path", "can't find" in raises(addons.install, str(tmp / "nope.zip")))
    (tmp / "notes.txt").write_text("hi", encoding="utf-8")
    check("not a zip", "isn't a .zip" in raises(addons.install, str(tmp / "notes.txt")))


def test_folder_and_single_skill(tmp: Path) -> None:
    print("== folder + single skill ==")
    d = tmp / "solo"
    (d / "scripts").mkdir(parents=True)
    (d / "SKILL.md").write_text(SKILL.format(n="solo", d="One thing", w="solo"), encoding="utf-8")
    (d / "scripts" / "go.sh").write_text("echo hi\n", encoding="utf-8")
    (d / ".history").mkdir()
    (d / ".history" / "001-SKILL.md").write_text("old", encoding="utf-8")
    msg = addons.install(str(d))
    check("a lone skill folder is a one-skill addon", "installed solo 1 by unknown: solo" in msg, msg)
    check(".history not copied", not (skills.find("solo").dir / ".history" / "001-SKILL.md").exists())
    check("bash script kept", skills.find("solo").scripts == ("go.sh",))

    rel = docs.DOCS_DIR / "Downloads"
    rel.mkdir()
    two_skill_zip(rel, addon="yard", a="mower", b="sprinkler")
    msg = addons.install("Downloads/yard.zip")
    check("a path relative to the desktop works", "installed yard" in msg, msg)

    wrapped = make_zip(tmp / "seedbox.zip", {"seedbox/sprout/SKILL.md": SKILL.format(n="sprout", d="Sprout", w="sprout")})
    msg = addons.install(str(wrapped))
    check("a folder holding one skill folder is that addon, not the skill", "installed seedbox 1 by unknown: sprout" in msg, msg)


def test_remove() -> None:
    print("== remove ==")
    skills.approve(skills._script_key("lights", "on.py"), always=True)
    msg = addons.remove("house-pack")
    check("remove says where they went", "Skills/.removed/house-pack-" in msg, msg)
    names = [s.name for s in skills.scan()]
    check("skills gone from the list", "lights" not in names and "garage" not in names, names)
    kept = list((docs.DOCS_DIR / addons.REMOVED_REL).glob("house-pack-*/lights/SKILL.md"))
    check("files kept under .removed, not deleted", len(kept) == 1, kept)
    allow = json.loads(skills.ALLOWLIST_FILE.read_text()) if skills.ALLOWLIST_FILE.exists() else {}
    check("its script approval dropped", skills._script_key("lights", "on.py") not in allow, allow)
    check("registry entry gone", "house-pack" not in addons.installed())
    check("unknown addon", "no addon called" in raises(addons.remove, "house-pack"))
    again = addons.install(str(TMP / "house-pack.zip"))
    check("can install again after remove", "installed house-pack" in again, again)
    check(".removed is not a skill", ".removed" not in [s.name for s in skills.scan()])


def test_pack(tmp: Path) -> None:
    print("== pack ==")
    skills.write("tea-timer", "Time a cup of tea", "1. start a timer", {"brew.py": "print('steep')\n"},
                 when=["tea", "brew"])
    skills.patch("tea-timer", "SKILL.md", "start a timer", "start a 4 minute timer")
    skills.write("kettle", "Boil the kettle", "1. boil")
    check("tea-timer has history to leave out", (skills.find("tea-timer").dir / ".history").is_dir())
    names, name, ver = addons.parse_pack_args("tea-timer kettle as tea-set version 2")
    check("args parse", (names, name, ver) == (["tea-timer", "kettle"], "tea-set", "2"), (names, name, ver))
    os.environ["MILO_ADDON_AUTHOR"] = "Kit"
    try:
        msg = addons.pack(names, name, ver)
    finally:
        os.environ.pop("MILO_ADDON_AUTHOR", None)
    check("pack says where", "Addons/tea-set-2.zip" in msg and "by Kit" in msg, msg)
    z = docs.DOCS_DIR / "Addons" / "tea-set-2.zip"
    with zipfile.ZipFile(z) as zf:
        got = sorted(zf.namelist())
        label = zf.read("tea-set/ADDON.md").decode()
    want = sorted(["tea-set/ADDON.md", "tea-set/tea-timer/SKILL.md",
                   "tea-set/tea-timer/scripts/brew.py", "tea-set/kettle/SKILL.md"])
    check("zip holds exactly the label, SKILL.md files and scripts", got == want, got)
    check("label carries name, version, author", "name: tea-set" in label and 'version: "2"' in label
          and 'author: "Kit"' in label, label)
    check("same name and version refused", "already there" in raises(addons.pack, names, name, ver))
    check("unknown skill refused", "don't have a skill" in raises(addons.pack, ["nope"]))
    check("default name and version", "Addons/kettle-1.zip" in addons.pack(["kettle"]))

    # Round trip: another Milo's desktop installs it.
    home = docs.DOCS_DIR
    with tempfile.TemporaryDirectory() as other, tempfile.TemporaryDirectory() as data:
        saved = (skills.ALLOWLIST_FILE, skills.AUDIT_LOG, skills.STATS_FILE, addons.REGISTRY)
        docs.DOCS_DIR = Path(other)
        skills.ALLOWLIST_FILE = Path(data) / "a.json"
        skills.AUDIT_LOG = Path(data) / "audit.log"
        skills.STATS_FILE = Path(data) / "stats.json"
        addons.REGISTRY = Path(data) / "addons.json"
        try:
            msg = addons.install(str(z))
            check("the packed zip installs on another desktop", "installed tea-set 2 by Kit" in msg, msg)
            t = skills.find("tea-timer")
            check("round trip keeps body, when: and script",
                  "4 minute" in skills.read("tea-timer", count=False) and t.when == ("tea", "brew")
                  and t.scripts == ("brew.py",), t)
            check("its script needs an okay there", skills.pending_approval("tea-timer", "brew") is not None)
        finally:
            docs.DOCS_DIR = home
            skills.ALLOWLIST_FILE, skills.AUDIT_LOG, skills.STATS_FILE, addons.REGISTRY = saved


def _names() -> list[str]:
    return [s.name for s in skills.scan()]


def test_modpacks(tmp: Path) -> None:
    print("== modpacks ==")
    check("no pack on to start", addons.active() == "" and skills.switched_off() == set())
    msg = addons.modpack_save("home")
    check("save writes what's installed", "Modpacks/home.md" in msg and "house-pack" in msg, msg)
    check("save never overwrites", "already there" in raises(addons.modpack_save, "home"))
    check("saved pack reads back", addons.modpacks()["home"]["addons"] == ["house-pack", "seedbox", "solo", "yard"],
          addons.modpacks())

    (docs.DOCS_DIR / "Modpacks" / "work.md").write_text(
        '---\nname: work\ndescription: "Work flavour"\n---\n\n- solo\n- ghost  # not installed\n',
        encoding="utf-8")
    msg = addons.modpack_use("work")
    check("use says what's on and what's missing", "work is on: solo" in msg and "not installed: ghost" in msg, msg)
    names = _names()
    check("addon skills outside the pack are off", "lights" not in names and "mower" not in names, names)
    check("pack's addon and his own skills stay on", {"solo", "tea-timer", "kettle"} <= set(names), names)
    check("off skills gone from the prompt list", "lights" not in skills.prompt_block())
    check("read_skill says switched off", "switched off" in raises(skills.read, "lights"))
    check("run_script says switched off", "switched off" in raises(skills.run_script, "lights", "on"))
    check("write won't write over an off skill", "switched-off" in raises(skills.write, "lights", "x", "y"))
    check("the choice is on disk", addons.ACTIVE_FILE.read_text().strip() == "work"
          and "lights" in json.loads(skills.OFF_FILE.read_text()))
    check("/pack lines mark the one that's on", any(r.startswith("* work") and "ghost" in r
                                                   for r in addons.modpack_lines()), addons.modpack_lines())

    (tmp / "later").mkdir()
    two_skill_zip(tmp / "later", addon="porch", a="doorbell", b="porch-light")
    msg = addons.install(str(tmp / "later" / "porch.zip"))
    check("install while a pack is on says it's off", "doesn't list porch" in msg, msg)
    check("...and it is", "doorbell" not in _names())
    addons.remove("porch")
    check("remove while a pack is on keeps the list clean", "doorbell" not in skills.switched_off())

    msg = addons.modpack_off()
    check("off turns every addon on", "every addon is on" in msg and {"lights", "mower"} <= set(_names()))
    check("off clears the files", not skills.OFF_FILE.exists() and addons.active() == "")
    check("unknown pack", "no modpack called" in raises(addons.modpack_use, "nope"))


def test_modpack_zip(tmp: Path) -> None:
    print("== modpack zip ==")
    inner = make_zip(tmp / "tools.zip", {
        "shed/ADDON.md": '---\nname: shed\nversion: 1\nauthor: Jo\n---\n',
        "shed/rake/SKILL.md": SKILL.format(n="rake", d="Rake leaves", w="rake"),
    })
    z = tmp / "garden.zip"
    # The inner zip goes in as raw bytes (writestr of a str would re-encode it).
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("garden/MODPACK.md", '---\nname: garden\ndescription: "Yard work"\n---\n\n- seeds\n- shed\n- solo\n')
        zf.writestr("garden/seeds/plant/SKILL.md", SKILL.format(n="plant", d="Plant seeds", w="plant"))
        zf.writestr("garden/seeds/plant/scripts/sow.py", "print('sow')\n")
        zf.writestr("garden/tools.zip", inner.read_bytes())
        zf.writestr("garden/solo/SKILL.md", SKILL.format(n="solo", d="One thing", w="solo"))
    msg = addons.install(str(z))
    check("modpack zip installs its addons", "installed the garden modpack: seeds, shed" in msg, msg)
    check("an addon already installed is kept", "already had solo" in msg, msg)
    check("its skills scan", {"plant", "rake"} <= set(_names()), _names())
    check("pack file saved", addons.modpacks()["garden"]["addons"] == ["seeds", "shed", "solo"])
    check("nested zip's label kept", addons.installed()["shed"]["author"] == "Jo")
    check("same modpack twice refused", "already on the desktop" in raises(addons.install, str(z)))
    check("use it", "garden is on: seeds, shed, solo" in addons.modpack_use("garden"))
    check("...house-pack off", "lights" not in _names())
    addons.modpack_off()

    clash = make_zip(tmp / "clash.zip", {
        "kit/MODPACK.md": '---\nname: kit\n---\n',
        "kit/a/one/SKILL.md": SKILL.format(n="one", d="One", w="one"),
        "kit/b/kettle/SKILL.md": SKILL.format(n="kettle", d="Kettle again", w="kettle"),
    })
    msg = raises(addons.install, str(clash))
    check("a clash anywhere refuses the whole modpack", "kettle" in msg and "never overwrite" in msg, msg)
    check("...nothing from it written", "one" not in _names() and "a" not in addons.installed()
          and "kit" not in addons.modpacks())


TMP = Path()

if __name__ == "__main__":
    before = _snapshot(REAL_SKILLS)
    real = (docs.DOCS_DIR, skills.ALLOWLIST_FILE, skills.AUDIT_LOG, skills.RUNS_DIR,
            skills.STATS_FILE, addons.REGISTRY, skills.OFF_FILE, addons.ACTIVE_FILE)
    real_data = [p.stat().st_mtime_ns if p.exists() else None for p in real[1:]]
    with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as data, \
            tempfile.TemporaryDirectory() as src:
        docs.DOCS_DIR = Path(d)
        skills.ALLOWLIST_FILE = Path(data) / "script_allowlist.json"
        skills.AUDIT_LOG = Path(data) / "script_audit.log"
        skills.RUNS_DIR = Path(data) / "script_runs"
        skills.STATS_FILE = Path(data) / "skill_stats.json"
        addons.REGISTRY = Path(data) / "addons.json"
        skills.OFF_FILE = Path(data) / "skills_off.json"
        addons.ACTIVE_FILE = Path(data) / "modpack"
        TMP = Path(src)
        try:
            test_install(TMP)
            test_refusals(TMP)
            test_folder_and_single_skill(TMP)
            test_remove()
            test_pack(TMP)
            test_modpacks(TMP)
            test_modpack_zip(TMP)
        finally:
            (docs.DOCS_DIR, skills.ALLOWLIST_FILE, skills.AUDIT_LOG, skills.RUNS_DIR,
             skills.STATS_FILE, addons.REGISTRY, skills.OFF_FILE, addons.ACTIVE_FILE) = real
    check("real desktop Skills folder untouched", _snapshot(REAL_SKILLS) == before)
    check("real allowlist, audit log, run logs, skill stats and addon list untouched",
          [p.stat().st_mtime_ns if p.exists() else None for p in real[1:]] == real_data)
    print("all addon checks passed")
