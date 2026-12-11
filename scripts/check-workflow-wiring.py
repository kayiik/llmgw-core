#!/usr/bin/env python3
"""Semantic GitHub Actions wiring checks that actionlint does not perform.

The release pipelines in this family failed at startup/resume time, not at
YAML-parse time: a reusable workflow referenced an input that was declared
only for workflow_dispatch, a caller granted fewer permissions than the
called workflow requested, a job tried to read draft releases with a
read-only token, and a Dockerfile builder pin lagged go.mod. This script
checks that defect class deterministically, with no third-party packages.

Usage:
  check-workflow-wiring.py [repo-root]   check a repository tree
  check-workflow-wiring.py --self-test   prove the checks catch the
                                         pre-fix shapes and accept the
                                         fixed shapes
"""

import re
import sys
from pathlib import Path

LEVELS = {"none": 0, "read": 1, "write": 2}


def indent_of(line):
    return len(line) - len(line.lstrip(" "))


def block_lines(lines, start, indent):
    """Lines after index start that belong to a block at the given indent."""
    out = []
    for line in lines[start + 1:]:
        if line.strip() and indent_of(line) <= indent:
            break
        out.append(line)
    return out


def mapping_at(lines, indent):
    """key -> (index, inline value) for mapping entries at exactly indent."""
    out = {}
    for i, line in enumerate(lines):
        if indent_of(line) != indent:
            continue
        m = re.match(r"\s*([A-Za-z0-9_.-]+):\s*(.*?)\s*$", line)
        if m and not line.lstrip().startswith("- "):
            out[m.group(1)] = (i, m.group(2))
    return out


def parse_permissions(lines, start, indent):
    """Permission map declared at lines[start] (a `permissions:` key)."""
    inline = mapping_at([lines[start]], indent)
    value = list(inline.values())[0][1] if inline else ""
    if value in ("read-all", "write-all"):
        return {"*": value.split("-")[0]}
    if value:
        return {}
    perms = {}
    for line in block_lines(lines, start, indent):
        if indent_of(line) == indent + 2:
            m = re.match(r"\s*([A-Za-z0-9_-]+):\s*([A-Za-z-]+)\s*$", line)
            if m:
                perms[m.group(1)] = m.group(2)
    return perms


class Workflow:
    def __init__(self, name, text):
        self.name = name
        self.text = text
        self.lines = text.splitlines()
        self.triggers = {}      # trigger -> {input: {"required": bool, "default": bool}}
        self.secrets_declared = {}
        self.permissions = None  # top-level map or None
        self.jobs = {}           # id -> dict
        self._parse()

    def _parse(self):
        top = mapping_at(self.lines, 0)
        if "on" in top:
            self._parse_triggers(top["on"][0])
        if "permissions" in top:
            self.permissions = parse_permissions(self.lines, top["permissions"][0], 0)
        if "jobs" in top:
            self._parse_jobs(top["jobs"][0])

    def _parse_triggers(self, start):
        body = block_lines(self.lines, start, 0)
        triggers = mapping_at(body, 2)
        for trigger, (rel, _inline) in triggers.items():
            inputs = {}
            secrets = {}
            section = block_lines(body, rel, 2)
            keys = mapping_at(section, 4)
            for kind, sink in (("inputs", inputs), ("secrets", secrets)):
                if kind not in keys:
                    continue
                decls = block_lines(section, keys[kind][0], 4)
                for name, (drel, _di) in mapping_at(decls, 6).items():
                    fields = mapping_at(block_lines(decls, drel, 6), 8)
                    sink[name] = {
                        "required": fields.get("required", (0, ""))[1] == "true",
                        "default": "default" in fields,
                    }
            self.triggers[trigger] = inputs
            if trigger == "workflow_call":
                self.secrets_declared = secrets

    def _parse_jobs(self, start):
        body = block_lines(self.lines, start, 0)
        for job_id, (rel, _inline) in mapping_at(body, 2).items():
            section = block_lines(body, rel, 2)
            fields = mapping_at(section, 4)
            job = {"uses": None, "permissions": None, "with": {}, "secrets": None,
                   "text": "\n".join(section)}
            if "uses" in fields:
                job["uses"] = fields["uses"][1].strip("'\"")
            if "permissions" in fields:
                job["permissions"] = parse_permissions(section, fields["permissions"][0], 4)
            if "with" in fields:
                with_body = block_lines(section, fields["with"][0], 4)
                job["with"] = {k: v for k, (_i, v) in mapping_at(with_body, 6).items()}
            if "secrets" in fields:
                inline = fields["secrets"][1]
                if inline == "inherit":
                    job["secrets"] = "inherit"
                else:
                    sec_body = block_lines(section, fields["secrets"][0], 4)
                    job["secrets"] = {k: v for k, (_i, v) in mapping_at(sec_body, 6).items()}
            self.jobs[job_id] = job

    def referenced_inputs(self):
        refs = set()
        for line in self.lines:
            if line.lstrip().startswith("#"):
                continue
            refs.update(re.findall(r"\binputs\.([A-Za-z0-9_-]+)", line))
        return refs

    def effective_permissions(self, job):
        if job["permissions"] is not None:
            return job["permissions"]
        return self.permissions


def covers(granted, requested):
    """True when granted permission map covers every requested entry."""
    if granted is None:
        return True  # no restriction declared: default token permissions
    for scope, level in requested.items():
        have = granted.get(scope, granted.get("*", "none"))
        if LEVELS.get(have, 0) < LEVELS.get(level, 0):
            return False
    return True


def check_workflows(workflows):
    """workflows: {filename: Workflow}. Returns a list of failures."""
    failures = []

    def fail(msg):
        failures.append(msg)

    for wf in workflows.values():
        # Every referenced input must be declared for each trigger that
        # supplies inputs. A reference reachable via workflow_call but
        # declared only for workflow_dispatch fails startup validation
        # before any job is created.
        refs = wf.referenced_inputs()
        input_triggers = [t for t in ("workflow_dispatch", "workflow_call")
                          if t in wf.triggers]
        if refs and not input_triggers:
            fail(f"{wf.name}: references inputs {sorted(refs)} but declares "
                 f"no workflow_dispatch/workflow_call trigger")
        for trigger in input_triggers:
            declared = wf.triggers[trigger]
            for ref in sorted(refs - set(declared)):
                fail(f"{wf.name}: inputs.{ref} is referenced but not declared "
                     f"for {trigger}")

        for job_id, job in wf.jobs.items():
            # A job that inspects draft releases needs push access: draft
            # releases are invisible to a contents:read token, so the job
            # silently sees no draft and resume logic never recognises
            # its own staged release.
            if re.search(r"\.draft(?![A-Za-z0-9_])", job["text"]) or "gh release view" in job["text"]:
                perms = wf.effective_permissions(job)
                if perms is not None and LEVELS.get(
                        perms.get("contents", perms.get("*", "none")), 0) < 2:
                    fail(f"{wf.name} job {job_id}: inspects draft releases "
                         f"but effective contents permission is not write")

            # Artifact uploads in a release path must be resumable: a
            # rerun that re-uploads the same artifact name fails unless
            # overwrite is set.
            if "upload-artifact" in job["text"]:
                if "overwrite: true" not in job["text"]:
                    fail(f"{wf.name} job {job_id}: upload-artifact without "
                         f"overwrite: true is not resumable")

            # A draft staged with generated release notes reads back with
            # an untagged-* tag_name, and editing its body resets it to a
            # fresh untagged-*. Any job that creates or matches such a
            # draft, or publishes it, must therefore match/bind by more
            # than tag_name alone: matching must also accept the draft
            # name, and the publish call must bind tag_name in the same
            # PATCH that clears draft.
            if "generate_release_notes" in job["text"] or \
                    "generate-notes" in job["text"]:
                if "untagged-" not in job["text"]:
                    fail(f"{wf.name} job {job_id}: stages a draft with "
                         f"generated notes but never matches the untagged-* "
                         f"readback form")
            if "draft=false" in job["text"]:
                if "untagged-" not in job["text"]:
                    fail(f"{wf.name} job {job_id}: publishes a draft without "
                         f"accepting the untagged-* readback form")
                if not re.search(r"tag_name=.*draft=false|draft=false.*tag_name=",
                                 job["text"]):
                    fail(f"{wf.name} job {job_id}: publish PATCH does not "
                         f"bind tag_name in the same call that clears draft")

            uses = job["uses"] or ""
            if not uses.startswith("./.github/workflows/"):
                continue
            callee_name = uses.rsplit("/", 1)[-1]
            callee = workflows.get(callee_name)
            if callee is None:
                fail(f"{wf.name} job {job_id}: calls missing workflow {uses}")
                continue
            if "workflow_call" not in callee.triggers:
                fail(f"{wf.name} job {job_id}: {callee_name} has no "
                     f"workflow_call trigger")
                continue

            # Caller inputs must exist on the callee; required callee
            # inputs without defaults must be supplied.
            declared = callee.triggers["workflow_call"]
            for key in sorted(set(job["with"]) - set(declared)):
                fail(f"{wf.name} job {job_id}: passes undeclared input "
                     f"{key} to {callee_name}")
            for key, spec in declared.items():
                if spec["required"] and not spec["default"] and key not in job["with"]:
                    fail(f"{wf.name} job {job_id}: does not supply required "
                         f"input {key} to {callee_name}")

            # Caller secrets must exist on the callee; required secrets
            # must be supplied (inherit supplies everything).
            if job["secrets"] != "inherit":
                supplied = job["secrets"] or {}
                for key in sorted(set(supplied) - set(callee.secrets_declared)):
                    fail(f"{wf.name} job {job_id}: passes undeclared secret "
                         f"{key} to {callee_name}")
                for key, spec in callee.secrets_declared.items():
                    if spec["required"] and key not in supplied:
                        fail(f"{wf.name} job {job_id}: does not supply "
                             f"required secret {key} to {callee_name}")

            # The caller must grant at least what the called workflow
            # requests, at workflow level and at every job level, or
            # startup validation refuses the call.
            granted = wf.effective_permissions(job)
            if callee.permissions and not covers(granted, callee.permissions):
                fail(f"{wf.name} job {job_id}: caller permissions {granted} "
                     f"do not cover {callee_name} workflow permissions "
                     f"{callee.permissions}")
            for callee_job_id, callee_job in callee.jobs.items():
                requested = callee.effective_permissions(callee_job)
                if requested and not covers(granted, requested):
                    fail(f"{wf.name} job {job_id}: caller permissions "
                         f"{granted} do not cover {callee_name} job "
                         f"{callee_job_id} permissions {requested}")
    return failures


def version_tuple(v):
    return tuple(int(p) for p in v.split("."))


def check_pins(root):
    """Go toolchain pin consistency across go.mod, Dockerfiles, workflows.

    Rules:
    - A Dockerfile golang builder pin must equal the go directive of the
      go.mod beside it (or in its parent): the builder builds that module,
      and GOTOOLCHAIN=local refuses a directive newer than the builder.
    - An explicit setup-go go-version must not be older than any go.mod
      directive in the repo (libraries keep a lower language floor in
      go.mod and pin a newer, patched toolchain in CI on purpose), and
      every explicit pin in the repo must agree.
    - A setup-go go-version-file must point at an existing go.mod; when a
      Dockerfile exists, its builder must equal that file's directive.
    - Every setup-node node-version pin in the repo must agree.
    """
    failures = []
    root = Path(root)

    go_mods = {}
    for path in sorted(root.rglob("go.mod")):
        if "node_modules" in path.parts:
            continue
        m = re.search(r"^go\s+(\d+\.\d+(?:\.\d+)?)\s*$",
                      path.read_text(), re.M)
        if m:
            go_mods[path] = m.group(1)

    docker_pins = {}
    for path in sorted(root.rglob("Dockerfile*")):
        if "node_modules" in path.parts or not path.is_file():
            continue
        for m in re.finditer(r"golang:(\d+\.\d+(?:\.\d+)?)", path.read_text()):
            docker_pins.setdefault(path, []).append(m.group(1))
            sibling = path.parent / "go.mod"
            parent = path.parent.parent / "go.mod"
            module = sibling if sibling in go_mods else parent
            if module in go_mods and m.group(1) != go_mods[module]:
                failures.append(
                    f"{path.relative_to(root)}: golang builder {m.group(1)} "
                    f"!= go directive {go_mods[module]} in "
                    f"{module.relative_to(root)}")

    explicit_go = {}
    node_pins = {}
    wf_dir = root / ".github" / "workflows"
    if wf_dir.is_dir():
        for path in sorted(wf_dir.glob("*.yml")) + sorted(wf_dir.glob("*.yaml")):
            text = path.read_text()
            for m in re.finditer(r"go-version:\s*[\"']?(\d+\.\d+(?:\.\d+)?)",
                                 text):
                explicit_go.setdefault(m.group(1), []).append(path.name)
            for m in re.finditer(r"go-version-file:\s*(\S+)", text):
                target = root / m.group(1)
                if target not in go_mods:
                    failures.append(
                        f"{path.name}: go-version-file {m.group(1)} does not "
                        f"resolve to a go.mod with a go directive")
                else:
                    for dpath, pins in docker_pins.items():
                        for pin in pins:
                            if pin != go_mods[target]:
                                failures.append(
                                    f"{path.name}: go-version-file directive "
                                    f"{go_mods[target]} != Dockerfile builder "
                                    f"{pin} in {dpath.relative_to(root)}")
            for m in re.finditer(r"node-version:\s*[\"']?(\d+\.\d+\.\d+)",
                                 text):
                node_pins.setdefault(m.group(1), []).append(path.name)

    if len(explicit_go) > 1:
        failures.append(f"explicit go-version pins disagree: "
                        f"{ {k: sorted(set(v)) for k, v in explicit_go.items()} }")
    for pin in explicit_go:
        for path, directive in go_mods.items():
            if version_tuple(pin) < version_tuple(directive):
                failures.append(
                    f"explicit go-version {pin} is older than go directive "
                    f"{directive} in {path.relative_to(root)}")
    if len(node_pins) > 1:
        failures.append(f"node-version pins disagree: "
                        f"{ {k: sorted(set(v)) for k, v in node_pins.items()} }")
    return failures


def check_repo(root):
    root = Path(root)
    workflows = {}
    wf_dir = root / ".github" / "workflows"
    if wf_dir.is_dir():
        for path in sorted(wf_dir.glob("*.yml")) + sorted(wf_dir.glob("*.yaml")):
            workflows[path.name] = Workflow(path.name, path.read_text())
    return check_workflows(workflows) + check_pins(root)


# --- self-test fixtures: the pre-fix shapes from the release failures ---

PREFIX_INPUT = {
    "live.yml": """\
name: live
on:
  workflow_dispatch:
    inputs:
      diagnostic_reason:
        type: string
        required: true
  workflow_call:
    inputs:
      enforce:
        type: boolean
        default: false
permissions:
  contents: read
  packages: read
env:
  REASON: ${{ inputs.diagnostic_reason }}
jobs:
  live:
    runs-on: ubuntu-24.04
    steps:
      - run: "true"
""",
    "release.yml": """\
name: release
on:
  push:
    tags: ["v*"]
permissions:
  contents: read
jobs:
  gate:
    permissions:
      contents: read
      packages: read
    uses: ./.github/workflows/live.yml
    with:
      enforce: true
""",
}

FIXED_INPUT = {
    "live.yml": PREFIX_INPUT["live.yml"].replace(
        "  workflow_call:\n    inputs:\n",
        "  workflow_call:\n    inputs:\n      diagnostic_reason:\n"
        "        type: string\n        default: \"\"\n"),
    "release.yml": PREFIX_INPUT["release.yml"],
}

PREFIX_PERMISSIONS = {
    "live.yml": FIXED_INPUT["live.yml"],
    "release.yml": PREFIX_INPUT["release.yml"].replace(
        "      packages: read\n", ""),
}

PREFIX_DRAFT = {
    "release.yml": """\
name: release
on:
  push:
    tags: ["v*"]
permissions:
  contents: read
jobs:
  validate:
    runs-on: ubuntu-24.04
    steps:
      - run: |
          releases=$(gh api "repos/$GH_REPO/releases?per_page=100")
          draft_count=$(printf '%s' "$releases" | jq '[.[] | select(.draft == true)] | length')
  stage:
    runs-on: ubuntu-24.04
    permissions:
      contents: write
    steps:
      - uses: actions/upload-artifact@v7
        with:
          name: assets
          path: dist/*
""",
}

FIXED_DRAFT = {
    "release.yml": PREFIX_DRAFT["release.yml"]
    .replace("  validate:\n    runs-on:",
             "  validate:\n    permissions:\n      contents: write\n    runs-on:")
    .replace("          path: dist/*\n",
             "          path: dist/*\n          overwrite: true\n"),
}


PREFIX_PUBLISH = {
    "release.yml": """\
name: release
on:
  push:
    tags: ["v*"]
permissions:
  contents: read
jobs:
  stage:
    runs-on: ubuntu-24.04
    permissions:
      contents: write
    steps:
      - run: |
          gh api --method POST "repos/$GH_REPO/releases" -f tag_name="$TAG" -F draft=true -F generate_release_notes=true
  publish:
    runs-on: ubuntu-24.04
    permissions:
      contents: write
    steps:
      - run: |
          test "$(gh api "repos/$GH_REPO/releases/$ID" --jq .tag_name)" = "$TAG"
          gh api --method PATCH "repos/$GH_REPO/releases/$ID" -F draft=false
""",
}

FIXED_PUBLISH = {
    "release.yml": PREFIX_PUBLISH["release.yml"]
    .replace('gh api --method POST',
             '# match an existing untagged-* draft by name before creating\n'
             '          gh api --method POST')
    .replace('test "$(gh api "repos/$GH_REPO/releases/$ID" --jq .tag_name)" = "$TAG"',
             'case "$(gh api "repos/$GH_REPO/releases/$ID" --jq .tag_name)" in "$TAG"|untagged-*) ;; *) exit 1;; esac')
    .replace('-F draft=false', '-f tag_name="$TAG" -F draft=false'),
}


def self_test():
    cases = [
        ("pre-fix undeclared workflow_call input", PREFIX_INPUT, True),
        ("fixed declared workflow_call input", FIXED_INPUT, False),
        ("pre-fix caller permission escalation", PREFIX_PERMISSIONS, True),
        ("pre-fix draft read with read token + non-resumable upload",
         PREFIX_DRAFT, True),
        ("fixed draft read with write token + overwrite upload",
         FIXED_DRAFT, False),
        ("pre-fix publish tag check", PREFIX_PUBLISH, True),
        ("fixed publish tag binding", FIXED_PUBLISH, False),
    ]
    failures = []
    for label, files, expect_failure in cases:
        workflows = {name: Workflow(name, text) for name, text in files.items()}
        got = check_workflows(workflows)
        if expect_failure and not got:
            failures.append(f"self-test {label}: expected failure, got none")
        if not expect_failure and got:
            failures.append(f"self-test {label}: expected pass, got {got}")

    # Pin fixtures are exercised against temporary trees.
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "go.mod").write_text("module example\n\ngo 1.27.5\n")
        (root / "Dockerfile").write_text(
            "FROM golang:1.27.4-alpine AS builder\n")
        if not check_pins(root):
            failures.append("self-test pin drift: expected failure, got none")
        (root / "Dockerfile").write_text(
            "FROM golang:1.27.5-alpine AS builder\n")
        if check_pins(root):
            failures.append(f"self-test pin fixed: {check_pins(root)}")
        # Library shape: lower language floor, newer explicit CI pin.
        (root / "Dockerfile").unlink()
        (root / "go.mod").write_text("module example\n\ngo 1.26.9\n")
        wf = root / ".github" / "workflows"
        wf.mkdir(parents=True)
        (wf / "ci.yml").write_text(
            "name: ci\non:\n  push:\njobs:\n  go:\n    runs-on: ubuntu-24.04\n"
            "    steps:\n      - uses: actions/setup-go@v7\n        with:\n"
            "          go-version: 1.27.5\n")
        if check_pins(root):
            failures.append(f"self-test library pin shape: {check_pins(root)}")
    return failures


def main(argv):
    if "--self-test" in argv:
        failures = self_test()
        label = "check-workflow-wiring self-test"
    else:
        root = argv[1] if len(argv) > 1 else "."
        failures = check_repo(root)
        label = "check-workflow-wiring"
    if failures:
        for failure in failures:
            print(f"{label}: {failure}", file=sys.stderr)
        return 1
    print(f"{label}: ok")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
