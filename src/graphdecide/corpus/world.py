"""Builds a world: entities, and the gold facts that hold between them.

The world is the ground truth. Documents (render.py) and questions (questions.py)
are both derived from it, so every question has provably correct evidence.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from graphdecide.config import WorldConfig
from graphdecide.corpus import names as N
from graphdecide.schema import Triple


@dataclass
class World:
    entities: dict[str, str] = field(default_factory=dict)  # name -> type
    by_type: dict[str, list[str]] = field(default_factory=dict)
    facts: list[Triple] = field(default_factory=list)
    aliases: dict[str, str] = field(default_factory=dict)  # alias -> canonical
    # Entities that exist only to confuse string matching; they carry no gold facts.
    distractors: set[str] = field(default_factory=set)

    # ------------------------------------------------------------ lookups
    def tails(self, head: str, rel: str) -> list[str]:
        return [f.tail for f in self.facts if f.head == head and f.rel == rel]

    def heads(self, rel: str, tail: str) -> list[str]:
        return [f.head for f in self.facts if f.rel == rel and f.tail == tail]

    def one_tail(self, head: str, rel: str) -> str | None:
        got = self.tails(head, rel)
        return got[0] if len(got) == 1 else None


def _unique(pool: list[str], count: int, rng: random.Random, prefix: str = "") -> list[str]:
    """Take `count` distinct names from a pool, extending with suffixes if short."""
    picks = list(pool)
    rng.shuffle(picks)
    out = picks[:count]
    i = 2
    while len(out) < count:
        extra = [f"{p} {_roman(i)}" for p in picks]
        out.extend(extra[: count - len(out)])
        i += 1
    return [f"{prefix}{name}" if prefix else name for name in out[:count]]


def _roman(i: int) -> str:
    return {2: "II", 3: "III", 4: "IV", 5: "V", 6: "VI", 7: "VII"}.get(i, str(i))


def build_world(cfg: WorldConfig) -> World:
    rng = random.Random(cfg.seed)
    w = World()

    people = []
    seen: set[str] = set()
    while len(people) < cfg.n_people:
        name = f"{rng.choice(N.FIRST_NAMES)} {rng.choice(N.LAST_NAMES)}"
        if name not in seen:
            seen.add(name)
            people.append(name)
    teams = _unique(N.TEAM_WORDS, cfg.n_teams, rng)
    projects = [f"Project {p}" for p in _unique(N.PROJECT_WORDS, cfg.n_projects, rng)]
    techs = _unique(N.TECHNOLOGIES, cfg.n_technologies, rng)
    customers = _unique(N.CUSTOMERS, cfg.n_customers, rng)
    cities = _unique(N.CITIES, cfg.n_cities, rng)
    incidents = _unique(N.INCIDENT_WORDS, cfg.n_incidents, rng)

    for group, kind in (
        (people, "person"),
        (teams, "team"),
        (projects, "project"),
        (techs, "technology"),
        (customers, "customer"),
        (cities, "city"),
        (incidents, "incident"),
    ):
        w.by_type[kind] = list(group)
        for name in group:
            w.entities[name] = kind
            w.aliases[name.lower()] = name

    # Short aliases, e.g. "Pathfinder" for "Project Pathfinder".
    for p in projects:
        short = p.replace("Project ", "")
        w.aliases.setdefault(short.lower(), p)

    add = w.facts.append

    # --- people -> teams (functional) ----------------------------------
    for person in people:
        add(Triple(person, "member_of", rng.choice(teams)))

    # --- managers: one per team, everyone else reports to them ---------
    for team in teams:
        members = [p for p in people if w.one_tail(p, "member_of") == team]
        if len(members) < 2:
            continue
        lead = members[0]
        for person in members[1:]:
            add(Triple(person, "reports_to", lead))

    # --- teams -> city (functional), teams own projects ----------------
    for team in teams:
        add(Triple(team, "based_in", rng.choice(cities)))
    for i, project in enumerate(projects):
        add(Triple(teams[i % len(teams)], "owns", project))

    # --- people -> projects --------------------------------------------
    # Half the people work on exactly one project, which keeps two-hop and
    # three-hop questions single-answer; the rest work on two.
    for idx, person in enumerate(people):
        team = w.one_tail(person, "member_of")
        owned = w.tails(team, "owns") if team else []
        pool = owned or projects
        n = 1 if idx % 2 == 0 else 2
        for project in rng.sample(pool, k=min(n, len(pool))):
            add(Triple(person, "works_on", project))

    # --- projects -> technologies, dependencies, customers -------------
    for project in projects:
        for tech in rng.sample(techs, k=rng.randint(1, 3)):
            add(Triple(project, "uses", tech))
    for project in projects:
        if rng.random() < 0.55:
            other = rng.choice([p for p in projects if p != project])
            add(Triple(project, "depends_on", other))
    for project in projects:
        if rng.random() < 0.6:
            for customer in rng.sample(customers, k=rng.randint(1, 2)):
                add(Triple(project, "serves", customer))

    # --- incidents ------------------------------------------------------
    for incident in incidents:
        add(Triple(incident, "affected", rng.choice(projects)))
        add(Triple(incident, "root_cause", rng.choice(techs)))

    # --- lexical distractors -------------------------------------------
    # Near-miss names that look like real entities but hold no facts, so a
    # retriever cannot succeed by surface similarity alone.
    n_distract = int(len(projects) * cfg.distractor_rate)
    for project in rng.sample(projects, k=min(n_distract, len(projects))):
        fake = f"{project} Core"
        w.entities[fake] = "project"
        w.aliases[fake.lower()] = fake
        w.distractors.add(fake)
        w.by_type.setdefault("project", []).append(fake)
    n_team_distract = max(1, int(len(teams) * cfg.distractor_rate))
    for team in rng.sample(teams, k=min(n_team_distract, len(teams))):
        fake = f"{team} Support"
        w.entities[fake] = "team"
        w.aliases[fake.lower()] = fake
        w.distractors.add(fake)
        w.by_type.setdefault("team", []).append(fake)

    # Deduplicate facts while preserving order.
    seen_keys: set[tuple[str, str, str]] = set()
    unique_facts = []
    for f in w.facts:
        if f.key() not in seen_keys:
            seen_keys.add(f.key())
            unique_facts.append(f)
    w.facts = unique_facts
    return w
