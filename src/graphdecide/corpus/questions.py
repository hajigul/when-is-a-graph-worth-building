"""Generates questions whose evidence is known exactly.

Every question records the gold answer, the gold facts and the chunks that state
them. That lets the benchmark separate two things most RAG evaluations conflate:
whether the retriever found the evidence, and whether the reader used it.
"""

from __future__ import annotations

import random

from graphdecide.corpus import templates as T
from graphdecide.corpus.world import World
from graphdecide.schema import Question, Triple


class _QBuilder:
    def __init__(self, world: World, facts: list[Triple], seed: int):
        self.w = world
        self.rng = random.Random(seed + 104729)
        self.facts = facts
        self.where: dict[tuple[str, str, str], str] = {
            f.key(): f.chunk_id for f in facts if f.chunk_id
        }
        self._n = 0

    # ----------------------------------------------------------- helpers
    def chunks_for(self, triples: list[Triple]) -> list[str]:
        out: list[str] = []
        for t in triples:
            cid = self.where.get(t.key())
            if cid and cid not in out:
                out.append(cid)
        return out

    def fact(self, head: str, rel: str, tail: str) -> Triple:
        return Triple(head, rel, tail, self.where.get((head, rel, tail)))

    def facts_for(self, head: str, rel: str) -> list[Triple]:
        return [self.fact(head, rel, t) for t in self.w.tails(head, rel)]

    def inverse(self, rel: str, tail: str) -> list[Triple]:
        return [self.fact(h, rel, tail) for h in self.w.heads(rel, tail)]

    def make(
        self,
        qtype: str,
        text: str,
        answers: list[str],
        kind: str,
        triples: list[Triple],
        hops: int,
        seeds: list[str],
    ) -> Question | None:
        gold_chunks = self.chunks_for(triples)
        if not gold_chunks or not answers:
            return None
        self._n += 1
        return Question(
            id=f"q{self._n:05d}",
            qtype=qtype,
            text=text,
            answers=answers,
            answer_kind=kind,
            gold_chunks=gold_chunks,
            gold_triples=triples,
            hops=hops,
            seed_entities=seeds,
        )

    def pick(self, options: list[str]) -> str:
        return self.rng.choice(options)

    def solo_project_people(self) -> list[str]:
        """People assigned to exactly one project, so chains stay single-answer."""
        return [p for p in self.w.by_type.get("person", []) if len(self.w.tails(p, "works_on")) == 1]


def generate_questions(
    world: World, facts: list[Triple], seed: int, per_type: int = 12
) -> list[Question]:
    b = _QBuilder(world, facts, seed)
    out: list[Question] = []
    rng = b.rng

    people = world.by_type.get("person", [])
    teams = [t for t in world.by_type.get("team", []) if t not in world.distractors]
    projects = [p for p in world.by_type.get("project", []) if p not in world.distractors]
    techs = world.by_type.get("technology", [])
    cities = world.by_type.get("city", [])
    incidents = world.by_type.get("incident", [])
    solo = b.solo_project_people()

    # ------------------------------------------------------- single hop
    singles: list[Question] = []
    for person in rng.sample(people, k=min(per_type, len(people))):
        team = world.one_tail(person, "member_of")
        if not team:
            continue
        q = b.make(
            "single_hop",
            b.pick(T.Q_SINGLE["member_of"]).format(h=person),
            [team],
            "span",
            [b.fact(person, "member_of", team)],
            1,
            [person],
        )
        if q:
            singles.append(q)
    for incident in rng.sample(incidents, k=min(per_type // 2, len(incidents))):
        tech = world.one_tail(incident, "root_cause")
        if not tech:
            continue
        q = b.make(
            "single_hop",
            b.pick(T.Q_SINGLE["root_cause"]).format(h=incident),
            [tech],
            "span",
            [b.fact(incident, "root_cause", tech)],
            1,
            [incident],
        )
        if q:
            singles.append(q)
    out += singles[:per_type]

    # ---------------------------------------------------------- two hop
    two: list[Question] = []
    for person in rng.sample(people, k=min(per_type * 2, len(people))):
        team = world.one_tail(person, "member_of")
        city = world.one_tail(team, "based_in") if team else None
        if not (team and city):
            continue
        q = b.make(
            "two_hop",
            b.pick(T.Q_TWO_HOP["person_team_city"]).format(h=person),
            [city],
            "span",
            [b.fact(person, "member_of", team), b.fact(team, "based_in", city)],
            2,
            [person],
        )
        if q:
            two.append(q)
    for person in rng.sample(solo, k=min(per_type, len(solo))) if solo else []:
        project = world.tails(person, "works_on")[0]
        techs_used = world.tails(project, "uses")
        if not techs_used:
            continue
        triples = [b.fact(person, "works_on", project)] + b.facts_for(project, "uses")
        q = b.make(
            "two_hop",
            b.pick(T.Q_TWO_HOP["person_project_tech"]).format(h=person),
            sorted(techs_used),
            "set",
            triples,
            2,
            [person],
        )
        if q:
            two.append(q)
    for incident in rng.sample(incidents, k=min(per_type, len(incidents))):
        project = world.one_tail(incident, "affected")
        owners = world.heads("owns", project) if project else []
        if not project or len(owners) != 1:
            continue
        q = b.make(
            "two_hop",
            b.pick(T.Q_TWO_HOP["incident_project_team"]).format(h=incident),
            [owners[0]],
            "span",
            [b.fact(incident, "affected", project), b.fact(owners[0], "owns", project)],
            2,
            [incident],
        )
        if q:
            two.append(q)
    rng.shuffle(two)
    out += two[:per_type]

    # -------------------------------------------------------- three hop
    three: list[Question] = []
    for person in rng.sample(solo, k=min(per_type * 3, len(solo))) if solo else []:
        project = world.tails(person, "works_on")[0]
        upstream = world.tails(project, "depends_on")
        if len(upstream) != 1:
            continue
        up = upstream[0]
        up_techs = world.tails(up, "uses")
        if not up_techs:
            continue
        triples = (
            [b.fact(person, "works_on", project), b.fact(project, "depends_on", up)]
            + b.facts_for(up, "uses")
        )
        q = b.make(
            "three_hop",
            b.pick(T.Q_THREE_HOP["person_project_dep_tech"]).format(h=person),
            sorted(up_techs),
            "set",
            triples,
            3,
            [person],
        )
        if q:
            three.append(q)
    for incident in rng.sample(incidents, k=min(per_type, len(incidents))):
        project = world.one_tail(incident, "affected")
        owners = world.heads("owns", project) if project else []
        if not project or len(owners) != 1:
            continue
        city = world.one_tail(owners[0], "based_in")
        if not city:
            continue
        triples = [
            b.fact(incident, "affected", project),
            b.fact(owners[0], "owns", project),
            b.fact(owners[0], "based_in", city),
        ]
        q = b.make(
            "three_hop",
            b.pick(T.Q_THREE_HOP["incident_project_team_city"]).format(h=incident),
            [city],
            "span",
            triples,
            3,
            [incident],
        )
        if q:
            three.append(q)
    rng.shuffle(three)
    out += three[:per_type]

    # ---------------------------------------------------------- set list
    sets_: list[Question] = []
    for project in rng.sample(projects, k=min(per_type * 2, len(projects))):
        workers = world.heads("works_on", project)
        if not 2 <= len(workers) <= 6:
            continue
        q = b.make(
            "set_list",
            b.pick(T.Q_SET_LIST["project_people"]).format(h=project),
            sorted(workers),
            "set",
            b.inverse("works_on", project),
            1,
            [project],
        )
        if q:
            sets_.append(q)
    for team in rng.sample(teams, k=min(per_type, len(teams))):
        members = world.heads("member_of", team)
        if not 2 <= len(members) <= 8:
            continue
        q = b.make(
            "set_list",
            b.pick(T.Q_SET_LIST["team_people"]).format(h=team),
            sorted(members),
            "set",
            b.inverse("member_of", team),
            1,
            [team],
        )
        if q:
            sets_.append(q)
    rng.shuffle(sets_)
    out += sets_[:per_type]

    # -------------------------------------------------- aggregation count
    counts: list[Question] = []
    for tech in rng.sample(techs, k=min(per_type * 2, len(techs))):
        users = world.heads("uses", tech)
        if not users:
            continue
        q = b.make(
            "aggregation_count",
            b.pick(T.Q_COUNT["tech_projects"]).format(h=tech),
            [str(len(users))],
            "count",
            b.inverse("uses", tech),
            1,
            [tech],
        )
        if q:
            counts.append(q)
    for city in rng.sample(cities, k=min(per_type, len(cities))):
        hosted = world.heads("based_in", city)
        if not hosted:
            continue
        q = b.make(
            "aggregation_count",
            b.pick(T.Q_COUNT["city_teams"]).format(h=city),
            [str(len(hosted))],
            "count",
            b.inverse("based_in", city),
            1,
            [city],
        )
        if q:
            counts.append(q)
    rng.shuffle(counts)
    out += counts[:per_type]

    # ---------------------------------------------------------- comparison
    comps: list[Question] = []
    for _ in range(per_type * 4):
        if len(projects) < 2:
            break
        a, c = rng.sample(projects, k=2)
        ta, tc = set(world.tails(a, "uses")), set(world.tails(c, "uses"))
        if not ta or not tc:
            continue
        answer = "yes" if ta & tc else "no"
        q = b.make(
            "comparison",
            b.pick(T.Q_COMPARISON["shared_tech"]).format(h=a, t=c),
            [answer],
            "bool",
            b.facts_for(a, "uses") + b.facts_for(c, "uses"),
            2,
            [a, c],
        )
        if q:
            comps.append(q)
    for _ in range(per_type * 2):
        if len(people) < 2:
            break
        a, c = rng.sample(people, k=2)
        ta, tc = world.one_tail(a, "member_of"), world.one_tail(c, "member_of")
        if not (ta and tc):
            continue
        q = b.make(
            "comparison",
            b.pick(T.Q_COMPARISON["same_team"]).format(h=a, t=c),
            ["yes" if ta == tc else "no"],
            "bool",
            [b.fact(a, "member_of", ta), b.fact(c, "member_of", tc)],
            2,
            [a, c],
        )
        if q:
            comps.append(q)
    # Keep a mix of yes and no, so a constant guess scores near chance.
    yes = [q for q in comps if q.answers == ["yes"]]
    no = [q for q in comps if q.answers == ["no"]]
    half = per_type // 2
    balanced = yes[:half] + no[: per_type - half]
    rng.shuffle(balanced)
    out += balanced

    # ------------------------------------------------------------ negation
    negs: list[Question] = []
    for city in rng.sample(cities, k=min(per_type, len(cities))):
        absent = sorted(t for t in teams if world.one_tail(t, "based_in") != city)
        if not absent or len(absent) > 12:
            continue
        triples = [
            b.fact(t, "based_in", world.one_tail(t, "based_in"))
            for t in teams
            if world.one_tail(t, "based_in")
        ]
        q = b.make(
            "negation",
            b.pick(T.Q_NEGATION["teams_not_in_city"]).format(h=city),
            absent,
            "set",
            triples,
            1,
            [city],
        )
        if q:
            negs.append(q)
    out += negs[: max(2, per_type // 2)]

    return out
