"""Surface forms.

Two rules keep the benchmark honest:

1. Every relation has several document phrasings, so a lexical retriever cannot
   match on a single fixed pattern.
2. Question phrasings deliberately avoid the document vocabulary (a document says
   "is part of the X team", the question asks "which team does ... belong to"), so
   word overlap alone does not solve the task.
"""

from __future__ import annotations

# relation -> (head type, tail type, functional?)
RELATIONS: dict[str, tuple[str, str, bool]] = {
    "member_of": ("person", "team", True),
    "reports_to": ("person", "person", True),
    "works_on": ("person", "project", False),
    "based_in": ("team", "city", True),
    "owns": ("team", "project", False),
    "uses": ("project", "technology", False),
    "depends_on": ("project", "project", False),
    "serves": ("project", "customer", False),
    "affected": ("incident", "project", True),
    "root_cause": ("incident", "technology", True),
}

# Document phrasings. {h} is the head, {t} the tail.
DOC_TEMPLATES: dict[str, list[str]] = {
    "member_of": [
        "{h} is part of the {t} team.",
        "The {t} group counts {h} among its staff.",
        "{h} sits with {t}.",
        "Personnel records place {h} inside {t}.",
    ],
    "reports_to": [
        "{h} has {t} as a line manager.",
        "{t} signs off the work of {h}.",
        "The manager of {h} is {t}.",
        "{h} escalates to {t}.",
    ],
    "works_on": [
        "{h} is assigned to {t}.",
        "{t} has {h} on its roster.",
        "{h} spends most working hours on {t}.",
        "Staffing for {t} includes {h}.",
    ],
    "based_in": [
        "The {h} team operates out of {t}.",
        "{h} has its desks in {t}.",
        "{t} hosts the {h} group.",
        "The home office of {h} is {t}.",
    ],
    "owns": [
        "The {h} team holds responsibility for {t}.",
        "{t} sits in the portfolio of {h}.",
        "Ownership of {t} rests with {h}.",
        "{h} is accountable for {t}.",
    ],
    "uses": [
        "{h} is built on {t}.",
        "The stack behind {h} includes {t}.",
        "{h} runs on top of {t}.",
        "Engineers chose {t} when building {h}.",
    ],
    "depends_on": [
        "{h} cannot start without {t}.",
        "A hard dependency links {h} to {t}.",
        "{h} waits on output from {t}.",
        "The upstream component of {h} is {t}.",
    ],
    "serves": [
        "{h} delivers to {t}.",
        "The account behind {h} is {t}.",
        "{t} receives the output of {h}.",
        "{h} was commissioned for {t}.",
    ],
    "affected": [
        "{h} knocked out {t}.",
        "The outage {h} degraded {t}.",
        "{t} went down during {h}.",
        "Service loss from {h} reached {t}.",
    ],
    "root_cause": [
        "The post-mortem for {h} blames {t}.",
        "{h} traces back to {t}.",
        "Engineers found {t} at the bottom of {h}.",
        "The trigger of {h} was {t}.",
    ],
}

# Question phrasings, by question type.
Q_SINGLE: dict[str, list[str]] = {
    "member_of": ["Which team does {h} belong to?", "Name the team {h} works within."],
    "reports_to": ["Who supervises {h}?", "To whom does {h} answer?"],
    "based_in": ["In which city does the {h} team sit?", "Where is the {h} team located?"],
    "affected": ["Which project suffered during {h}?", "What was disrupted by {h}?"],
    "root_cause": ["What lay behind {h}?", "Which technology was responsible for {h}?"],
    "owns": ["Which projects are under the {h} team?", "What does the {h} team look after?"],
    "uses": ["Which technologies power {h}?", "What is {h} made with?"],
    "serves": ["Which customers does {h} deliver for?", "Who are the clients of {h}?"],
}

Q_TWO_HOP: dict[str, list[str]] = {
    # person -> team -> city
    "person_team_city": [
        "In which city does the team of {h} sit?",
        "Where is the group that {h} belongs to located?",
    ],
    # person -> project -> technology
    "person_project_tech": [
        "Which technologies power the project {h} is assigned to?",
        "What is the project of {h} made with?",
    ],
    # incident -> project -> team(owner)
    "incident_project_team": [
        "Which team looks after the project disrupted by {h}?",
        "Who is accountable for what {h} knocked out?",
    ],
    # person -> team -> project(owned)
    "person_team_projects": [
        "Which projects sit under the team of {h}?",
        "What does the group of {h} look after?",
    ],
}

Q_THREE_HOP: dict[str, list[str]] = {
    # person -> project -> depends_on project -> technology
    "person_project_dep_tech": [
        "Which technologies power the upstream project that the project of {h} waits on?",
        "What is the component feeding the project of {h} built with?",
    ],
    # person -> team -> project -> customer
    "person_team_project_customer": [
        "Which customers are served by the projects under the team of {h}?",
        "Who receives the output of the portfolio of the group {h} belongs to?",
    ],
    # incident -> project -> team -> city
    "incident_project_team_city": [
        "In which city does the team accountable for the project hit by {h} sit?",
        "Where is the group responsible for what {h} disrupted located?",
    ],
}

Q_SET_LIST: dict[str, list[str]] = {
    "project_people": ["Who is assigned to {h}?", "Name everyone working on {h}."],
    "team_people": ["Who belongs to the {h} team?", "List the staff inside {h}."],
}

Q_COUNT: dict[str, list[str]] = {
    "tech_projects": [
        "How many projects are built on {h}?",
        "Count the projects whose stack includes {h}.",
    ],
    "city_teams": [
        "How many teams sit in {h}?",
        "Count the groups whose home office is {h}.",
    ],
}

Q_COMPARISON: dict[str, list[str]] = {
    "shared_tech": [
        "Do {h} and {t} have any technology in common?",
        "Is there a shared part of the stack between {h} and {t}?",
    ],
    "same_team": [
        "Do {h} and {t} belong to the same team?",
        "Are {h} and {t} in one group?",
    ],
}

Q_NEGATION: dict[str, list[str]] = {
    "teams_not_in_city": [
        "Which teams do not sit in {h}?",
        "Name the groups whose home office is anywhere but {h}.",
    ],
    "projects_without_tech": [
        "Which projects are not built on {h}?",
        "Name the projects whose stack leaves out {h}.",
    ],
}

# Filler sentences: mention entities without stating any target relation.
FILLER_TEMPLATES: list[str] = [
    "The weekly review for {a} ran long again.",
    "A short note from the {a} stand-up was circulated.",
    "Travel budget questions were raised about {a}.",
    "{a} appeared on the agenda but was not discussed.",
    "Documentation for {a} is still being drafted.",
    "The retrospective mentioned {a} in passing.",
    "Hiring plans touching {a} are on hold until the next quarter.",
    "An onboarding guide referencing {a} was updated.",
    "Procurement raised a question about {a}.",
    "A calendar invite went out for the {a} sync.",
    "Nothing was decided regarding {a} this week.",
    "Slides covering {a} were shared after the meeting.",
]

DOC_TITLES: list[str] = [
    "Team handbook entry",
    "Project register",
    "Operations note",
    "Internal wiki page",
    "Quarterly summary",
    "Staffing record",
    "Engineering log",
    "Service review",
    "Planning memo",
    "Directory extract",
]
