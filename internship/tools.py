"""The agent's tools.

Each tool has:
- a JSON schema (sent to the LLM so it knows how to call it),
- an EFFECT class:
    "read"    -> only reads data (safe)
    "compute" -> computes something, changes nothing that lasts (safe)
    "write"   -> changes the outside world (sending an application is irreversible -> needs user confirmation)
- a Python function that does the work.

The JSON schema validator below is written by hand (no library).
"""
import json
import re

from internship import config, llm, prompts, state
from internship.state import RuleError, fold

READ, COMPUTE, WRITE = "read", "compute", "write"


# --------------------------------------------------------------------------- validation
def validate_args(args, schema):
    """Check tool arguments against a (small subset of) JSON schema.
    Returns cleaned arguments or raises ValueError with a clear message.
    - unknown arguments are rejected
    - empty optional values ("", null) are dropped
    - numeric strings like "5" are accepted for integers
    - string enums accept the aliases listed in the schema (e.g. "alternance" -> "apprenticeship")
    """
    if not isinstance(args, dict):
        raise ValueError("Arguments must be a JSON object.")
    props = schema.get("properties", {})
    unknown = set(args) - set(props)
    if unknown:
        raise ValueError(f"Unknown argument(s): {', '.join(sorted(unknown))}. Allowed: {', '.join(props)}.")
    clean = {}
    for key, spec in props.items():
        value = args.get(key)
        required = key in schema.get("required", [])
        if value in (None, ""):
            if required:
                raise ValueError(f"Missing required argument '{key}'.")
            continue
        kind = spec["type"]
        if kind == "integer":
            if isinstance(value, str) and re.fullmatch(r"[+-]?\d+", value.strip()):
                value = int(value)
            if isinstance(value, float) and value.is_integer():
                value = int(value)
            if not isinstance(value, int) or isinstance(value, bool):
                raise ValueError(f"Argument '{key}' must be an integer, got {value!r}.")
            if "minimum" in spec and value < spec["minimum"]:
                raise ValueError(f"Argument '{key}' must be >= {spec['minimum']}.")
            if "maximum" in spec and value > spec["maximum"]:
                raise ValueError(f"Argument '{key}' must be <= {spec['maximum']}.")
        elif kind == "string":
            if not isinstance(value, str):
                raise ValueError(f"Argument '{key}' must be a string, got {value!r}.")
            if "enum" in spec:
                value = spec.get("aliases", {}).get(fold(value), fold(value))
                if value not in spec["enum"]:
                    raise ValueError(f"Argument '{key}' must be one of {spec['enum']}, got '{args.get(key)}'.")
        clean[key] = value
    return clean


# --------------------------------------------------------------------------- context
class ToolContext:
    """Everything the tools need for one conversation."""

    def __init__(self, store, retriever, memory=None, top_k=None):
        self.store = store  # ApplicationStore
        self.retriever = retriever
        self.memory = memory or {}  # long-term memory (level 3 only)
        self.top_k = top_k or config.TOP_K
        self.sources = {}  # "S1" -> Chunk, shared by every search of the conversation
        self.searches = []  # list of (query, [chunk ids]) for retrieval metrics
        self.drafts = {}  # offer_id -> cover letter drafted in this conversation
        self.inner_llm_calls = []  # LLM calls made inside a tool (cover letters), for the trace


# --------------------------------------------------------------------------- tool functions
def search_guides(ctx, query):
    results = ctx.retriever.search(query, ctx.top_k)
    ctx.searches.append((query, [c.id for c, _ in results]))
    lines = []
    for chunk, _ in results:
        label = f"S{len(ctx.sources) + 1}"
        ctx.sources[label] = chunk
        lines.append(f"[{label}] ({chunk.label})\n{chunk.text}")
    return "\n\n".join(lines) + "\n\n" + prompts.SEARCH_REMINDER


# words that mean the same field in the offers (French / English)
SYNONYMS = {
    "donnees": "data", "donnee": "data", "datascience": "data", "scientist": "data", "analyst": "data",
    "analyse": "data", "ia": "data", "cybersecurite": "cybersecurity", "cyber": "cybersecurity",
    "securite": "cybersecurity", "rh": "hr", "recrutement": "hr", "ressources": "hr", "gestion": "finance",
    "logiciel": "software", "developpeur": "software", "developpement": "software", "produit": "product",
    "conseil": "consulting", "consultant": "consulting",
}
IGNORED = {"stage", "stages", "stagiaire", "offre", "offres", "alternance", "apprentissage", "en", "de", "des",
           "du", "la", "le", "les", "a", "et", "un", "une", "pour", "dans", "internship", "job", "in", "the"}


def search_offers(ctx, keywords="", city="", contract=""):
    applied = {a["offer_id"] for a in ctx.store.load()}
    words = [w for w in re.findall(r"[a-z0-9]+", fold(keywords)) if w not in IGNORED]
    results = []
    for offer in state.load_offers():
        if city and fold(city) not in fold(offer["city"]):
            continue
        if contract and offer["contract"] != contract:
            continue
        text = fold(" ".join([offer["title"], offer["domain"], offer["description"], *offer["required_skills"]]))
        score = sum(1 for w in words if w in text or SYNONYMS.get(w, "#") in text)
        if words and score == 0:
            continue
        results.append((score, offer))
    results.sort(key=lambda r: (-r[0], -r[1]["monthly_pay_eur"]))
    found = [{
        "id": o["id"], "title": o["title"], "company": o["company"], "city": o["city"], "contract": o["contract"],
        "duration_months": o["duration_months"], "monthly_pay_eur": o["monthly_pay_eur"], "deadline": o["deadline"],
        "deadline_passed": o["deadline"] < config.TODAY, "already_applied": o["id"] in applied,
    } for _, o in results[:8]]
    return json.dumps({"count": len(results), "offers": found}, ensure_ascii=False)


def get_offer(ctx, offer_id):
    return json.dumps(state.get_offer(offer_id), ensure_ascii=False)


def get_profile(ctx):
    return json.dumps(state.load_profile(), ensure_ascii=False)


def list_applications(ctx):
    apps = [{k: a[k] for k in ("offer_id", "company", "title", "sent_on", "status")} for a in ctx.store.load()]
    return json.dumps(apps, ensure_ascii=False)


def compare_profile_to_offer(ctx, offer_id):
    offer, profile = state.get_offer(offer_id), state.load_profile()
    result = state.skill_match(offer, profile)
    result.update({
        "offer_id": offer["id"],
        "score_percent": round(100 * result["score"]),
        "eligibility_problems": state.eligibility_problems(offer, profile),
        "already_applied": any(a["offer_id"] == offer["id"] for a in ctx.store.load()),
    })
    return json.dumps(result, ensure_ascii=False)


def draft_cover_letter(ctx, offer_id):
    offer, profile = state.get_offer(offer_id), state.load_profile()
    out = llm.chat(
        [{"role": "system", "content": prompts.LETTER_SYSTEM},
         {"role": "user", "content": prompts.LETTER_USER.format(
             offer=json.dumps(offer, ensure_ascii=False), profile=json.dumps(profile, ensure_ascii=False),
             memory=json.dumps(ctx.memory, ensure_ascii=False) if ctx.memory else "(none)")}],
        temperature=0.3, max_tokens=500,
    )
    ctx.inner_llm_calls.append({"purpose": "cover_letter", "prompt_tokens": out["prompt_tokens"],
                                "completion_tokens": out["completion_tokens"], "latency_s": out["latency_s"],
                                "output": out["content"][:200]})
    # The subject line and the signature are added by code, so they are always correct.
    signature = ctx.memory.get("letter_signature") or profile["name"]
    letter = (f"Objet : candidature au poste « {offer['title']} » chez {offer['company']} ({offer['id']})\n\n"
              f"{out['content'].strip()}\n\n{signature}")
    ctx.drafts[offer["id"]] = letter
    return f"Draft kept for {offer['id']} (send it with send_application):\n\n{letter}"


def resolve_letter(ctx, args):
    """send_application can be called without the letter: the draft of this conversation is used."""
    letter = (args.get("cover_letter") or "").strip()
    draft = ctx.drafts.get(str(args["offer_id"]).strip().upper())
    if draft and len(letter) < config.MIN_LETTER_CHARS:
        letter = draft
    return {**args, "offer_id": str(args["offer_id"]).strip().upper(), "cover_letter": letter}


def send_application(ctx, offer_id, cover_letter=""):
    application = ctx.store.send_application(offer_id, cover_letter)
    return json.dumps({"status": "sent", "offer_id": application["offer_id"], "company": application["company"],
                       "sent_on": application["sent_on"]}, ensure_ascii=False)


# --------------------------------------------------------------------------- registry
TOOLS = {
    "search_guides": {
        "effect": READ,
        "function": search_guides,
        "description": ("Search the official guides (French rules on internships and work-study contracts from "
                        "service-public.fr, and job descriptions from France Travail). Returns numbered sources [S1]..."),
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "What to look for, in French."}},
            "required": ["query"],
        },
    },
    "search_offers": {
        "effect": READ,
        "function": search_offers,
        "description": "Search internship and work-study offers. All filters are optional.",
        "parameters": {
            "type": "object",
            "properties": {
                "keywords": {"type": "string", "description": "Field or job, e.g. 'data', 'cybersécurité'."},
                "city": {"type": "string", "description": "City, e.g. 'Lyon'."},
                "contract": {"type": "string", "enum": ["internship", "apprenticeship"],
                             "aliases": {"stage": "internship", "alternance": "apprenticeship",
                                         "apprentissage": "apprenticeship"},
                             "description": "internship = stage, apprenticeship = alternance."},
            },
            "required": [],
        },
    },
    "get_offer": {
        "effect": READ,
        "function": get_offer,
        "description": "Read the full details of one offer.",
        "parameters": {"type": "object", "properties": {"offer_id": {"type": "string", "description": "An id returned by search_offers."}},
                       "required": ["offer_id"]},
    },
    "get_profile": {
        "effect": READ,
        "function": get_profile,
        "description": "Read the student's profile (CV): education, skills, languages, availability.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    "compare_profile_to_offer": {
        "effect": COMPUTE,
        "function": compare_profile_to_offer,
        "description": ("Compare the student's skills with the skills required by an offer. Returns the percentage "
                        "of required skills the student has, the missing skills, and eligibility problems."),
        "parameters": {"type": "object", "properties": {"offer_id": {"type": "string"}}, "required": ["offer_id"]},
    },
    "draft_cover_letter": {
        "effect": COMPUTE,
        "function": draft_cover_letter,
        "description": "Write a cover letter (in French) for an offer. The draft is kept for send_application.",
        "parameters": {"type": "object", "properties": {"offer_id": {"type": "string"}}, "required": ["offer_id"]},
    },
    "send_application": {
        "effect": WRITE,
        "function": send_application,
        "description": ("Send the student's application to ONE offer (call it once per offer). IRREVERSIBLE: the "
                        "system shows the offer and the letter to the student, who confirms or rejects. If "
                        "cover_letter is omitted, the draft of draft_cover_letter is used, or a letter is written "
                        "automatically."),
        "parameters": {
            "type": "object",
            "properties": {"offer_id": {"type": "string"}, "cover_letter": {"type": "string"}},
            "required": ["offer_id"],
        },
    },
    "list_applications": {
        "effect": READ,
        "function": list_applications,
        "description": "List the applications the student has already sent.",
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
}


def openai_tool_specs():
    """The tool list in the format expected by the chat API (our 'aliases' key is not sent)."""
    specs = []
    for name, tool in TOOLS.items():
        params = json.loads(json.dumps(tool["parameters"]))
        for prop in params["properties"].values():
            prop.pop("aliases", None)
        specs.append({"type": "function", "function": {"name": name, "description": tool["description"],
                                                       "parameters": params}})
    return specs


def prepare_call(name, raw_args):
    """Parse + validate a tool call proposed by the LLM. Returns (tool, clean_args)."""
    if name not in TOOLS:
        raise ValueError(f"Unknown tool '{name}'. Available tools: {', '.join(TOOLS)}.")
    tool = TOOLS[name]
    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args or "{}")
        except json.JSONDecodeError as exc:
            raise ValueError(f"Arguments are not valid JSON: {exc}") from exc
    try:
        return tool, validate_args(raw_args or {}, tool["parameters"])
    except ValueError as exc:
        raise ValueError(f"{exc}{_hint(name, raw_args)}") from exc


def _hint(name, raw_args):
    """Small models sometimes put the arguments of one tool into another, e.g.
    send_application(city="Bordeaux", keywords="data"). Say which tool takes them."""
    if not isinstance(raw_args, dict):
        return ""
    unknown = set(raw_args) - set(TOOLS[name]["parameters"]["properties"])
    for other, spec in TOOLS.items():
        if other != name and unknown and unknown <= set(spec["parameters"]["properties"]):
            return (f" These arguments belong to {other}: call {other} first, then call {name} "
                    f"with the values it returns (one call per offer).")
    return ""


def precheck_write(ctx, name, args):
    """Business-rule check of a write action BEFORE asking the user.
    Returns (final_args, preview) — the preview is shown to the user in the confirmation box."""
    if name == "send_application":
        args = resolve_letter(ctx, args)
        if len(args["cover_letter"]) < config.MIN_LETTER_CHARS:
            # No letter yet: check the offer rules first (no LLM call for an expired offer...),
            # then write the letter automatically. The student reads it in the confirmation box.
            ctx.store.check_offer(args["offer_id"])
            draft_cover_letter(ctx, args["offer_id"])
            args = resolve_letter(ctx, args)
        application = ctx.store.check_application(args["offer_id"], args["cover_letter"])
        offer = state.get_offer(args["offer_id"])
        preview = {"offer": f"{offer['id']} · {offer['title']} · {offer['company']} · {offer['city']}",
                   "cover_letter": application["cover_letter"]}
        return args, preview
    return args, {}


def execute(ctx, name, args):
    """Run a tool. Rule violations and bad inputs come back as 'ERROR: ...' text for the LLM."""
    try:
        return TOOLS[name]["function"](ctx, **args)
    except (RuleError, ValueError, KeyError) as exc:
        return f"ERROR: {exc}"
