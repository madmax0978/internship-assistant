"""Data the agent works on: the offers, the student's profile and the applications sent.

All business rules about sending an application live here, in plain code.
The LLM never writes the applications file directly: it can only *propose* to send an
application. `check_application` validates it (before the user is asked), and
`send_application` checks again and saves it (after the user confirmed).
"""
import json
import shutil
import unicodedata
from pathlib import Path

from internship import config


class RuleError(ValueError):
    """Raised when a requested action breaks a business rule."""


def fold(text):
    """Lowercase and remove accents: 'Bordéaux ' -> 'bordeaux'."""
    text = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode()
    return text.lower().strip()


# --------------------------------------------------------------------------- offers and profile
def load_offers():
    return json.loads(config.OFFERS_FILE.read_text(encoding="utf-8"))


def get_offer(offer_id):
    for offer in load_offers():
        if offer["id"].lower() == str(offer_id).strip().lower():
            return offer
    raise RuleError(f"Unknown offer '{offer_id}'. Use search_offers to find the offer ids.")


def load_profile():
    return json.loads(config.PROFILE_FILE.read_text(encoding="utf-8"))


def skill_match(offer, profile):
    """Which required skills of the offer the student has (exact skill names, case/accents ignored)."""
    have = {fold(s) for s in profile["skills"]}
    matched = [s for s in offer["required_skills"] if fold(s) in have]
    missing = [s for s in offer["required_skills"] if fold(s) not in have]
    bonus = [s for s in offer.get("nice_to_have", []) if fold(s) in have]
    score = round(len(matched) / len(offer["required_skills"]), 2) if offer["required_skills"] else 1.0
    return {"score": score, "matched": matched, "missing": missing, "nice_to_have_matched": bonus}


def eligibility_problems(offer, profile, today=None):
    """Hard rules that make an application impossible. Returns a list of reasons (empty = OK)."""
    today = today or config.TODAY
    problems = []
    if offer["deadline"] < today:
        problems.append(f"the deadline ({offer['deadline']}) has passed (today is {today})")
    if offer["contract"] == "internship" and offer["duration_months"] > config.MAX_INTERNSHIP_MONTHS:
        problems.append(f"an internship cannot last more than {config.MAX_INTERNSHIP_MONTHS} months in the same "
                        f"organisation (this one lasts {offer['duration_months']} months)")
    if profile["education_level"] < offer["education_level"]:
        problems.append(f"the offer requires Bac+{offer['education_level']}")
    if offer["start_date"] < profile["available_from"]:
        problems.append(f"the offer starts on {offer['start_date']}, before the student is available "
                        f"({profile['available_from']})")
    return problems


# --------------------------------------------------------------------------- applications
class ApplicationStore:
    def __init__(self, path):
        self.path = Path(path)

    @classmethod
    def fresh_copy(cls, initial_file, target_file):
        """Start from the initial applications (used by the evaluation and the 'reset' button)."""
        Path(target_file).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(initial_file, target_file)
        return cls(target_file)

    def load(self):
        return json.loads(self.path.read_text(encoding="utf-8"))

    def save(self, data):
        self.path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def check_offer(self, offer_id):
        """Rules about the offer itself: it exists, no duplicate, deadline, duration, profile.
        Returns the offer. Raises RuleError (or KeyError for an unknown offer)."""
        offer = get_offer(offer_id)
        if any(a["offer_id"] == offer["id"] for a in self.load()):
            raise RuleError(f"An application to {offer['id']} ({offer['company']}) was already sent.")
        problems = eligibility_problems(offer, load_profile())
        if problems:
            raise RuleError(f"Cannot apply to {offer['id']}: " + "; ".join(problems) + ".")
        return offer

    def check_application(self, offer_id, cover_letter):
        """Validate an application WITHOUT saving it. Returns the application dict.
        Raises RuleError if a business rule is broken."""
        offer = self.check_offer(offer_id)
        letter = (cover_letter or "").strip()
        if len(letter) < config.MIN_LETTER_CHARS:
            raise RuleError(f"The cover letter is missing or too short (min {config.MIN_LETTER_CHARS} characters). "
                            "Call draft_cover_letter first.")
        if fold(offer["company"]) not in fold(letter):
            raise RuleError(f"The cover letter must mention the company name '{offer['company']}'.")
        return {"offer_id": offer["id"], "company": offer["company"], "title": offer["title"],
                "sent_on": config.TODAY, "status": "sent", "cover_letter": letter}

    def send_application(self, offer_id, cover_letter):
        """Check the rules again, then save. Returns the application."""
        application = self.check_application(offer_id, cover_letter)
        data = self.load()
        data.append(application)
        self.save(data)
        return application
