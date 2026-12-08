"""The one ToS;DR topic taxonomy, shared by training and by reporting.

The 25 names below were derived from ToS;DR summary clusters for the review workbooks
(Zenodo dump, DOI 10.5281/zenodo.15012282), so human raters could compare ground-truth
``topic_id``s against the models' freeform topic strings on the same vocabulary. They
live here rather than in ``scripts/build_review_workbook.py`` because fine-tuning now
needs them too, and a taxonomy that exists in two places is a taxonomy that will
disagree with itself -- the same defect class as Stage B's two truncation limits.

``slug`` is the training-side form. The prompts ask the model for "a short lowercase
category, underscores instead of spaces", so the workbook's display names have to be
lowered and underscored before they can be a supervision target. Without this, ToS;DR
rows supervise ``topic`` with ``labels[0]`` -- the *case title* -- which produced 239
distinct topics on 9,490 rows, values like
``your_personal_data_is_aggregated_into_statistics``, and a model taught that "topic"
means "restate the title in snake_case".
"""
from __future__ import annotations

import re

# ToS;DR topic_id -> human-readable name (derived from summary clusters).
TOPIC_ID_NAMES: dict[int, str] = {
    25: "Tracking & Cookies",
    26: "Profiles & Pseudonyms",
    27: "Content Ownership",
    28: "Govt & Disclosure Requests",
    30: "User Content Licensing",
    31: "Liability & Indemnity",
    32: "Service Warranties",
    34: "User Data Rights (Access/Correct/Delete)",
    35: "User Feedback on Terms Changes",
    36: "Privacy Documentation",
    38: "Terms Versioning Date",
    39: "Data Sale & Business Transfer",
    40: "Log Files & Retention",
    41: "Personal Data Handling",
    42: "Arbitration & Class Action",
    44: "Jurisdiction & Compliance",
    45: "Account & Data Deletion",
    46: "Terms Change Notifications",
    47: "Account Termination",
    48: "Third-Party Data Sharing",
    50: "User Account Security",
    52: "Acceptable Use",
    54: "Subscriptions & Billing",
    56: "Privacy by Default",
    57: "Marketing Communications",
}


def topic_name_for(tid) -> str:
    """Display name for a ToS;DR topic id, or "" when there isn't one."""
    if tid is None or tid == "":
        return ""
    try:
        tid_int = int(tid)
    except (TypeError, ValueError):
        return ""
    return TOPIC_ID_NAMES.get(tid_int, f"(topic {tid_int})")


def slug(name: str) -> str:
    """Display name -> the lowercase underscored form the prompts ask for.

    "Tracking & Cookies" -> tracking_and_cookies
    "User Data Rights (Access/Correct/Delete)" -> user_data_rights
    """
    s = str(name or "").strip().lower()
    if not s:
        return ""
    s = re.sub(r"\(.*?\)", " ", s)          # drop the parenthetical gloss
    s = s.replace("&", " and ")
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return s.strip("_")


def topic_slug_for(tid) -> str:
    """ToS;DR topic id -> training-form topic slug, or "" when unmapped.

    Returns "" rather than a guess for an id outside the table: an unmapped id becomes
    ``(topic 63)``, and slugging that to ``topic_63`` would put a meaningless token into
    the label space and make it look like a real category.
    """
    name = topic_name_for(tid)
    if not name or name.startswith("(topic "):
        return ""
    return slug(name)


#: Every valid training-form topic, for validation and for reporting.
TOPIC_SLUGS: frozenset[str] = frozenset(slug(n) for n in TOPIC_ID_NAMES.values())


# ── The v3 category vocabulary ────────────────────────────────────────────
#
# The ten OPP-115 data-practice categories, verbatim, plus six terms-of-service categories
# their scheme has no room for. OPP-115 annotates privacy policies; our corpus is roughly
# 60% terms-of-service, so arbitration, liability and licensing would otherwise all collapse
# into "other".
#
# This lives beside the ToS;DR taxonomy above for the reason that docstring gives: a taxonomy
# that exists in two places is a taxonomy that will disagree with itself. It does NOT replace
# `topic` -- every existing run, workbook and fine-tuning target uses that field, and
# replacing it would invalidate the campaign's topic analysis. `category` is a second,
# controlled view of the same clause.
#
# OPP-115 is inspiration, not a target: we use their carving of the space because it is a
# good published one, and we do not run their corpus or replicate their study.

_OPP115_CATEGORIES: tuple[str, ...] = (
    "first_party_collection_use",
    "third_party_sharing_collection",
    "user_choice_control",
    "user_access_edit_deletion",
    "data_retention",
    "data_security",
    "policy_change",
    "do_not_track",
    "international_and_specific_audiences",
    "other",
)

_TOS_CATEGORIES: tuple[str, ...] = (
    "dispute_resolution",
    "content_licence_and_ownership",
    "liability_and_warranty",
    "account_termination",
    "payments_and_renewal",
    "acceptable_use",
)

#: The suggested vocabulary. SUGGESTED, never enforced -- see `normalize_category`.
SUGGESTED_CATEGORIES: tuple[str, ...] = _OPP115_CATEGORIES + _TOS_CATEGORIES

SUGGESTED_CATEGORY_SET: frozenset[str] = frozenset(SUGGESTED_CATEGORIES)

#: Which half a suggested category came from, so reports can separate "OPP-115 says" from
#: "we added". Anything not in here is ours by construction.
OPP115_CATEGORY_SET: frozenset[str] = frozenset(_OPP115_CATEGORIES)

# Known synonyms. Kept small on purpose: every alias reshapes the measured distribution, so
# a large table would hide how the models actually carve the space behind our mapping of it.
# `category_source == "alias"` makes the reshaping rate visible.
CATEGORY_ALIASES: dict[str, str] = {
    "arbitration": "dispute_resolution",
    "arbitration_and_class_action": "dispute_resolution",
    "class_action_waiver": "dispute_resolution",
    "dispute": "dispute_resolution",
    "data_sharing": "third_party_sharing_collection",
    "third_party_sharing": "third_party_sharing_collection",
    "data_collection": "first_party_collection_use",
    "consent": "user_choice_control",
    "user_rights": "user_access_edit_deletion",
    "content_licence": "content_licence_and_ownership",
    "content_license": "content_licence_and_ownership",
    "content_ownership": "content_licence_and_ownership",
    "liability_limitation": "liability_and_warranty",
    "indemnification": "liability_and_warranty",
    "warranty_disclaimer": "liability_and_warranty",
    "terms_changes": "policy_change",
    "billing": "payments_and_renewal",
    "subscriptions": "payments_and_renewal",
}

#: How a category was arrived at. Reported per arm; a high `alias` rate means the vocabulary
#: is wrong, not the models.
CATEGORY_SOURCES: tuple[str, ...] = ("vocab", "alias", "freeform", "missing")


def normalize_category(raw: object) -> tuple[str, str]:
    """``(category, source)``. Never raises, never coerces an unknown to a known one.

    source is one of :data:`CATEGORY_SOURCES`:

        vocab     the model named a suggested category exactly (after slugging)
        alias     a known synonym was mapped; recorded so the rate is measurable
        freeform  the model went outside the list -- **its own word is kept**, slugged only
        missing   the model emitted nothing

    An off-list answer is deliberately preserved rather than folded into ``other``. Coercing
    it would erase the one measurement this field exists to make: how far the models' own
    carving of the space is from the annotators'. It would also be indistinguishable from a
    model that genuinely chose ``other``, which is a real OPP-115 category meaning
    "introductory or general text", not "none of the above".
    """
    s = slug(raw if isinstance(raw, str) else "")
    if not s:
        return "", "missing"
    if s in SUGGESTED_CATEGORY_SET:
        return s, "vocab"
    if s in CATEGORY_ALIASES:
        return CATEGORY_ALIASES[s], "alias"
    return s, "freeform"
