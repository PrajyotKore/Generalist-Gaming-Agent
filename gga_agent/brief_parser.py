"""Zero-shot NLP/regex parser for obs.info['description'] and obs.info['controls'].

Operates purely on the natural-language brief supplied by the GGA gateway for
every game (including all 28 hidden games, where game_id/title/genre are stripped).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

COLOR_NAMES = (
    "green", "orange", "blue", "red", "yellow", "purple",
    "cyan", "pink", "white", "gold", "silver",
)

Archetype = str  # "TURN_BASED_GRID" | "TWIN_STICK_SHOOTER" | "POINTER_STRATEGY" | "REFLEX_STEER" | "HYBRID_EXPLORER"


@dataclass(slots=True)
class ControlProfile:
    """Structured zero-shot control and objective schema parsed from obs.info."""

    archetype: Archetype = "HYBRID_EXPLORER"
    movement_keys: tuple[str, ...] = ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight")
    alt_movement_keys: tuple[str, ...] = ()
    action_hotkeys: tuple[str, ...] = ()
    start_triggers: tuple[str, ...] = ("Space", "Enter", "click_center")
    restart_triggers: tuple[str, ...] = ("Space", "Enter", "click_center")

    is_turn_based: bool = False
    wait_for_animation: bool = False
    mouse_aim: bool = False
    hold_left_fire: bool = False
    click_to_act: bool = False
    right_click_act: bool = False
    drag_enabled: bool = False
    scroll_enabled: bool = False
    avoid_window_edges: bool = False
    centered_square_playfield: bool = False

    stay_colors: tuple[str, ...] = ()
    collect_colors: tuple[str, ...] = ()
    avoid_colors: tuple[str, ...] = ()

    raw_description: str = ""
    raw_controls: str = ""


_KEY_TOKEN_MAP = {
    "space": "Space",
    "spacebar": "Space",
    "enter": "Enter",
    "return": "Enter",
    "escape": "Escape",
    "esc": "Escape",
    "tab": "Tab",
    "shift": "Shift",
    "up": "ArrowUp",
    "down": "ArrowDown",
    "left": "ArrowLeft",
    "right": "ArrowRight",
}


def _extract_colors(text: str, verbs_pattern: str) -> list[str]:
    """Extract color adjectives appearing in clauses governed by target verbs."""
    found: list[str] = []
    # Split on clause/list boundaries (., ;, ,, "and", "while") so multi-part objectives stay isolated
    clauses = re.split(r"[,.;]|\band\b|\bwhile\b", text.lower())
    for clause in clauses:
        if re.search(verbs_pattern, clause):
            for color in COLOR_NAMES:
                if re.search(rf"\b{color}\b", clause) and color not in found:
                    found.append(color)
    return found


def _parse_start_triggers(controls: str) -> list[str]:
    low = controls.lower()
    triggers: list[str] = []

    # Check first sentence / explicit start clauses
    if re.search(r"click\s+['\"]?play['\"]?\s*(to\s+start|\.|,|$)", low) or re.search(
        r"\bclick\s+['\"]?(start|begin|play)['\"]?", low
    ):
        triggers.append("click_button")
    if re.search(r"press\s+space\s+to\s+(start|begin|play)", low):
        triggers.append("Space")
    if re.search(r"press\s+enter\s+to\s+(start|begin|play)", low):
        triggers.append("Enter")
    if re.search(r"press\s+any\s+key\s+to\s+(begin|start|play)", low):
        triggers.append("Space")

    # Fallback universal openers if nothing specific matched
    if not triggers:
        triggers = ["click_button", "Space", "Enter"]
    else:
        # Add safe secondary fallbacks in case title screen needs focus first
        if "click_button" in triggers and "Space" not in triggers:
            triggers.append("click_center")
        elif "Space" in triggers and "Enter" not in triggers:
            triggers.append("Enter")
    return triggers


def _parse_restart_triggers(controls: str, start_triggers: list[str]) -> list[str]:
    low = controls.lower()
    restarts: list[str] = []

    # Explicit "press 'R' to restart / play again"
    m_key = re.search(
        r"press\s+['\"]?([a-z0-9]|space|enter)['\"]?\s+to\s+(restart|play\s+again|retry|try\s+again)",
        low,
    )
    if m_key:
        tok = m_key.group(1)
        restarts.append(_KEY_TOKEN_MAP.get(tok, tok))

    # Explicit "after a battle click OK, then PLAY" or "click retry / ok"
    if re.search(r"click\s+['\"]?ok['\"]?\s*,?\s*then\s+['\"]?play['\"]?", low):
        restarts.extend(["click_button", "click_center"])
    elif re.search(r"click\s+['\"]?(play|retry|restart|try\s+again)['\"]?\s+again", low):
        restarts.append("click_button")

    # Explicit "press Space ... and again after dying"
    if re.search(r"space.*again\s+after\s+(dying|death|losing|game\s+over)", low):
        if "Space" not in restarts:
            restarts.insert(0, "Space")

    for t in start_triggers:
        if t not in restarts:
            restarts.append(t)
    return restarts


def parse_brief(description: str, controls: str) -> ControlProfile:
    """Zero-shot parse of description + controls into a structured ControlProfile."""
    desc = (description or "").strip()
    ctrl = (controls or "").strip()
    combined = f"{desc} {ctrl}".lower()
    ctrl_low = ctrl.lower()

    has_wasd = bool(re.search(r"\bwasd\b", ctrl_low))
    has_arrows = bool(re.search(r"\barrow\s+keys?\b|\barrows\b", ctrl_low))
    arrows_scroll_only = bool(re.search(r"arrow\s+keys?\s+scroll", ctrl_low))

    if has_wasd and has_arrows and not arrows_scroll_only:
        movement_keys = ("w", "s", "a", "d")
        alt_movement_keys = ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight")
    elif has_wasd:
        movement_keys = ("w", "s", "a", "d")
        alt_movement_keys = ()
    elif has_arrows and not arrows_scroll_only:
        movement_keys = ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight")
        alt_movement_keys = ()
    else:
        movement_keys = ("ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight")
        alt_movement_keys = ("w", "s", "a", "d")

    # Extract explicit single-letter hotkeys like "press Q, W, E or R to build"
    hotkeys: list[str] = []
    for m in re.finditer(r"press\s+((?:[a-z0-9]\s*(?:,\s*|\s+or\s+|\s+and\s+))*[a-z0-9])\s+to\s+(\w+)", ctrl_low):
        verb = m.group(2)
        if verb not in ("start", "begin", "restart", "retry"):
            tokens = re.findall(r"\b[a-z0-9]\b", m.group(1))
            for tok in tokens:
                if tok not in hotkeys:
                    hotkeys.append(tok)

    is_turn_based = bool(
        re.search(r"\bturn-based\b|\bone\s+grid\s+step\s+per\s+press\b|\bper\s+turn\b", combined)
    )
    wait_for_animation = is_turn_based or bool(
        re.search(r"while\s+.*animating\s+are\s+ignored|wait\s+for\s+.*animation", combined)
    )
    mouse_aim = bool(re.search(r"(move|use)\s+(the\s+)?(mouse|pointer|cursor)\s+to\s+aim|\baim\b.*mouse", ctrl_low))
    hold_left_fire = bool(
        re.search(r"hold\s+(the\s+)?left\s+mouse\s+button\s+to\s+(fire|shoot|attack)", ctrl_low)
    )
    click_to_act = bool(
        re.search(r"left-click|click\s+a\s+\w+|click\s+to\s+(dig|build|select|place|shoot|fire|move)", ctrl_low)
    )
    right_click_act = bool(re.search(r"right-click", ctrl_low))
    drag_enabled = bool(re.search(r"\bdrag\b", ctrl_low))
    scroll_enabled = bool(re.search(r"\bscroll\s+wheel\b|\bmouse\s+wheel\b|\bzoom\b", ctrl_low))
    avoid_window_edges = bool(
        re.search(r"(edge|border)s?\s+scrolls?\s+(the\s+)?camera|resting\s+at\s+a\s+window\s+edge", ctrl_low)
    )
    centered_square_playfield = bool(
        re.search(r"playfield\s+is\s+the\s+square\s+in\s+the\s+cent(re|er)", combined)
    )

    # Zero-shot archetype classification
    if is_turn_based:
        archetype: Archetype = "TURN_BASED_GRID"
    elif mouse_aim and (hold_left_fire or click_to_act) and (has_wasd or has_arrows):
        archetype = "TWIN_STICK_SHOOTER"
    elif (click_to_act or right_click_act or drag_enabled) and (hotkeys or arrows_scroll_only or avoid_window_edges):
        archetype = "POINTER_STRATEGY"
    elif (has_arrows or has_wasd) and not click_to_act and not drag_enabled:
        archetype = "REFLEX_STEER"
    else:
        archetype = "HYBRID_EXPLORER"

    start_triggers = _parse_start_triggers(ctrl)
    restart_triggers = _parse_restart_triggers(ctrl, start_triggers)

    stay_colors = _extract_colors(desc, r"\b(stay\s+on|follow|keep\s+on|remain\s+on)\b")
    collect_colors = _extract_colors(
        desc, r"\b(collect|gather|pick\s+up|grab|heal|healing|nutrients|power|reach)\b"
    )
    avoid_colors = _extract_colors(desc, r"\b(avoid|dodge|evade|watch\s+out|hazard|danger|enemy)\b")
    # Disambiguate if a single clause matched multiple color buckets
    avoid_set = set(avoid_colors) - set(stay_colors)
    collect_set = [c for c in collect_colors if c not in avoid_set and c not in stay_colors]

    return ControlProfile(
        archetype=archetype,
        movement_keys=tuple(movement_keys),
        alt_movement_keys=tuple(alt_movement_keys),
        action_hotkeys=tuple(hotkeys),
        start_triggers=tuple(start_triggers),
        restart_triggers=tuple(restart_triggers),
        is_turn_based=is_turn_based,
        wait_for_animation=wait_for_animation,
        mouse_aim=mouse_aim,
        hold_left_fire=hold_left_fire,
        click_to_act=click_to_act,
        right_click_act=right_click_act,
        drag_enabled=drag_enabled,
        scroll_enabled=scroll_enabled,
        avoid_window_edges=avoid_window_edges,
        centered_square_playfield=centered_square_playfield,
        stay_colors=tuple(stay_colors),
        collect_colors=tuple(collect_set),
        avoid_colors=tuple(c for c in avoid_colors if c in avoid_set),
        raw_description=desc,
        raw_controls=ctrl,
    )
