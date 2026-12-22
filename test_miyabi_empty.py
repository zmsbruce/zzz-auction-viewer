"""Miyabi can reveal every item of a grade even when there are none."""

from unittest.mock import patch

import cv2 as cv
import numpy as np

from game_rules import VENUES, WEALTHY
from decision.opponents import Ledger
from reader import Reader
from valuation.bank import Bank


C = [("C", 0, 0, 1, 1)]
B = [("B", 5, 2, 3, 3), ("B", 11, 2, 1, 2), ("B", 3, 3, 1, 1), ("B", 1, 7, 1, 1)]
A = [("A", 8, 0, 2, 3), ("A", 8, 3, 2, 3)]


def board(tiles=()):
    im = np.zeros((480, 852, 3), np.uint8)
    grid = im[105:405, 118:478]
    grid[:] = 22
    grid[::30] = grid[:, ::30] = 10
    for grade, x, y, w, h in tiles:
        hue = {"C": 70, "B": 108, "A": 138}[grade]
        colour = cv.cvtColor(np.uint8([[[hue, 180, 130]]]), cv.COLOR_HSV2BGR)[0, 0]
        grid[30*y+2:30*(y+h)-2, 30*x+2:30*(x+w)-2] = colour
    return im


def reader(rules=WEALTHY):
    with patch("reader.RapidOCR"):
        r = Reader()
    r.started = r.room = True
    r.venue = rules.name
    r.rules = rules
    r.bank = Bank(room=rules.name)
    r.spent = 0
    return r


def scan(r, im, rd, now, phase="buy"):
    r.phase = phase
    r.lastRound = rd
    r.audit = dict(round=rd, spent=0)
    r._prepare_grid(im, rd, 2, None, now)


def settle(r, im, rd, start=0., phase="buy"):
    for i in range(9):
        scan(r, im, rd, start + i * .25, phase)


def test_empty_opening_then_public_clue_and_early_final():
    r = reader()
    r.opponents = Ledger(r.rules).before("")
    im = board()
    for now in (0., .05, .1, .15):
        scan(r, im, 1, now)
        assert r.issue and not r.skill.closed
    settle(r, im, 1, .2)
    assert not r.issue and r.skill.closed == "C" and not r.current
    info = r.update(im)
    assert info["q"] and info["skill"] == "C 0件/0格"
    assert not r.facts and not r.received
    rows = [(k, r.rules.buy_price, False) for k in (8202, 8205, 2601)]
    menu = r.choose("buy", 1, rows, dict(info, round=1))
    assert menu["mode"] in ("go", "pass") and menu["cards"][0]["budget"] == 0

    settle(r, board(A), 1, 3., "pub")
    assert not r.issue and len(r.current) == 2
    im = board(B + A)
    settle(r, im, 2, 6.)
    assert not r.issue and r.skill.closed == "CB" and len(r.current) == 6
    scan(r, im, 2, 9., "bid")
    info = r.update(im)
    assert info["q"] and "B 4件/13格" in info["skill"]
    assert r.final_view(dict(info, round=2)).get("cap") is not None


def test_attach_in_round_two_without_c_in_each_venue():
    im = board(B + A)
    for rules in VENUES.values():
        r = reader(rules)
        settle(r, im, 2, phase="bid")
        assert not r.issue and r.skill.closed == "CB"
        info = r.update(im)
        assert not r.issue and info["q"] and info["visible"] == 6
        assert info["skill"] == "C 0件/0格 · B 4件/13格"
        assert not r.facts
        assert not r.p["source"].n[0][r.p["w"] > 0].any()


def test_empty_later_grades_and_late_recovery():
    r = reader()
    settle(r, board(C), 1)
    settle(r, board(C), 2, 3.)
    assert not r.issue and r.skill.closed == "CB" and len(r.current) == 1
    # A real B appearing after the empty vote must still pass the normal
    # two-read confirmation. No synthetic receipt should prevent it.
    im = board(C + B)
    scan(r, im, 2, 5.5)
    assert r.issue and len(r.skill.confirmed) == 1
    scan(r, im, 2, 5.75)
    assert not r.issue and len(r.current) == 5
    settle(r, im, 3, 6.)
    assert not r.issue and r.skill.closed == "CBA" and not r.facts
    assert "A 0件/0格" in r.update(im)["skill"]
    settle(r, board(B), 3, 9.)
    assert r.issue and len(r.skill.confirmed) == 5


def test_blank_or_interrupted_reads_cannot_certify_zero():
    r = reader()
    im = board()
    for fill in (0, 22):
        settle(r, np.full_like(im, fill), 1)
        assert r.issue and not r.skill.closed
    partial = im.copy()
    partial[135:165, 148:178] = 0
    settle(r, partial, 1)
    assert r.issue and not r.skill.closed
    sticker = im.copy()
    sticker[180:220, 118:148] = 255
    settle(r, sticker, 1)
    assert r.board_state.stickers.covered and r.issue and not r.skill.closed
    for now in (3., 3.3, 3.6):
        scan(r, im, 1, now)
    with patch("reader.picker_open", return_value=True):
        scan(r, im, 1, 3.9)
    scan(r, im, 1, 4.2)
    assert r.issue and not r.skill.closed
    r.refresh_grid()
    scan(r, im, 1, 5.)
    assert r.issue and not r.skill.closed
    settle(r, board(C), 1, 6.)
    assert not r.issue and len(r.current) == 1


def test_no_votes_across_ambiguous_frames_roles_or_matches():
    r = reader()
    im = board()
    for now in (0., .3, .6):
        scan(r, im, 1, now)
    ambiguous = im.copy()
    ambiguous[109:131, 122:128] = (30, 135, 30)
    scan(r, ambiguous, 1, .9)
    assert r.audit.get("colour_gaps")
    scan(r, im, 1, 1.1)
    assert r.issue and not r.skill.closed
    settle(r, im, 1, 1.2)
    assert r.skill.closed == "C"
    r.options("general", "auto")
    settle(r, im, 1, 4.)
    assert not r.skill.closed and not r.issue and not r.facts
    r.options("miyabi", "auto")
    scan(r, im, 1, 7.)
    assert r.issue and not r.skill.closed
    settle(r, im, 1, 7.1)
    r.reset()
    assert not r.skill.closed and not r.facts


def test_positive_clues_and_markers_prevent_empty_reveal():
    r = reader()
    im = board()
    for facts in ({8202: 1}, {8301: 1500}, {8001: "C"}):
        r.facts = facts
        settle(r, im, 1)
        assert r.issue and not r.skill.closed
    r.facts = {}
    with patch.object(r, "read_board", return_value=[dict(x=3, y=3, q="C")]):
        settle(r, im, 1)
    assert r.issue and not r.skill.closed
    r.facts = {8202: 0}
    scan(r, im, 1, 3.)
    assert not r.issue and r.skill.closed == "C"


def test_independent_zero_clues_and_multiple_empty_grades():
    r = reader()
    im = board()
    r.facts = {8301: 0, 8102: 0, 8502: 0}
    scan(r, im, 3, 0., "bid")
    assert not r.issue and r.skill.closed == "CBA" and not r.current
    assert set(r.facts) == {8301, 8102, 8502}

    r = reader()
    r.facts = {8102: 2}
    settle(r, im, 2)
    assert r.issue and not r.skill.closed
    r.facts = {}
    settle(r, im, 2, 3.)
    assert not r.issue and r.skill.closed == "CB"
    assert r.update(im)["skill"] == "C 0件/0格 · B 0件/0格"
    r.facts = {8502: 7000}
    settle(r, im, 3, 6.)
    assert r.issue and r.skill.closed == "CB"
