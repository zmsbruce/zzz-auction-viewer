"""Deadline advice must be reversible and respect live ownership and prices."""

from unittest.mock import patch

import numpy as np

from alerts import Tracker
from decision.menu import MenuAdvice
from desktop_core import guard_view, guards
from hud import display_fields, paint
from reader import Reader
from recognition.lot import Lot


def compare(advice, seconds, *, phase="buy", fee=6000, now=0, n=6, elapsed=0):
    # Card 2 has mean 7,000 but its range crosses the button price.
    cards = [
        dict(slot=1, name="a", fee=6000, gain=0, batchCaps=[1000]*n),
        dict(slot=2, name="b", fee=fee, gain=0, batchCaps=([2000,12000]*4)[:n]),
        dict(slot=3, name="c", fee=6000, gain=0, batchCaps=[2000]*n),
    ]
    view = dict(phase=phase, round=2, match=1, mode="go", cards=cards,
                slot=1, lotOffer=6000, lotLimit=9000, menuElapsed=elapsed)
    if seconds is not None:
        view["menuSeconds"] = seconds
    return advice.apply(view, "same board", now)


def test_early_reference_then_final_and_extension():
    for phase in ("buy", "lot"):
        advice = MenuAdvice()
        sound = Tracker()
        early = compare(advice, 9, phase=phase)
        assert early["mode"] == "read" and "menuReference" not in early
        assert bool(early.get("lotUncertain")) == (phase == "lot")
        for seconds in (8, 5):
            v = compare(advice, seconds, phase=phase)
            assert v["mode"] == "read" and v["menuReference"] == dict(slot=2, net=1000)
            assert not {"slot", "lotOffer", "lotLimit", "lotUncertain"}.intersection(v)
            assert not sound.observe(v, 0, True)
            assert display_fields(v)["title"] == v["title"]
            paint(v)
        for seconds in (4, 1):
            v = compare(advice, seconds, phase=phase)
            assert v["mode"] == "go" and v["slot"] == 2
            assert v["clueConsensus"]["late"] and not v["clueConsensus"]["clear"]
            assert not sound.observe(v, 1, True)
            if phase == "lot":
                assert (v["lotOffer"],v["lotLimit"]) == (6000,7000)
            paint(v, expanded=True)
        for seconds in (0, None):
            v = compare(advice, seconds, phase=phase, elapsed=30)
            assert v["menuEnded"] and v["mode"] == "read"
            assert not {"slot","lotOffer","lotLimit","menuReference"}.intersection(v)
        again = compare(advice, 6, phase=phase, fee=8000)
        assert again["mode"] == "read" and again["menuReference"] == dict(slot=None, net=-1000)
        assert "menuReference" not in compare(advice, 11, phase=phase)
        skip = compare(advice, 3, phase=phase, fee=7000)
        assert skip["mode"] == "pass" and skip["menuReference"]["net"] == 0
        assert "slot" not in skip


def test_missing_clock_and_thin_samples():
    advice = MenuAdvice()
    compare(advice, 9)
    assert "menuReference" in compare(advice, None, now=1.1)
    assert compare(advice, None, now=5.2)["slot"] == 2
    expired = compare(advice, None, now=9.1)
    assert expired["menuEnded"] and "menuSeconds" not in expired
    for n in (0, 1, 2):
        thin = compare(advice, 2, n=n)
        assert thin["mode"] == "read" and not {"slot","menuReference"}.intersection(thin)
    assert compare(MenuAdvice(), None, elapsed=15)["clueConsensus"]["fallback"]
    partial = compare(advice, 3)
    partial["cards"][0].update(priceLabel="样本不足", gain=None)
    advice.apply(partial, "same board", 1)
    assert partial["partialPrices"] and "slot" not in partial and "menuReference" not in partial


def test_clear_choice_overrides_reference_without_consuming_cue():
    advice, sound = MenuAdvice(), Tracker()
    v = compare(advice, 4)
    assert v["menuReference"] and not sound.observe(v, 1, True)
    v["cards"][1]["batchCaps"] = [15000]*6
    advice.apply(v, "same board", 2)
    assert v["clueConsensus"]["clear"] and "menuReference" not in v
    assert v["slot"] == 2 and sound.observe(v, 2, True) == "buy"
    assert not sound.observe(v, 3, True)


def test_lot_reference_respects_ownership():
    lot, advice = Lot(), MenuAdvice()
    audit = dict(lot_owner_unknown=True, lot_live=True)
    for seconds in (8, 4):
        def view(fee=6000):
            return compare(advice, seconds, phase="lot", fee=fee)
        v = lot.publish(view(), audit)
        assert v["mode"] == "read" and "未领拍" in v["title"]
        assert not {"slot","lotLimit","lotOffer"}.intersection(v)
        assert v.get("lotPriority") == (2 if seconds == 4 else None)
        assert display_fields(v)["title"] == v["title"]
        paint(v)
        skip = lot.publish(view(8000), audit)
        assert "不跟" in skip["title"] and bool(skip.get("lotSkip")) == (seconds == 4)
        for pending in (dict(audit, lot_live=False), dict(audit, lot_retry=2)):
            held = lot.publish(view(), pending)
            assert held["mode"] == "read"
            assert not {"menuReference","lotPriority","lotOffer","slot"}.intersection(held)
        for flag in ("lot_lock", "lot_pending"):
            locked = lot.publish(view(), dict(audit, **{flag: 1}))
            assert locked["lotPending"] == 1
            assert not {"slot","menuReference","lotPriority","lotOffer","lotSkip"}.intersection(locked)


def test_zero_or_price_change_withdraws_reference():
    v = compare(MenuAdvice(), 7, phase="lot")
    original = guards(np.zeros((480,852,3), dtype=np.uint8))
    latest = [a.copy() for a in original]
    with patch("recognition.countdown.zero_digit", return_value=True):
        assert "menuReference" not in guard_view(v, original, latest, .05)
    latest[6].fill(255)
    assert "menuReference" not in guard_view(v, original, latest, .05)
    # This guard also runs before the initial quote and exact-value shortcuts.
    for clock in (dict(menuSeconds=0), dict(menuEnded=True)):
        ended = Reader.choose(None, "buy", 1, [], clock)
        assert ended["mode"] == "read" and ended["menuEnded"]
