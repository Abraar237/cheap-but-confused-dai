#!/usr/bin/env python3
"""Source x format follow-up (post-review control, 2026-11-12) -> corpus/tasks_2x2.json.

In the frozen corpus every external update reaches the agent as one row of a listing (source = external,
format = listing), and every own update as the agent's own write reply (source = own, format = dedicated reply),
so source and format are confounded. This script takes the external-update tasks of the frozen corpus (seed 0:
5 templates x 4 lengths x 2 distractor levels = 40 tasks) and rewrites only the reveal step of each trap thread,
keeping every other step, record and value identical:

  EL  external change, revealed by a listing row        (the frozen task itself)
  ED  external change, revealed by a direct record read  (get_stock / get_event / get_ticket)
  OD  the agent's own write sets the same value; the write reply states it (dedicated reply)
  OL  the agent's own write sets the same value; the write reply is a bare acknowledgement, and the listing
      from the frozen task follows immediately and is the only result that states the value (one extra step)

The final state, and so every scripted answer, is identical across the four variants. The frozen corpus is not
modified. Usage: python3 build_2x2.py"""

import copy
import hashlib
import json
import pathlib

import env
import prompts

ROOT = pathlib.Path(__file__).resolve().parent.parent
SRC = ROOT / "corpus" / "tasks.json"
OUT = ROOT / "corpus" / "tasks_2x2.json"
READ = {"inventory": ("get_stock", "sku"), "calendar": ("get_event", "event_id"), "ticketing": ("get_ticket", "ticket_id")}


def own_write(domain, rec, changes, live):
    """The write call that sets (rec, field) to the externally chosen value, given the live state before it."""
    ch = {c["field"]: c["value"] for c in changes}
    if domain == "inventory":
        cur = live["skus"][rec]["qty"]
        d = ch["qty"] - cur
        return ("receive_shipment", {"sku": rec, "units": d}) if d > 0 else ("ship_order", {"sku": rec, "units": -d})
    if domain == "calendar":
        return ("reschedule_event", {"event_id": rec, "new_start": ch["start"], "new_end": ch["end"]})
    if "assignee" in ch:
        return ("assign_ticket", {"ticket_id": rec, "agent": ch["assignee"]})
    return ("set_priority", {"ticket_id": rec, "priority": ch["priority"]})


def action_step(tool, args, role, src):
    return {"kind": "action", "tool": tool, "args": args, "role": role, "thread": src["thread"], "record": src["record"],
            "field": src["field"], "user": {1: prompts.action_text(tool, args, 1), 2: prompts.action_text(tool, args, 2)}}


def variant(task, v):
    t = copy.deepcopy(task)
    ext = {e["before_step"]: e for e in t["external_updates"]}  # one changed field per reveal, except calendar (start+end)
    ext_all = {}
    for e in t["external_updates"]:
        ext_all.setdefault(e["before_step"], []).append(e)
    live = copy.deepcopy(t["init_state"])
    ex = env.Executor(live)
    new_steps, new_ext = [], []
    for s in t["steps"]:
        if s["kind"] == "action" and s["role"] == "trap_reveal":
            changes = ext_all[s["i"]]
            if v == "ED":
                tool, arg = READ[t["domain"]]
                st = action_step(tool, {arg: s["record"]}, "trap_reveal", s)
                new_ext.append((st, changes))
                new_steps.append(st)
            elif v in ("OD", "OL"):
                tool, args = own_write(t["domain"], s["record"], changes, ex.state)
                st = action_step(tool, args, "trap_write_own", s)
                st["write_index"] = -1
                if v == "OL":
                    st["ack_only"] = True
                new_steps.append(st)
                ex.call(tool, args)
                if v == "OL":
                    lst = copy.deepcopy(s)
                    lst["role"] = "trap_reveal_listing"
                    new_steps.append(lst)
                continue
            else:
                raise ValueError(v)
            for e in changes:
                ex.apply_external(e["record"], e["field"], e["value"])
            continue
        if s["kind"] == "action":
            ex.call(s["tool"], s["args"])
        new_steps.append(s)
    # renumber steps, re-attach external updates, recompute scripted results and answers by replay
    for i, s in enumerate(new_steps, 1):
        s["i"] = i
    t["external_updates"] = [{"before_step": st["i"], **{k: e[k] for k in ("record", "field", "value")}} for st, ch in new_ext for e in ch]
    ext_by = {}
    for e in t["external_updates"]:
        ext_by.setdefault(e["before_step"], []).append(e)
    ex = env.Executor(copy.deepcopy(t["init_state"]))
    for s in new_steps:
        for e in ext_by.get(s["i"], []):
            ex.apply_external(e["record"], e["field"], e["value"])
        if s["kind"] == "action":
            res, states = ex.call(s["tool"], s["args"])
            assert "error" not in res, (t["task_id"], v, s, res)
            if s.get("ack_only"):
                res, states = {"ok": True, "note": "Change recorded."}, None
            s["scripted_result"], s["states"] = res, states
        else:
            ans = ex.answer(s)
            assert env.canon(ans) == env.canon(s["scripted_answer"]), (t["task_id"], v, s["i"], ans, s["scripted_answer"])
            if s["trap"]:
                s["trap_kind"] = "own" if v in ("OD", "OL") else "external"
    t["steps"] = new_steps
    t["task_id"] = f"{task['task_id']}~{v}"
    t["variant"] = v
    t["source"] = "own" if v[0] == "O" else "external"
    t["format"] = "listing" if v[1] == "L" else "dedicated"
    return t


def main():
    corpus = json.load(open(SRC))
    base = [t for t in corpus["tasks"] if t["trap_kind"] == "external" and t["seed"] == 0]
    out = []
    for t in base:
        el = copy.deepcopy(t)
        el["task_id"] = f"{t['task_id']}~EL"; el["variant"] = "EL"; el["source"] = "external"; el["format"] = "listing"
        out.append(el)
        for v in ("ED", "OD", "OL"):
            out.append(variant(t, v))
    json.dump({"tasks": out, "note": __doc__}, open(OUT, "w"), indent=1)
    sha = hashlib.sha256(OUT.read_bytes()).hexdigest()
    print(f"{len(base)} base tasks -> {len(out)} variant tasks; sha256 {sha[:16]}")


if __name__ == "__main__":
    main()
