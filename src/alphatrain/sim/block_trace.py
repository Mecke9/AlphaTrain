"""
block_trace.py  --  debug-only tracer for BlockManager reservations / occupancy.

Answers: "is any vehicle held for a long time without a valid reason?"

Two outputs
  1. block_trace.log   every reservation / occupancy EVENT (who reserved which
                       block when, who entered / left it, reservations dropped
                       without the holder entering = skipped or transferred).
  2. stdout            only ANOMALIES, each with the wait chain behind it,
                       plus an end-of-episode table of reserve->enter waits.

Anomaly kinds
  STALE-RES        reservation held by a vehicle that is not active any more
  RES-NOT-WANTED   reservation held > stale_s by a vehicle whose next block is
                   something else (and that is not rerouting)
  HELD-FREE        vehicle held by Python (override / agent STOP / forced) but
                   its next block is free: nothing justifies the hold
  GHOST-OCC        block "occupied" by a vehicle that is inactive, or whose
                   real TraCI edge maps to another block
  SLOW-NOT-HELD    v<0.1 for > hold_s, not dwelling, no Python hold -> the
                   cause is on the SUMO side (this is the Tjunnaryd crawler)
  (a plain held vehicle with a valid cause -- occupied / reserved by a live
   vehicle / disturbance closure -- is NOT printed, only chains ending in one
   of the kinds above, or held longer than 4*hold_s, are.)
"""
from __future__ import annotations
import traci


class BlockTrace:
    def __init__(self, hold_s=120, stale_s=300, repeat_s=600, stall_s=60, release_lag_s=110,
                 log_path="block_trace.log", echo_events=False,
                 probe=False, probe_steps=15, probe_speed=5.0):
        # probe=True: DIAGNOSTIC ONLY. On the first newly stalled vehicle (no SUMO leader within
        # 150 m) switch its speed mode to 0 (all SUMO safety checks off) and command probe_speed for
        # probe_steps seconds, printing speed/position each step, then restore the old speed mode.
        # Moves -> SUMO's own safety logic (junction/leader/stop) was the blocker.
        # Does not move -> not a speed-safety limit.
        self.probe, self.probe_steps, self.probe_speed = probe, probe_steps, probe_speed
        self.probes = {}
        # stall_s: how long a vehicle must be slow AND not Python-held AND have a free
        #          next block before it counts as a SUMO-side stall (and triggers stall_report)
        # release_lag_s: a STOP option can legitimately outlive a freed block by up to
        #          MAX_HOLD_S (100 s); HELD-FREE only fires beyond this
        self.hold_s, self.stale_s, self.repeat_s = hold_s, stale_s, repeat_s
        self.stall_s, self.release_lag_s = stall_s, release_lag_s
        self.unheld_since, self.held_free_since, self.triggered = {}, {}, set()
        self.echo = echo_events
        self.log = open(log_path, "w")
        self.prev_res, self.prev_blk = {}, {}
        self.res_t, self.enter_t, self.leave_t = {}, {}, {}   # (vid, block) -> t
        self.res_seen = {}                                     # (block, vid) -> first t seen
        self.slow_since, self.last_flag = {}, {}

    # ------------------------------------------------------------------
    def _ev(self, t, msg):
        line = f"t={t:>6.0f}  {msg}"
        self.log.write(line + "\n")
        if self.echo:
            print(line)

    def _flag(self, t, key, msg):
        if t - self.last_flag.get(key, -1e9) >= self.repeat_s:
            self.last_flag[key] = t
            print(f"[TRACE t={t:.0f}] {msg}")

    # ------------------------------------------------------------------
    def step(self, t, active, states, bm, agent_stopped=frozenset(), active_reroutes=None):
        """Call once per step, right after block_manager.finish_step(...)."""
        active_reroutes = active_reroutes or {}
        act = set(active)
        res, blk = dict(bm.block_reservations), dict(bm.vehicle_block)

        # ---- running probes (diagnostic) ---------------------------------
        for pv in list(self.probes):
            n, orig_mode = self.probes[pv]
            if pv not in act:
                del self.probes[pv]
                continue
            print(f"[PROBE t={t:.0f}] {pv} v={traci.vehicle.getSpeed(pv):.2f} "
                  f"{traci.vehicle.getLaneID(pv)}@{traci.vehicle.getLanePosition(pv):.1f}")
            if n <= 1:
                traci.vehicle.setSpeedMode(pv, orig_mode)
                traci.vehicle.setSpeed(pv, -1)
                print(f"[PROBE t={t:.0f}] {pv} restored speed mode {orig_mode}")
                del self.probes[pv]
            else:
                traci.vehicle.setSpeed(pv, self.probe_speed)
                self.probes[pv] = (n - 1, orig_mode)

        # ---- events: reservations ----------------------------------------
        for b, v in res.items():
            if self.prev_res.get(b) != v:
                self._ev(t, f"RESERVE   {b:<40} by {v}"
                            + (f"  (was {self.prev_res[b]})" if b in self.prev_res else ""))
                self.res_t.setdefault((v, b), t)
            self.res_seen.setdefault((b, v), t)
        for b, v in self.prev_res.items():
            if b not in res:
                how = "entered" if blk.get(v) == b else "NOT entered (skipped/transferred/cleared)"
                self._ev(t, f"RES-DROP  {b:<40} by {v}  -> {how}")
        for key in [k for k in self.res_seen if res.get(k[0]) != k[1]]:
            del self.res_seen[key]

        # ---- events: occupancy -------------------------------------------
        for v, b in blk.items():
            if self.prev_blk.get(v) != b:
                self._ev(t, f"ENTER     {b:<40} {v}")
                self.enter_t.setdefault((v, b), t)
                if v in self.prev_blk:
                    self.leave_t.setdefault((v, self.prev_blk[v]), t)
        for v, b in self.prev_blk.items():
            if v not in blk:
                self.leave_t.setdefault((v, b), t)
                self._ev(t, f"LEAVE     {b:<40} {v}  (no longer in a block / finished)")
        self.prev_res, self.prev_blk = res, blk

        # ---- anomaly: reservations ---------------------------------------
        for b, v in res.items():
            if v not in act:
                self._flag(t, ("stale", b, v), f"STALE-RES  {b} reserved by inactive {v}")
            else:
                s = states.get(v)
                age = t - self.res_seen.get((b, v), t)
                if (s is not None and s.next_block != b and blk.get(v) != b
                        and v not in active_reroutes and age > self.stale_s):
                    self._flag(t, ("notwanted", b, v),
                               f"RES-NOT-WANTED  {b} reserved by {v} for {age:.0f}s, "
                               f"but {v}.next_block={s.next_block}, in block {blk.get(v)}")

        # ---- anomaly: holds / crawlers -----------------------------------
        dm = bm.disturbance_manager
        info = {}                                   # vid -> (v, held_py, dwelling)
        for vid in active:
            try:
                v = traci.vehicle.getSpeed(vid)
                dwelling = bool(traci.vehicle.getStopState(vid) & 1)
            except traci.TraCIException:
                continue
            s = states.get(vid)
            held_py = (vid in bm._held) or (vid in agent_stopped) or (s is not None and s.forced_held)
            info[vid] = (v, held_py, dwelling)
            if v < 0.1 and not dwelling:
                self.slow_since.setdefault(vid, t)
            else:
                self.slow_since.pop(vid, None)
            nb_free = s is None or s.next_block is None or s.next_block_free
            # timer 1: slow, NOT held by Python, next block free -> SUMO-side stall candidate
            if v < 0.1 and not dwelling and not held_py and nb_free:
                self.unheld_since.setdefault(vid, t)
            else:
                self.unheld_since.pop(vid, None)
                self.triggered.discard(vid)
            # timer 2: slow, held by Python, next block free -> hold outliving its reason
            if v < 0.1 and not dwelling and held_py and s is not None and s.next_block_free:
                self.held_free_since.setdefault(vid, t)
            else:
                self.held_free_since.pop(vid, None)

        def cause(vid):
            """(text, culprit vid or None, verdict) for why vid's next block is not enterable."""
            s = states.get(vid)
            nb = s.next_block if s else None
            if nb is None:
                return "no next block", None, "ok"
            occ, rsv = bm.block_occupancy.get(nb), bm.block_reservations.get(nb)
            if occ is not None and occ != vid:
                if occ not in act:
                    return f"{nb} occupied by INACTIVE {occ}", occ, "GHOST-OCC"
                real = bm.edge_to_block.get(traci.vehicle.getRoadID(occ))
                if real is not None and real != nb and not traci.vehicle.getRoadID(occ).startswith(":"):
                    return f"{nb} 'occupied' by {occ} but it is really on {real}", occ, "GHOST-OCC"
                return f"{nb} occupied by {occ}", occ, "ok"
            if rsv is not None and rsv != vid:
                if rsv not in act:
                    return f"{nb} reserved by INACTIVE {rsv}", rsv, "STALE-RES"
                rs = states.get(rsv)
                if rs is not None and rs.next_block != nb and bm.vehicle_block.get(rsv) != nb \
                        and rsv not in active_reroutes:
                    return f"{nb} reserved by {rsv} who wants {rs.next_block}", rsv, "RES-NOT-WANTED"
                return f"{nb} reserved by {rsv}", rsv, "ok"
            if dm is not None and dm.block_is_closed(nb, int(t)):
                return f"{nb} closed by disturbance", None, "ok"
            if t - self.held_free_since.get(vid, t) < self.release_lag_s:
                return f"{nb} is FREE (hold released <{self.release_lag_s:.0f}s ago, option lag)", None, "ok"
            return f"{nb} is FREE", None, "HELD-FREE"

        for vid, since in list(self.slow_since.items()):
            dur = t - since
            if dur < self.hold_s or vid not in info:
                continue
            _, held_py, _ = info[vid]
            if not held_py:
                continue          # unheld stalls are handled by timer 1 below
            # follow the wait chain to its root
            chain, cur, verdict, seen = [vid], vid, "ok", {vid}
            while True:
                text, nxt, vd = cause(cur)
                if vd != "ok":
                    verdict = vd
                    chain.append(f"[{text}]")
                    break
                if nxt is None or nxt in seen:
                    chain.append("[cycle]" if nxt in seen else f"[{text}]")
                    break
                seen.add(nxt)
                chain.append(nxt)
                if nxt not in info:
                    break
                nv, nheld, ndwell = info[nxt]
                if ndwell or nv >= 0.1:
                    chain.append(f"(root moving/dwelling v={nv:.1f})")
                    break
                if not nheld and (t - self.unheld_since.get(nxt, t)) >= self.stall_s:
                    verdict = "SLOW-NOT-HELD"
                    chain.append("(root SLOW, NOT HELD by Python)")
                    break
                cur = nxt
            if verdict != "ok" or dur > 4 * self.hold_s:
                self._flag(t, ("hold", vid, verdict),
                           f"{verdict if verdict != 'ok' else 'LONG-HOLD'}  {vid} held {dur:.0f}s: "
                           + " -> ".join(chain))

        # ---- timer 1: SUMO-side stalls -----------------------------------
        newly = []
        for vid, since in self.unheld_since.items():
            if t - since >= self.stall_s and vid not in self.triggered:
                self.triggered.add(vid)
                newly.append(vid)
                lane = traci.vehicle.getLaneID(vid)
                pos = traci.vehicle.getLanePosition(vid)
                print(f"[TRACE t={t:.0f}] SLOW-NOT-HELD  {vid} stopped {t - since:.0f}s, "
                      f"no Python hold, next block free (lane={lane}@{pos:.1f})")
                if self.probe and not self.probes and traci.vehicle.getLeader(vid, 150) is None:
                    orig = traci.vehicle.getSpeedMode(vid)
                    traci.vehicle.setSpeedMode(vid, 0)
                    traci.vehicle.setSpeed(vid, self.probe_speed)
                    self.probes[vid] = (self.probe_steps, orig)
                    print(f"[PROBE t={t:.0f}] {vid}: speed mode {orig} -> 0, commanding {self.probe_speed} m/s "
                          f"for {self.probe_steps}s")
        return newly

    # ------------------------------------------------------------------
    def stall_report(self, t, vids, states, bm, act, agent_stopped=frozenset(), active_reroutes=None):
        """Call with the list returned by step(). Prints, for each stalled vehicle: SUMO leader,
        next links, every vehicle standing on an internal lane, and a wait-graph cycle check that
        mixes Python edges (block occupant/reservation) with SUMO edges (car-following leader)."""
        active_reroutes = active_reroutes or {}
        print(f"\n=== STALL REPORT t={t:.0f}  stalled (unheld, slow, next block free): {vids} ===")
        for vid in vids:
            try:
                lead = traci.vehicle.getLeader(vid, 300)
                print(f"  {vid}: lane={traci.vehicle.getLaneID(vid)}@{traci.vehicle.getLanePosition(vid):.1f} "
                      f"SUMO leader<=300m={lead}")
                print(f"     nextLinks={traci.vehicle.getNextLinks(vid)}")
            except traci.TraCIException as e:
                print(f"  {vid}: query failed ({e})")
        print("  standing on internal lanes (v<0.1):")
        for lane in traci.lane.getIDList():
            if lane.startswith(":"):
                for v in traci.lane.getLastStepVehicleIDs(lane):
                    if traci.vehicle.getSpeed(v) < 0.1:
                        py = (v in bm._held) or (v in agent_stopped) or states[v].forced_held if v in states else False
                        print(f"     {v:<36} {lane}@{traci.vehicle.getLanePosition(v):.1f} "
                              f"python_hold={py} unheld_for={t - self.unheld_since.get(v, t):.0f}s")
        # mixed wait graph
        edges = {}
        for v in act:
            out = []
            s = states.get(v)
            if s is not None and s.next_block is not None and not s.next_block_free:
                occ, rsv = bm.block_occupancy.get(s.next_block), bm.block_reservations.get(s.next_block)
                tgt = occ if (occ is not None and occ != v) else (rsv if rsv not in (None, v) else None)
                if tgt is not None:
                    out.append((tgt, "PY"))
            try:
                if traci.vehicle.getSpeed(v) < 0.1:
                    lead = traci.vehicle.getLeader(v, 300)
                    if lead:
                        out.append((lead[0], "SUMO"))
            except traci.TraCIException:
                pass
            edges[v] = out
        cycles, state_ = [], {}
        def dfs(v, path):
            state_[v] = 1
            for tgt, kind in edges.get(v, []):
                if state_.get(tgt) == 1:
                    i = [p[0] for p in path].index(tgt) if tgt in [p[0] for p in path] else 0
                    cycles.append(path[i:] + [(v, kind), (tgt, "")])
                elif state_.get(tgt) is None and tgt in edges:
                    dfs(tgt, path + [(v, kind)])
            state_[v] = 2
        for v in edges:
            if state_.get(v) is None:
                dfs(v, [])
        if cycles:
            for c in cycles:
                print("  WAIT CYCLE: " + " -> ".join(f"{n}[{k}]" if k else n for n, k in c))
        else:
            print("  wait cycles (Python+SUMO edges): none")
        print()

    # ------------------------------------------------------------------
    def report(self, t_end, min_wait=60, top=30):
        """End-of-episode table: reserve -> enter wait per (vehicle, block)."""
        rows = []
        for (v, b), tr in self.res_t.items():
            te = self.enter_t.get((v, b))
            wait = (te if te is not None else t_end) - tr
            tl = self.leave_t.get((v, b))
            occ = None if te is None else (tl if tl is not None else t_end) - te
            if wait >= min_wait or te is None:
                rows.append((wait, v, b, tr, te, occ))
        rows.sort(reverse=True)
        print(f"\n=== reserve -> enter waits >= {min_wait}s or never entered (top {top}) ===")
        print(f"{'wait':>7}  {'vehicle':<36} {'block':<38} {'reserved':>8} {'entered':>8} {'occupied':>8}")
        for wait, v, b, tr, te, occ in rows[:top]:
            print(f"{wait:7.0f}  {v:<36} {b:<38} {tr:8.0f} "
                  f"{('never' if te is None else f'{te:.0f}'):>8} {('-' if occ is None else f'{occ:.0f}'):>8}")
        self.log.flush()