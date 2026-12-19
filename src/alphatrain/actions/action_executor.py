import traci
from alphatrain.actions.actions import Action
from alphatrain.sim.block_manager import ActionMask, VehicleSafetyState
from alphatrain.sim.helper_functions import apply_reroute, apply_platform_swap, apply_overtake
#Should this function be kept?
def decide_and_execute(vid, safety_state, obs_vec, global_state_t,
                        policy_fn, action_selector, executor):
    """action_selector: sample_RL_action (training) or select_RL_action (eval)."""
    logits, value = policy_fn(obs_vec, global_state_t)
    result = action_selector(logits, safety_state.action_mask)
    action_idx, logprob = result if isinstance(result, tuple) else (result, None)

    action = Action(action_idx)
    executor.execute(vid, action, safety_state)
    return action_idx, value, logprob

class ActionExecutor:
    def __init__(self, context_static: dict, context_dynamic: dict):
        self.ctx_static = context_static
        self.ctx_dynamic = context_dynamic

    def execute(self, vid: str, action: Action, safety_state:VehicleSafetyState):
        # ---- SAFETY CHECK ----
        if not self._is_valid(action, safety_state.action_mask):
            raise RuntimeError(f"Invalid action {action} for {vid}")

        # ---- APPLY ACTION ----
        if action == Action.STOP:
            pass

        elif action == Action.PROCEED:
            # Release to SUMO control
            pass

        elif action == Action.OVERTAKE:
            apply_overtake(vid, 
                self.ctx_dynamic["vehicle_edge_index"][vid], 
                self.ctx_static["route_edges"], 
                self.ctx_static["route_to_crossover"],
                self.ctx_static["crossover_to_landing"], 
                self.ctx_static["edge_to_block"],
                self.ctx_dynamic["timetable"], 
                self.ctx_dynamic["block_manager"],
                self.ctx_dynamic["active_reroutes"], 
                safety_state)
        elif action == Action.LET_PASS:
            apply_reroute(
                vid,
                safety_state.reroute_type,
                self.ctx_dynamic["vehicle_edge_index"][vid],
                self.ctx_static["route_edges"],
                self.ctx_static["route_to_crossover"],
                self.ctx_static["crossover_to_landing"],
                self.ctx_static["edge_to_block"],
                self.ctx_dynamic["timetable"],
                self.ctx_dynamic["block_manager"],
                self.ctx_dynamic["active_reroutes"], 
                self.ctx_dynamic["conflicts"],
            )
        elif action == Action.PLATFORM_SWAP:
            apply_platform_swap(vid,
                self.ctx_dynamic["vehicle_edge_index"][vid],
                self.ctx_static["route_edges"],
                safety_state.platform_swap_candidate[1],
                self.ctx_static["edge_to_block"],
                self.ctx_dynamic["timetable"],
                self.ctx_dynamic["block_manager"],
                self.ctx_dynamic["active_reroutes"],
                self.ctx_static["edge_to_stop"],
                self.ctx_static["vehicle_stop_queue"],
            )

    def _is_valid(self, action: Action, mask: ActionMask):
        if action == Action.STOP:
            return bool(mask & ActionMask.STOP)
        elif action == Action.PROCEED:
            return bool(mask & ActionMask.PROCEED)
        elif action == Action.OVERTAKE:
            return bool(mask & ActionMask.OVERTAKE)
        elif action == Action.LET_PASS:
            return bool(mask & ActionMask.LET_PASS)
        elif action == Action.PLATFORM_SWAP:
            return bool(mask & ActionMask.PLATFORM_SWAP)
        return False