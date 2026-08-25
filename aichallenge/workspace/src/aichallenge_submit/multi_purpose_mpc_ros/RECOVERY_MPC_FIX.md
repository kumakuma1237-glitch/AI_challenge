# MPC recovery robustness patch

Modified files:

- `multi_purpose_mpc_ros/core/MPC.py`
- `multi_purpose_mpc_ros/mpc_controller.py`

Main fixes:

1. A zero steering prediction is no longer treated as an infeasible OSQP solution.
2. OSQP success is checked using solver status and finite decision variables.
3. Retry attempts no longer mutate `model.wp_id`.
4. Relaxed path-bound retries copy NumPy bounds instead of permanently modifying path constraints.
5. Failed MPC cycles return a bounded finite fallback command, keeping `nominal_control_cmd` alive.
6. External reverse motion is detected. When reverse ends, stale MPC warm-start state is reset and MPC is solved from the recovered pose.
7. Dynamic trajectory replacement now updates `self._reference_path` and the car/MPC consistently.
8. Slow/fallback MPC cycles are logged for diagnosis without imposing a global solver time limit.

No global OSQP 50 ms time limit is used.
