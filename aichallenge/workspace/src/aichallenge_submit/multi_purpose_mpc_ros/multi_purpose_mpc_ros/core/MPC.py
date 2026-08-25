from typing import Tuple, Optional
import numpy as np
import osqp
from scipy import sparse
import matplotlib.pyplot as plt

# Colors
PREDICTION = '#BA4A00'

##################
# MPC Controller #
##################

class MPC:
    def __init__(self, model, N, Q, R, QN, StateConstraints, InputConstraints,
                 ay_max, max_steering_rate, wp_id_offset, use_obstacle_avoidance, use_path_constraints_topic, use_max_kappa_pred=True):
        """
        Constructor for the Model Predictive Controller.
        :param model: bicycle model object to be controlled
        :param N: time horizon | int
        :param Q: state cost matrix
        :param R: input cost matrix
        :param QN: final state cost matrix
        :param StateConstraints: dictionary of state constraints
        :param InputConstraints: dictionary of input constraints
        :param ay_max: maximum allowed lateral acceleration in curves
        :param wp_id_offset: offset for waypoint id to consider control delay
        :param use_obstacle_avoidance: flag to enable obstacle avoidance
        :param use_path_constraints_topic: flag to use path constraints from topic
        :param max_steering_rate: maximum allowed steering rate in rad/s
        """
        # 既存の初期化パラメータ
        self.N = N
        self.Q = Q
        self.R = R
        self.QN = QN
        self.wp_id_offset = wp_id_offset
        self.use_obstacle_avoidance = use_obstacle_avoidance
        self.use_path_constraints_topic = use_path_constraints_topic
        self.model = model
        self.nx = self.model.n_states
        self.nu = 2
        self.state_constraints = StateConstraints
        self.input_constraints = InputConstraints
        self.ay_max = ay_max

        # 追加: ステアリングレート制限関連のパラメータ
        self.max_steering_rate = max_steering_rate
        self.previous_steering = 0.0  # 前回のステア角

        # 追加: ay_maxによる速度制限の方式切り替え
        self.use_max_kappa_pred = use_max_kappa_pred
        # 既存の初期化
        self.current_prediction = None
        self.infeasibility_counter = 0
        self.last_solved_wp_id = 0
        self.current_control = np.zeros((self.nu*self.N))
        self.optimizer = osqp.OSQP()
        self.last_solution_valid = False
        self.last_failure_reason = "not solved yet"

        if not self.use_obstacle_avoidance:
            self.model.reference_path.update_simple_path_constraints(
                N,
                self.model.safety_margin)

    def update_v_max(self, v_max: float):
        self.input_constraints['umax'][0] = v_max

    def update_ay_max(self, ay_max: float):
        self.ay_max = ay_max

    def update_wp_id_offset(self, wp_id_offset: int):
        self.wp_id_offset = wp_id_offset

    def update_Q(self, Q: np.ndarray):
        self.Q = Q

    def update_R(self, R: np.ndarray):
        self.R = R

    def update_QN(self, QN: np.ndarray):
        self.QN = QN

    def _init_problem(self, N, safety_margin, solve_wp_id):
        """
        Initialize optimization problem for current time step with steering rate constraints.
        """
        # 既存の制約設定
        umin = self.input_constraints['umin']
        umax = self.input_constraints['umax']
        xmin = self.state_constraints['xmin']
        xmax = self.state_constraints['xmax']

        # Precompute common terms
        nx_N = self.nx * (N + 1)
        nu_N = self.nu * N

        # LTV System Matrices
        A = np.zeros((nx_N, nx_N))
        B = np.zeros((nx_N, nu_N))

        # Reference vector
        ur = np.zeros(nu_N)
        xr = np.zeros(nx_N)
        uq = np.zeros(N * self.nx)

        # Dynamic constraints
        xmin_dyn = np.kron(np.ones(N + 1), xmin)
        xmax_dyn = np.kron(np.ones(N + 1), xmax)
        umax_dyn = np.kron(np.ones(N), umax)

        # Get curvature predictions
        kappa_pred = np.tan(np.append(np.array(self.current_control[3::self.nu]), self.current_control[-1])) / self.model.length

        # Consider control delay WITHOUT mutating model.wp_id.
        #
        # The previous implementation incremented self.model.wp_id here.
        # _init_problem() can be called multiple times in one control cycle
        # while relaxing constraints, so the reference point could jump
        # forward by wp_id_offset on every retry. Keep the measured nearest
        # waypoint untouched and use a local solve start index instead.
        # solve_wp_id already includes wp_id_offset and is clamped by
        # get_control() for non-circular paths.

        # Iterate over horizon
        for n in range(N):
            # Get waypoint information
            current_waypoint = self.model.reference_path.get_waypoint(solve_wp_id + n)
            next_waypoint = self.model.reference_path.get_waypoint(solve_wp_id + n + 1)
            delta_s = next_waypoint - current_waypoint
            kappa_ref = current_waypoint.kappa

            # Clip reference velocity
            v_ref = np.clip(current_waypoint.v_ref, self.input_constraints['umin'][0], self.input_constraints['umax'][0])

            # Compute LTV matrices
            f, A_lin, B_lin = self.model.linearize(v_ref, kappa_ref, delta_s)
            A[(n+1) * self.nx: (n+2)*self.nx, n * self.nx:(n+1)*self.nx] = A_lin
            B[(n+1) * self.nx: (n+2)*self.nx, n * self.nu:(n+1)*self.nu] = B_lin

            # Set reference
            ur[n*self.nu:(n+1)*self.nu] = [v_ref, kappa_ref]
            uq[n * self.nx:(n+1)*self.nx] = B_lin.dot([v_ref, kappa_ref]) - f

            # Constrain maximum speed based on curvature
            if self.use_max_kappa_pred:
                max_kappa_pred = np.max(np.abs(kappa_pred[n:]))
                vmax_dyn = np.sqrt(self.ay_max / (np.abs(max_kappa_pred) + 1e-12))
            else:
                vmax_dyn = np.sqrt(self.ay_max / (np.abs(kappa_pred[n]) + 1e-12))
            umax_dyn[self.nu*n] = min(vmax_dyn, umax_dyn[self.nu*n])

        # Update path constraints
        if self.use_obstacle_avoidance and not self.use_path_constraints_topic:
            ub, lb, _ = self.model.reference_path.update_path_constraints(
                solve_wp_id + 1,
                [self.model.temporal_state.x, self.model.temporal_state.y, self.model.temporal_state.psi],
                N, self.model.length, self.model.width, safety_margin)
        else:
            # ▼ もし path_constraints が None なら即座に生成するガードを追加
            if self.model.reference_path.path_constraints is None:
                self.model.reference_path.update_simple_path_constraints(N, safety_margin)
            ref_wp_id = (solve_wp_id + 1) % len(self.model.reference_path.path_constraints[0])

            # Copy the bounds before relaxing them. Indexing a NumPy array
            # returns a view; modifying that view would permanently corrupt
            # reference_path.path_constraints across future MPC cycles.
            ub = self.model.reference_path.path_constraints[0][ref_wp_id].copy()
            lb = self.model.reference_path.path_constraints[1][ref_wp_id].copy()
            self.model.reference_path.border_cells.current_wp_id = ref_wp_id

            # Update safety margin if provided as argument and different from current value
            if self.model.safety_margin != safety_margin:
                safety_margin_diff = safety_margin - self.model.safety_margin
                ub -= safety_margin_diff
                lb += safety_margin_diff

                infeasible_index = ub < lb
                ub[infeasible_index] = 0.0
                lb[infeasible_index] = 0.0

        # Update dynamic state constraints
        xmin_dyn[0] = xmax_dyn[0] = self.model.spatial_state.e_y
        xmin_dyn[self.nx::self.nx] = lb
        xmax_dyn[self.nx::self.nx] = ub
        xr[self.nx::self.nx] = (lb + ub) / 2

        # Get equality matrix
        Ax = sparse.kron(sparse.eye(N + 1), -sparse.eye(self.nx)) + sparse.csc_matrix(A)
        Bu = sparse.csc_matrix(B)
        Aeq = sparse.hstack([Ax, Bu])

        # ステアリングレート制約の行列を構築
        n_rate_constraints = N - 1
        steering_rate_matrix = np.zeros((n_rate_constraints, nx_N + nu_N))

        # ステアリングレート制約の行列を設定
        for i in range(n_rate_constraints):
            # 連続する制御入力間の差分に対する係数を設定
            steering_rate_matrix[i, nx_N + self.nu*i + 1] = -1  # 現在のステア角
            steering_rate_matrix[i, nx_N + self.nu*(i+1) + 1] = 1  # 次のステア角

        # 制約行列の結合
        A_inequality = sparse.vstack([
            sparse.eye(nx_N + nu_N),  # 状態と入力の基本的な制約
            sparse.csc_matrix(steering_rate_matrix)  # ステアリングレート制約
        ])

        # 完全な制約行列
        A_full = sparse.vstack([Aeq, A_inequality], format='csc')

        # 境界制約の構築
        x0 = np.array(self.model.spatial_state[:])
        leq = np.hstack([-x0, uq])
        ueq = leq

        # 入力と状態の制約境界
        lineq_basic = np.hstack([xmin_dyn, np.kron(np.ones(N), umin)])
        uineq_basic = np.hstack([xmax_dyn, umax_dyn])

        # ステアリングレート制約の境界
        max_delta_change = self.max_steering_rate * self.model.Ts
        lineq_rate = -max_delta_change * np.ones(n_rate_constraints)
        uineq_rate = max_delta_change * np.ones(n_rate_constraints)

        # 全ての境界を結合
        l = np.hstack([leq, lineq_basic, lineq_rate])
        u = np.hstack([ueq, uineq_basic, uineq_rate])

        # コスト行列
        P = sparse.block_diag([
            sparse.kron(sparse.eye(N), self.Q),
            self.QN,
            sparse.kron(sparse.eye(N), self.R)
        ], format='csc')

        q = np.hstack([
            -np.tile(np.diag(self.Q.toarray()), N) * xr[:-self.nx],
            -self.QN.dot(xr[-self.nx:]),
            -np.tile(np.diag(self.R.toarray()), N) * ur
        ])

        # オプティマイザの設定
        self.optimizer = osqp.OSQP()
        self.optimizer.setup(P=P, q=q, A=A_full, l=l, u=u, verbose=False)

    @staticmethod
    def _solution_is_valid(dec, expected_min_size: int) -> bool:
        """Return True only for a finite OSQP solved solution."""
        if dec is None or getattr(dec, "x", None) is None:
            return False

        info = getattr(dec, "info", None)
        status = str(getattr(info, "status", "")).lower()

        # Accept OSQP's normal solved states, including "solved inaccurate".
        if not status.startswith("solved"):
            return False

        x = np.asarray(dec.x)
        if x.size < expected_min_size:
            return False

        return bool(np.all(np.isfinite(x)))

    def _fallback_control(self) -> Tuple[np.ndarray, float]:
        """Return a bounded command when one MPC cycle cannot be solved.

        Keeping a finite nominal command is important for the external stuck
        recovery controller: the MPC node must not disappear or stop
        publishing just because one optimization cycle is infeasible.
        """
        try:
            v_ref = float(self.model.current_waypoint.v_ref)
        except (TypeError, ValueError, AttributeError):
            v_ref = 1.0

        v_ref = float(np.clip(
            v_ref,
            self.input_constraints['umin'][0],
            self.input_constraints['umax'][0]))

        # Prefer the previous solved speed if one exists; otherwise use the
        # current reference speed. Keep it deliberately slow. A 1.0 m/s cap
        # preserves a forward intention for stuck recovery without a large
        # command jump after an infeasible MPC cycle.
        previous_v = 0.0
        if self.current_control.size >= 1 and np.isfinite(self.current_control[0]):
            previous_v = float(self.current_control[0])

        fallback_source_v = previous_v if previous_v > 0.1 else v_ref
        fallback_v = float(np.clip(
            fallback_source_v,
            self.input_constraints['umin'][0],
            min(1.0, self.input_constraints['umax'][0])))

        fallback_delta = float(np.clip(
            self.previous_steering,
            -np.arctan(self.input_constraints['umax'][1] * self.model.length),
            np.arctan(self.input_constraints['umax'][1] * self.model.length)))

        u = np.array([fallback_v, fallback_delta], dtype=float)
        return u, abs(fallback_delta)

    def reset_after_external_motion(self) -> None:
        """Discard stale MPC warm-start state after external reverse motion."""
        self.current_prediction = None
        self.infeasibility_counter = 0
        self.current_control = np.zeros((self.nu * self.N))
        self.previous_steering = 0.0
        self.optimizer = osqp.OSQP()
        self.last_solution_valid = False
        self.last_failure_reason = "reset after external motion"

    def get_control(self) -> Tuple[np.ndarray, float]:
        """Get the control signal for the current vehicle pose.

        Robustness changes compared with the original implementation:
        - zero steering is treated as a valid solution;
        - OSQP status/finite values determine success;
        - reference waypoint is never mutated by retry attempts;
        - safety-margin relaxation cannot mutate stored path constraints;
        - failures return a finite fallback instead of killing publishing.
        """
        nx = self.nx
        nu = self.nu

        self.model.get_current_waypoint()
        base_wp_id = self.model.wp_id

        if self.model.reference_path.circular:
            solve_wp_id = base_wp_id + self.wp_id_offset
            N = self.N
        else:
            # Keep enough room for current_waypoint + next_waypoint.
            solve_wp_id = min(
                base_wp_id + self.wp_id_offset,
                self.model.reference_path.n_waypoints - 2)
            N = min(
                self.N,
                self.model.reference_path.n_waypoints - solve_wp_id - 1)

        # The problem formulation needs at least two horizon samples because
        # it creates N-1 steering-rate constraints and uses a next waypoint.
        if N < 2:
            self.infeasibility_counter += 1
            self.last_solution_valid = False
            self.last_failure_reason = f"horizon too short: N={N}"
            return self._fallback_control()

        self.model.spatial_state = self.model.t2s(
            reference_state=self.model.temporal_state,
            reference_waypoint=self.model.current_waypoint)

        # Retry only when OSQP actually reports an unsolved/invalid problem.
        # The old code retried whenever any predicted steering value was zero,
        # which is perfectly normal on a straight and caused up to six solves
        # per control cycle.
        safety_margins = [
            self.model.safety_margin,
            self.model.safety_margin * 0.8,
            self.model.safety_margin * 0.6,
            self.model.safety_margin * 0.4,
            self.model.safety_margin * 0.2,
            0.0,
        ]

        dec = None
        solved_margin: Optional[float] = None
        last_error = "OSQP did not return a solved status"

        expected_decision_size = (N + 1) * nx + N * nu

        for margin in safety_margins:
            try:
                self._init_problem(N, margin, solve_wp_id)
                candidate = self.optimizer.solve()
            except (TypeError, ValueError, RuntimeError, IndexError, FloatingPointError) as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                continue

            if self._solution_is_valid(candidate, expected_decision_size):
                dec = candidate
                solved_margin = margin
                break

            status = str(getattr(getattr(candidate, "info", None), "status", "unknown"))
            last_error = f"OSQP status={status}"

        if dec is None:
            self.infeasibility_counter += 1
            self.last_solution_valid = False
            self.last_failure_reason = last_error
            return self._fallback_control()

        control_signals = np.asarray(dec.x[-N * nu:], dtype=float).copy()

        # OSQP optimizes curvature-like steering input; convert to tire angle.
        control_signals[1::2] = np.arctan(
            control_signals[1::2] * self.model.length)

        v = float(control_signals[0])
        delta = float(control_signals[1])

        # Apply steering-rate limit to the command actually sent this cycle.
        max_delta_change = self.max_steering_rate * self.model.Ts
        delta = float(np.clip(
            delta,
            self.previous_steering - max_delta_change,
            self.previous_steering + max_delta_change))
        self.previous_steering = delta

        self.current_control = control_signals

        x = np.reshape(dec.x[:(N + 1) * nx], (N + 1, nx))
        prediction_wp_id = solve_wp_id
        self.current_prediction = self.update_prediction(
            x, N, start_wp_id=prediction_wp_id)

        u = np.array([v, delta], dtype=float)

        prediction_deltas = control_signals[1:max(2, len(control_signals) // 3 * 2):2]
        if prediction_deltas.size > 0:
            max_delta = float(np.max(np.abs(prediction_deltas)))
        else:
            max_delta = abs(delta)

        if self.infeasibility_counter > 0:
            print(
                f"Problem solved after {self.infeasibility_counter} failed iterations; "
                f"safety_margin={solved_margin:.3f}")

        self.infeasibility_counter = 0
        self.last_solved_wp_id = base_wp_id
        self.last_solution_valid = True
        self.last_failure_reason = ""

        return u, max_delta

    def update_prediction(self, spatial_state_prediction, N, start_wp_id=None):
        """
        Transform the predicted states to predicted x and y coordinates.
        Mainly for visualization purposes.
        :param spatial_state_prediction: list of predicted state variables
        :return: lists of predicted x and y coordinates
        """

        # Containers for x and y coordinates of predicted states
        x_pred, y_pred = [], []

        if start_wp_id is None:
            start_wp_id = self.model.wp_id

        # Iterate over prediction horizon
        for n in range(2, N):
            # Get associated waypoint
            associated_waypoint = self.model.reference_path.\
                get_waypoint(start_wp_id + n)
            # Transform predicted spatial state to temporal state
            predicted_temporal_state = self.model.s2t(associated_waypoint,
                                            spatial_state_prediction[n, :])

            # Save predicted coordinates in world coordinate frame
            x_pred.append(predicted_temporal_state.x)
            y_pred.append(predicted_temporal_state.y)

        return x_pred, y_pred

    def show_prediction(self, ax):
        """
        Display predicted car trajectory on the provided axis.
        :param ax: Matplotlib axis object to plot on
        """

        if self.current_prediction is not None:
            # ax.scatter(self.current_prediction[0], self.current_prediction[1],
            #            c=PREDICTION, s=5)
            ax.plot(self.current_prediction[0], self.current_prediction[1], c=PREDICTION)
