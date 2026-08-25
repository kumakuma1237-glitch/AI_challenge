#!/bin/bash
set -e

# ROS 2 workspace を読み込む
source /aichallenge/workspace/install/setup.bash

# MPC用Python仮想環境を有効化
source "$(ros2 pkg prefix multi_purpose_mpc_ros)/.venv/bin/activate"

# MPC本体を起動
exec python3 "$(ros2 pkg prefix multi_purpose_mpc_ros)/lib/multi_purpose_mpc_ros/mpc_controller" "$@"