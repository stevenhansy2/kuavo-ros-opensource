import os
import sys
import time
import math

current_dir = os.path.dirname(os.path.abspath(__file__))
data_challenge_simulator_dir = os.path.dirname(current_dir)
if data_challenge_simulator_dir not in sys.path:
    sys.path.insert(0, data_challenge_simulator_dir)

from kuavo_humanoid_sdk import KuavoSDK, KuavoRobot, KuavoRobotState
from utils.gripper_controller import GripperController
from utils.trajectory_controller import TrajectoryController
from utils.object_pos import ObjectPose
from utils.utils import Utils


def move_left_to(robot, robot_state, traj_ctrl, q_start_deg, pos_world, quat_world, num=30):
    left_q, _ = Utils.compute_pose(
        robot,
        robot_state,
        mode="left",
        pos_left=pos_world,
        quat_left=quat_world,
    )
    curr_q = robot_state.arm_joint_state().position
    right_q = list(curr_q[7:14])
    q_target = left_q + right_q
    q_target_deg = [math.degrees(x) for x in q_target]
    if len(q_start_deg) == 7:
        q_start_deg = q_start_deg + [math.degrees(x) for x in curr_q[7:14]]
    q_list = Utils.interpolate_joint_trajectory(q_target_deg, q_start_deg, num=num)
    traj_ctrl.execute_trajectory(q_list, sleep_time=0.02)
    return q_target_deg


def safe_move_left_to(robot, robot_state, traj_ctrl, q_start_deg, pos_world, num=30):
    z_offsets = [0.0, 0.03, -0.02]
    last_err = None
    for dz in z_offsets:
        curr_q = robot_state.arm_joint_state().position
        l_pose, _ = robot.arm_fk(curr_q)
        pos_try = [pos_world[0], pos_world[1], pos_world[2] + dz]
        try:
            return move_left_to(
                robot, robot_state, traj_ctrl, q_start_deg, pos_try, l_pose.orientation, num=num
            )
        except Exception as e:
            last_err = e
            time.sleep(0.05)
    raise last_err


def rotate_left_wrist(traj_ctrl, q_start_deg, delta_deg, steps=10):
    q_target = list(q_start_deg)
    q_target[6] += delta_deg
    if q_target[6] > 180:
        q_target[6] -= 360
    elif q_target[6] < -180:
        q_target[6] += 360
    q_list = Utils.interpolate_joint_trajectory(q_target, q_start_deg, num=steps)
    traj_ctrl.execute_trajectory(q_list, sleep_time=0.02)
    return q_target


def main():
    if not KuavoSDK().Init(options=KuavoSDK.Options.WithIK):
        print("Init KuavoSDK failed, exit!")
        return

    robot = KuavoRobot()
    robot_state = KuavoRobotState()
    gripper_ctrl = GripperController()
    traj_ctrl = TrajectoryController(robot)
    obj_pos = ObjectPose()

    wrench_pos = obj_pos.wait_for_position("wrench_tool", timeout=5.0)
    screw_pos = obj_pos.wait_for_position("screw", timeout=5.0)
    if wrench_pos is None or screw_pos is None:
        print("Failed to get wrench/screw position, exit.")
        return

    try:
        robot.control_head(yaw=0, pitch=math.radians(12))

        q_pre = [0, 0, 0, -90, -90, 0, 0, 0, 0, 0, 0, 90, 0, 0]
        traj_ctrl.execute_trajectory(Utils.interpolate_joint_trajectory(q_pre, num=20), sleep_time=0.02)
        time.sleep(0.5)

        q_tuck = [-10, 10, -20, -110, -80, 10, 0, 0, 0, 0, 0, 90, 0, 0]
        traj_ctrl.execute_trajectory(Utils.interpolate_joint_trajectory(q_tuck, q_pre, num=20), sleep_time=0.02)
        time.sleep(0.3)

        gripper_ctrl.control_left_gripper(0)
        time.sleep(0.3)

        approach_wrench_high = [wrench_pos[0], wrench_pos[1], wrench_pos[2] + 0.30]
        q_deg = safe_move_left_to(robot, robot_state, traj_ctrl, q_pre, approach_wrench_high, num=30)
        time.sleep(0.2)

        approach_wrench = [wrench_pos[0], wrench_pos[1], wrench_pos[2] + 0.10]
        q_deg = safe_move_left_to(robot, robot_state, traj_ctrl, q_deg, approach_wrench, num=20)
        time.sleep(0.3)

        grasp_wrench = [wrench_pos[0], wrench_pos[1], wrench_pos[2] + 0.0]
        q_deg = safe_move_left_to(robot, robot_state, traj_ctrl, q_deg, grasp_wrench, num=20)
        time.sleep(0.2)
        gripper_ctrl.control_left_gripper(140)
        time.sleep(0.4)

        lift_wrench = [wrench_pos[0], wrench_pos[1], wrench_pos[2] + 0.16]
        q_deg = safe_move_left_to(robot, robot_state, traj_ctrl, q_deg, lift_wrench, num=20)
        time.sleep(0.3)

        detour_up = [lift_wrench[0], lift_wrench[1], lift_wrench[2] + 0.08]
        q_deg = safe_move_left_to(robot, robot_state, traj_ctrl, q_deg, detour_up, num=20)
        time.sleep(0.2)

        detour_far = [lift_wrench[0] + 0.18, lift_wrench[1], detour_up[2]]
        q_deg = safe_move_left_to(robot, robot_state, traj_ctrl, q_deg, detour_far, num=20)
        time.sleep(0.2)

        approach_screw = [screw_pos[0] + 0.15, screw_pos[1], screw_pos[2] + 0.08]
        q_deg = safe_move_left_to(robot, robot_state, traj_ctrl, q_deg, approach_screw, num=30)
        time.sleep(0.3)

        engage_screw = [screw_pos[0] + 0.15, screw_pos[1], screw_pos[2] + 0.02]
        q_deg = safe_move_left_to(robot, robot_state, traj_ctrl, q_deg, engage_screw, num=20)
        time.sleep(0.3)

        for _ in range(6):
            q_deg = rotate_left_wrist(traj_ctrl, q_deg, delta_deg=30, steps=12)
            time.sleep(0.1)

        lift_after = [screw_pos[0], screw_pos[1], screw_pos[2] + 0.08]
        q_deg = safe_move_left_to(robot, robot_state, traj_ctrl, q_deg, lift_after, num=20)
        time.sleep(0.3)
        gripper_ctrl.control_left_gripper(0)
        time.sleep(0.3)

        traj_ctrl.execute_trajectory(Utils.interpolate_joint_trajectory(q_pre, q_deg, num=20), sleep_time=0.02)

    except KeyboardInterrupt:
        print("\n程序被用户中断")
    except Exception as e:
        print(f"程序执行出错: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print("正在停止控制器...")
        gripper_ctrl.stop()
        traj_ctrl.stop()
        print("控制器已停止")


if __name__ == "__main__":
    main()
