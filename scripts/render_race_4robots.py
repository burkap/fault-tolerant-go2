"""Fair 4-robot side-by-side race in ONE shared Isaac Lab environment (num_envs=4),
filmed from an elevated 3/4 camera angle with synchronized 4-panel live telemetry below:
  Lane 0 (far left):   NOMINAL (No FT)
  Lane 1 (mid-left):   HOU-7HEAD FullCov
  Lane 2 (mid-right):  HEALTHNET FullCov (strongest supervised baseline!)
  Lane 3 (far right):  OURS (M2+EG2+FiLM — unified flagship!)
"""
import argparse
import os
import re
import subprocess
import sys

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import gymnasium as gym  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from tensordict import TensorDict  # noqa: E402
from isaaclab.app import launch_simulation  # noqa: E402

import e01_env as E  # noqa: E402
from e01_train import resolve_cfgs, latest_ckpt, apply_run_cfg, task_id, HealthNet  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, handle_deprecated_rsl_rl_cfg, check_rsl_rl_version  # noqa: E402
from isaaclab_visualizers.newton.newton_visualizer_cfg import NewtonGLVisualizerCfg  # noqa: E402
from hou_model import HouModel  # noqa: E402
from rsl_rl.models.mlp_model import MLPModel  # noqa: E402

W, H, PLOT_H, FPS = 1280, 720, 180, 25
TOT_H = H + PLOT_H
ONSET, SECONDS, VX = 2.0, 9.0, 1.0


def font(s):
    for f in ("arialbd.ttf", "arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, s)
        except OSError:
            continue
    return ImageFont.load_default()


def project(viz, xyz, w, h):
    cam = viz._viewer.camera
    V = np.asarray(cam.get_view_matrix(), dtype=np.float64).reshape(4, 4).T
    P = np.asarray(cam.get_projection_matrix(), dtype=np.float64).reshape(4, 4).T
    c = P @ V @ np.array([xyz[0], xyz[1], xyz[2], 1.0])
    if c[3] <= 1e-6:
        return None
    ndc = c[:3] / c[3]
    return (ndc[0] * .5 + .5) * w, (1 - (ndc[1] * .5 + .5)) * h


def draw_telemetry_strip_4(hist, cur_t, fault, leg_name, labels, fell_at, FS, FT):
    """Draw 4 side-by-side live telemetry panels (Nominal | Hou-7Head | HealthNet | Ours+FiLM)."""
    im = Image.new("RGB", (W, PLOT_H), (14, 16, 22))
    d = ImageDraw.Draw(im)
    pw = W // 4
    y_min, y_max = -1.35, 1.35

    def to_y(val, y0, y1):
        v = float(np.clip(val, y_min, y_max))
        return int(y1 - (v - y_min) / (y_max - y_min) * (y1 - y0))

    for e_i, (nm, colr) in enumerate(labels):
        x0 = e_i * pw + 8
        x1 = (e_i + 1) * pw - 8
        y0, y1 = 38, PLOT_H - 12
        d.rectangle([e_i * pw + 2, 2, (e_i + 1) * pw - 3, PLOT_H - 3], outline=(42, 48, 60), width=1)
        d.rectangle([x0, y0, x1, y1], fill=(20, 23, 31), outline=(55, 62, 78), width=1)

        d.text((x0, 5), f"{nm}", fill=colr, font=FS)
        d.text((x0, 22), f"{leg_name} Knee:", fill=(185, 192, 205), font=FT)
        d.text((x0 + 62, 22), "—True", fill=(80, 230, 120), font=FT)
        d.text((x0 + 104, 22), "—Sees", fill=(255, 165, 55), font=FT)
        tag_b = "■Drop" if fault == "comm_burst" else ("■Froz" if fault == "enc_freeze" else "■Fault")
        d.text((x0 + 150, 22), tag_b, fill=(220, 65, 65), font=FT)

        yz = to_y(0.0, y0, y1)
        d.line([(x0, yz), (x1, yz)], fill=(45, 52, 66), width=1)
        ox = int(x0 + (ONSET / SECONDS) * (x1 - x0))
        d.line([(ox, y0), (ox, y1)], fill=(235, 190, 55), width=2)

        h_e = hist[e_i]
        if len(h_e) >= 2:
            for k in range(len(h_e)):
                tk, _, _, is_bad, _ = h_e[k]
                if is_bad:
                    px = int(x0 + min(tk / SECONDS, 1.0) * (x1 - x0))
                    d.line([(px, y0 + 1), (px, y1 - 1)], fill=(95, 28, 34), width=2)
            pts_true, pts_sees = [], []
            for tk, qt, qs, _, _ in h_e:
                px = int(x0 + min(tk / SECONDS, 1.0) * (x1 - x0))
                pts_true.append((px, to_y(qt, y0, y1)))
                pts_sees.append((px, to_y(qs, y0, y1)))
            d.line(pts_true, fill=(80, 230, 120), width=2)
            d.line(pts_sees, fill=(255, 165, 55), width=2)

        if fell_at[e_i] is not None:
            st_txt, st_col = f"FELL@{fell_at[e_i]:.1f}s", (245, 75, 75)
        elif len(h_e) > 0 and h_e[-1][4]:
            st_txt, st_col = ("SHIELD+FiLM" if fault == "enc_freeze" else "SPD+FiLM"), (75, 215, 255)
        elif cur_t >= ONSET and len(h_e) > 0 and h_e[-1][3]:
            st_map = {"enc_freeze": "FROZEN!", "comm_burst": "DROPOUT!", "lock_2j": "LOCKED!",
                      "bias": "BIAS!", "delay_60": "DELAY!", "2leg_diag": "2-LEG!"}
            st_txt, st_col = st_map.get(fault, "FAULT!"), (255, 85, 85)
        else:
            st_txt, st_col = "OK", (110, 225, 130)
        d.text((x1 - 80, 6), st_txt, fill=st_col, font=FT)

        cx = int(x0 + min(cur_t / SECONDS, 1.0) * (x1 - x0))
        d.line([(cx, y0), (cx, y1)], fill=(235, 240, 248), width=1)
    return im


def load_actor_weights(model, ckpt_path, dev):
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    sd = ck["actor_state_dict"] if "actor_state_dict" in ck else ck["model_state_dict"]
    msd = model.state_dict()
    filt = {k.replace("actor.", ""): v for k, v in sd.items() if k.replace("actor.", "") in msd}
    model.load_state_dict(filt, strict=True)
    model.eval()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--fault", default="enc_freeze",
                   choices=["comm_burst", "enc_freeze", "lock_2j", "bias", "delay_60", "2leg_diag"])
    p.add_argument("--terrain", default="flat", choices=["flat", "rough"])
    p.add_argument("--mode", default="straight", choices=["straight", "lateral", "turn"])
    p.add_argument("--leg", type=int, default=2, help="0=FL, 1=FR, 2=RL, 3=RR")
    a = p.parse_args()

    run_nom = os.path.join(ROOT, "results", "e11", "runs", "blind_s0_nominals0")
    run_h7 = os.path.join(ROOT, "results", "e22c", "runs", "blind_s0_Hou7_FullCovs0")
    run_hn = os.path.join(ROOT, "results", "e24b", "runs", "healthnet_s0_HN_FullCovs0")
    run_ours = os.path.join(ROOT, "results", "e24a", "runs", "blind_s0_M2_2leg_eg2s0")

    env_cfg, agent_cfg = resolve_cfgs("blind", "flat", False)
    env_cfg.scene.num_envs = 4
    env_cfg.scene.env_spacing = 1.6
    env_cfg.fault_mode = "none"
    apply_run_cfg(env_cfg, run_ours)
    E.add_hou(env_cfg, os.path.join(run_h7, "hou_disc.pt"), n_tasks=7)
    env_cfg.curriculum.terrain_levels = None
    E.set_terrain(env_cfg, a.terrain, 12345)
    env_cfg.seed = 0
    env_cfg.commands.base_velocity.heading_command = False
    env_cfg.commands.base_velocity.rel_standing_envs = 0.0
    env_cfg.events.push_robot = None
    env_cfg.terminations.base_contact = None
    env_cfg.terminations.bad_orientation = None
    env_cfg.episode_length_s = SECONDS + 5.0
    env_cfg.sim.visualizer_cfgs = [NewtonGLVisualizerCfg(window_width=W, window_height=H, streaming_view=False,
                                                         enable_picking=False)]
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())

    out_dir = os.path.join(ROOT, "results", "e25_videos", "compare_4way")
    os.makedirs(out_dir, exist_ok=True)
    suf_m = "" if a.mode == "straight" else f"_{a.mode}"
    out_mp4 = os.path.join(out_dir, f"race_4robots_{a.fault}{suf_m}_{a.terrain}.mp4")

    with launch_simulation(env_cfg, {}):
        env = gym.make(task_id("blind", "flat"), cfg=env_cfg)
        env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
        u = env.unwrapped
        dev = u.device
        act, robot, viz = E._act(u), u.scene["robot"], u.sim.visualizers[0]
        cmd = u.command_manager.get_term("base_velocity")

        # 4 independent actors: Nominal(280), Hou7(280+7), HealthNet(280+12), Ours+FiLM(300 + 24-d Kp/Kd FiLM)
        dummy_280 = TensorDict({"policy": torch.zeros(1, 280, device=dev)}, batch_size=[1])
        dummy_h7 = TensorDict({"policy": torch.zeros(1, 280, device=dev),
                               "hou_status": torch.zeros(1, 7, device=dev)}, batch_size=[1])
        dummy_hn = TensorDict({"policy_h": torch.zeros(1, 292, device=dev)}, batch_size=[1])
        dummy_300 = TensorDict({"policy": torch.zeros(1, 300, device=dev)}, batch_size=[1])

        dist_cfg = agent_cfg.actor.distribution_cfg.to_dict() if hasattr(agent_cfg.actor.distribution_cfg, "to_dict") else None
        act_nom = MLPModel(dummy_280, {"actor": ["policy"]}, "actor", 12, hidden_dims=(128, 128, 128),
                           activation="elu", distribution_cfg=dist_cfg).to(dev)
        act_h7 = HouModel(dummy_h7, {"actor": ["policy", "hou_status"]}, "actor", 12, hidden_dims=(128, 128, 128),
                          activation="elu", distribution_cfg=dist_cfg).to(dev)
        act_hn = MLPModel(dummy_hn, {"actor": ["policy_h"]}, "actor", 12, hidden_dims=(128, 128, 128),
                          activation="elu", distribution_cfg=dist_cfg).to(dev)
        act_ours = MLPModel(dummy_300, {"actor": ["policy"]}, "actor", 12, hidden_dims=(128, 128, 128),
                            activation="elu", distribution_cfg=dist_cfg).to(dev)

        load_actor_weights(act_nom, latest_ckpt(run_nom), dev)
        load_actor_weights(act_h7, latest_ckpt(run_h7), dev)
        hn_ck = latest_ckpt(run_hn)
        hn_it = int(re.findall(r"model_(\d+)\.pt", hn_ck)[0])
        load_actor_weights(act_hn, hn_ck, dev)
        hnet = HealthNet(280).to(dev)
        hnet.load_state_dict(torch.load(os.path.join(run_hn, f"healthnet_{hn_it}.pt"), map_location=dev, weights_only=False))
        hnet.eval()
        load_actor_weights(act_ours, latest_ckpt(run_ours), dev)

        # Load Gemini E07b Pure Variable-Impedance FiLM for env 3 (Ours)
        gem_exp = os.path.abspath(os.path.join(ROOT, "..", "robot-intelligence-gemini", "experiments"))
        if gem_exp not in sys.path:
            sys.path.insert(0, gem_exp)
        import spd_twin as ST
        from imp_film_model import IMPFiLMModel
        from imp_film_observer import PhysicsSignatureObserver
        film_pt = os.path.abspath(os.path.join(ROOT, "..", "robot-intelligence-gemini", "results", "e07",
                                               "m2_pure_varimp_s0", "model_final.pt"))
        twin_ck = torch.load(os.path.join(run_ours, "twin.pt"), map_location=dev, weights_only=False)
        tw = ST.CATwin()
        tw.load_state_dict(twin_ck["state_dict"])
        thr = float(twin_ck["thr"])
        obs_phys = PhysicsSignatureObserver(4, dev, twin=tw, mu=twin_ck["mu"], sd=twin_ck["sd"],
                                            g_lo=thr, g_hi=thr * 1.8, ew_alpha=0.10, warmup_steps=25)
        sg_f, gs_f, fl_f = ST._mirror(u._leg_joints.to(dev), dev)
        flag_f = fl_f.view(1, 4, 1).expand(4, 4, 1)
        dummy_f = TensorDict({"policy": torch.zeros(1, 300, device=dev),
                              "z_phys": torch.zeros(1, 48, device=dev),
                              "g_anom": torch.zeros(1, 1, device=dev)}, batch_size=[1])
        act_film = IMPFiLMModel(dummy_f, {"actor": ["policy", "z_phys", "g_anom"]}, "actor", 24,
                                hidden_dims=(128, 128, 128), activation="elu", distribution_cfg=dist_cfg,
                                use_var_imp=True).to(dev)
        load_actor_weights(act_film, film_pt, dev)

        with torch.inference_mode():
            obs, _ = env.reset()
        obs_phys.reset(None)
        act.kp_scale.fill_(1.0)
        act.kd_scale.fill_(1.0)
        u._gphase[:] = 0.0
        st0 = robot.data.default_root_state.torch.clone()
        if a.mode in ("lateral", "turn"):
            st0[:, 0] = torch.tensor([-2.25, -0.75, 0.75, 2.25], device=dev)
            st0[:, 1] = 0.0
        else:
            st0[:, 0] = 0.0
            st0[:, 1] = torch.tensor([2.1, 0.7, -0.7, -2.1], device=dev)
        if a.terrain == "rough":
            st0[:, 2] += 0.08
        robot.write_root_pose_to_sim(st0[:, :7])
        robot.write_root_velocity_to_sim(torch.zeros(4, 6, device=dev))

        # Inject IDENTICAL fault into all 4 robots
        u._fault_gen.manual_seed(2026)
        fp = act.fp
        fp.ftype[:] = 0; act.f_bias[:] = 0; act.f_delay[:] = 0
        act.has_v2_sensor_fault = False
        if a.fault == "comm_burst":
            act.has_v2_sensor_fault = True
            act.comm_p_up[:, 0] = 0.20
            act.comm_p_down[:, 0] = (0.30 / 0.70) * 0.20
            for slot in range(3):
                j = int(u._leg_joints[a.leg, slot])
                fp.ftype[:, j] = E.F.COMM_BURST
                fp.onset[:, j] = ONSET
        elif a.fault == "enc_freeze":
            act.has_v2_sensor_fault = True
            for slot in (1, 2):
                j = int(u._leg_joints[a.leg, slot])
                fp.ftype[:, j] = E.F.ENC_FREEZE
                fp.onset[:, j] = ONSET
        elif a.fault == "lock_2j":
            for slot in (1, 2):
                j = int(u._leg_joints[a.leg, slot])
                fp.ftype[:, j] = E.F.LOCK
                fp.onset[:, j] = ONSET
        elif a.fault == "bias":
            for slot in (1, 2):
                j = int(u._leg_joints[a.leg, slot])
                fp.ftype[:, j] = E.F.BIAS
                act.f_bias[:, j] = 12.0
                fp.onset[:, j] = ONSET
        elif a.fault == "delay_60":
            for slot in (1, 2):
                j = int(u._leg_joints[a.leg, slot])
                fp.ftype[:, j] = E.F.DELAY
                act.f_delay[:, j] = 12
                fp.onset[:, j] = ONSET
        elif a.fault == "2leg_diag":
            for slot in (1, 2):
                j0 = int(u._leg_joints[0, slot])
                fp.ftype[:, j0] = E.F.WEAK; fp.k[:, j0] = 0.1; fp.onset[:, j0] = ONSET
                j3 = int(u._leg_joints[3, slot])
                fp.ftype[:, j3] = E.F.LOCK; fp.onset[:, j3] = ONSET

        def yaws():
            q = robot.data.root_quat_w.torch.cpu().numpy()
            qx, qy, qz, qw = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
            return np.arctan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz))

        n_steps = int(SECONDS / u.step_dt)
        fell_at = [None, None, None, None]
        along = [0.0, 0.0, 0.0, 0.0]
        cam_x, cam_y = 0.0, 0.0
        j_knee = int(u._leg_joints[3 if a.fault == "2leg_diag" else a.leg, 2])
        leg_name = "RR" if a.fault == "2leg_diag" else ["FL", "FR", "RL", "RR"][a.leg]
        hist = [[], [], [], []]
        labels = [("NOMINAL (No FT)", (235, 175, 70)),
                  ("HOU-7HEAD FullCov", (240, 85, 85)),
                  ("HEALTHNET FullCov", (195, 125, 255)),
                  ("OURS (M2+EG2+FiLM)", (75, 195, 255))]
        FB, FM, FS, FT = font(24), font(16), font(13), font(11)
        ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                               f"{W}x{TOT_H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "19", "-pix_fmt",
                               "yuv420p", out_mp4], stdin=subprocess.PIPE)

        for i in range(n_steps):
            yw = yaws()
            with torch.inference_mode():
                for e_i in range(4):
                    err = (0.0 - yw[e_i] + np.pi) % (2 * np.pi) - np.pi
                    if a.mode == "lateral":
                        cmd.vel_command_b[e_i] = torch.tensor([0.0, 0.5, float(np.clip(.5 * err, -1, 1))], device=dev)
                    elif a.mode == "turn":
                        cmd.vel_command_b[e_i] = torch.tensor([0.5, 0.0, 0.8], device=dev)
                    else:
                        cmd.vel_command_b[e_i] = torch.tensor([VX, 0.0, float(np.clip(.5 * err, -1, 1))], device=dev)
                # Keep SPD latch & ENC-GUARD active ONLY on env 3 (Ours+FiLM)!
                if getattr(u, "_det_latch", None) is not None:
                    u._det_latch[:3] = False
                act.enc_guard_mask[:3] = False
                p_all = obs["policy"]
                a0 = act_nom(TensorDict({"policy": p_all[0:1, :280]}, batch_size=[1]))
                a1 = act_h7(TensorDict({"policy": p_all[1:2, :280], "hou_status": obs["hou_status"][1:2]}, batch_size=[1]))
                h_hat = hnet(p_all[2:3, :280])
                a2 = act_hn(TensorDict({"policy_h": torch.cat([p_all[2:3, :280], h_hat], dim=-1)}, batch_size=[1]))
                a3 = act_ours(TensorDict({"policy": p_all[3:4, :300]}, batch_size=[1]))
                # Pure Variable-Impedance FiLM ONLY on env 3
                g3 = E.leg_fault_active(u)[3:4].any(dim=1, keepdim=True).float()
                f_out = act_film(TensorDict({"policy": p_all[3:4, :300], "z_phys": obs_phys.z_phys[3:4],
                                             "g_anom": g3}, batch_size=[1]))
                act.kp_scale[:3].fill_(1.0)
                act.kd_scale[:3].fill_(1.0)
                act.kp_scale[3:4].copy_(torch.exp(g3 * 0.50 * torch.tanh(f_out[:, 0:12])))
                act.kd_scale[3:4].copy_(torch.exp(g3 * 0.50 * torch.tanh(f_out[:, 12:24])))
                action = torch.cat([a0, a1, a2, a3], dim=0)
                for e_i in range(4):
                    if fell_at[e_i] is not None:
                        action[e_i] = 0.0
                obs, _, dones, _ = env.step(action)
                q_m = u._meas_q if (hasattr(u, "_meas_q") and u._meas_q is not None) else robot.data.joint_pos.torch
                qd_m = u._meas_qd if (hasattr(u, "_meas_qd") and u._meas_qd is not None) else robot.data.joint_vel.torch
                q0_m = robot.data.default_joint_pos.torch
                qdes_m = q0_m + 0.25 * action
                lj = u._leg_joints.to(dev)
                q_l = (q_m - q0_m)[:, lj] * sg_f
                obs_phys.step(q_l, torch.zeros_like(q_l), qd_m[:, lj] * sg_f, (qdes_m - q0_m)[:, lj] * sg_f,
                              robot.data.projected_gravity_b.torch.unsqueeze(1) * gs_f, flag_f)
                if a.fault == "comm_burst" and bool(act.comm_dropped.any()):
                    act.comm_dropped[:] = act.comm_dropped[3:4].expand_as(act.comm_dropped)

            t = (i + 1) * u.step_dt
            pos = robot.data.root_pos_w.torch.cpu().numpy()
            grav_z = robot.data.projected_gravity_b.torch[:, 2].cpu().numpy()
            cs = u.scene["contact_forces"]
            base_bid = cs.body_names.index("base")
            base_f = torch.linalg.norm(cs.data.net_forces_w.torch[:, base_bid, :], dim=-1).cpu().numpy()
            with torch.inference_mode():
                q_true_all = (robot.data.joint_pos.torch - robot.data.default_joint_pos.torch)[:, j_knee].cpu().numpy()
                q_sees_all = E.obs_joint_pos_rel_meas(u)[:, j_knee].cpu().numpy()
                lat_ours = bool(u._det_latch[3].any()) if getattr(u, "_det_latch", None) is not None else False
                eg_ours = bool(act.enc_guard_mask[3].any())
            for e_i in range(4):
                if fell_at[e_i] is None and (base_f[e_i] > 1.0 or grav_z[e_i] > -0.54):
                    fell_at[e_i] = t
                    with torch.inference_mode():
                        fp.ftype[e_i, :] = E.F.WEAK; fp.k[e_i, :] = 0.0; fp.onset[e_i, :] = 0.0
                if fell_at[e_i] is None:
                    if a.mode == "lateral":
                        along[e_i] = float(pos[e_i, 1])
                    elif a.mode == "turn":
                        along[e_i] += float(np.hypot(robot.data.root_lin_vel_b.torch[e_i, 0].item(),
                                                     robot.data.root_lin_vel_b.torch[e_i, 1].item())) * u.step_dt
                    else:
                        along[e_i] = float(pos[e_i, 0])
                is_bad = False
                if t >= ONSET and fell_at[e_i] is None:
                    is_bad = bool(act.comm_dropped[e_i, j_knee]) if a.fault == "comm_burst" else True
                sh = (eg_ours if a.fault == "enc_freeze" else lat_ours) if e_i == 3 else False
                hist[e_i].append((t, float(q_true_all[e_i]), float(q_sees_all[e_i]), is_bad, sh))

            if i % 2 == 0:
                if a.mode == "lateral":
                    alive_ys = [float(pos[e, 1]) for e in range(4) if fell_at[e] is None]
                    tgt_y = float(np.mean(alive_ys)) if alive_ys else float(np.mean(pos[:, 1]))
                    cam_y = 0.90 * cam_y + 0.10 * tgt_y if i > 0 else tgt_y
                    viz.set_camera_view(eye=(0.0, cam_y - 4.4, 3.05), target=(0.0, cam_y + 0.8, 0.25))
                elif a.mode == "turn":
                    mx, my = float(np.mean(pos[:, 0])), float(np.mean(pos[:, 1]))
                    cam_x = 0.90 * cam_x + 0.10 * mx if i > 0 else mx
                    cam_y = 0.90 * cam_y + 0.10 * my if i > 0 else my
                    viz.set_camera_view(eye=(cam_x, cam_y - 5.2, 4.1), target=(cam_x, cam_y + 0.4, 0.20))
                else:
                    alive_xs = [along[e] for e in range(4) if fell_at[e] is None]
                    tgt_x = float(np.mean(alive_xs)) if alive_xs else float(np.mean(along))
                    tgt_x = float(np.clip(0.75 * tgt_x + 0.25 * float(np.mean(along)), -1.0, 12.0))
                    cam_x = 0.90 * cam_x + 0.10 * tgt_x if i > 0 else tgt_x
                    viz.set_camera_view(eye=(cam_x - 3.2, -3.4, 3.0), target=(cam_x + 0.9, 0.0, 0.25))
                fr = viz.render_rgb_array()
                if fr is None:
                    continue
                arr = np.asarray(fr)[..., :3].astype(np.uint8).copy()
                if a.terrain == "flat":
                    rc, gc, bc = arr[..., 0].astype(np.int16), arr[..., 1].astype(np.int16), arr[..., 2].astype(np.int16)
                    gm = (bc - rc > 12) & (gc > 120)
                    gm[:int(H * 0.22), :] = False
                    arr[gm] = (arr[gm].astype(np.float32) * np.array([0.26, 0.31, 0.38])).astype(np.uint8)
                im = Image.fromarray(arr)
                d = ImageDraw.Draw(im)

                if a.terrain == "flat" and a.mode == "straight":
                    cx_i = int(np.floor(cam_x))
                    for gx in range(cx_i - 3, cx_i + 9):
                        p1 = project(viz, (gx, -2.9, 0.005), W, H)
                        p2 = project(viz, (gx, 2.9, 0.005), W, H)
                        if p1 and p2:
                            d.line([p1, p2], fill=(80, 95, 115), width=2 if gx % 2 == 0 else 1)
                    for ly in (-1.4, 0.0, 1.4):
                        p1 = project(viz, (cx_i - 3, ly, 0.005), W, H)
                        p2 = project(viz, (cx_i + 9, ly, 0.005), W, H)
                        if p1 and p2:
                            d.line([p1, p2], fill=(95, 110, 130), width=1)

                bp_all = robot.data.body_pos_w.torch.cpu().numpy()
                dropped_now = bool(act.comm_dropped[3, int(u._leg_joints[a.leg, 2])]) if a.fault == "comm_burst" else False
                for e_i, (nm, colr) in enumerate(labels):
                    pt = project(viz, (pos[e_i, 0], pos[e_i, 1], pos[e_i, 2] + 0.42), W, H)
                    if pt is not None:
                        px, py = int(pt[0]), int(pt[1])
                        st_s = f"FELL@{fell_at[e_i]:.1f}s" if fell_at[e_i] is not None else f"{along[e_i]:.1f}m"
                        txt = f"{nm} [{st_s}]"
                        d.rectangle([px - 95, py - 13, px + 115, py + 11], fill=(18, 20, 26), outline=colr, width=2)
                        d.text((px - 89, py - 9), txt, fill=colr, font=FS)
                    if t >= ONSET:
                        rc = (255, 55, 55) if (a.fault != "comm_burst" or dropped_now) else (0, 220, 220)
                        ring_legs = (0, 3) if a.fault == "2leg_diag" else (a.leg,)
                        for rleg in ring_legs:
                            for part in ("thigh", "calf"):
                                b = robot.body_names.index(f"{['FL','FR','RL','RR'][rleg]}_{part}")
                                jp = project(viz, bp_all[e_i, b], W, H)
                                if jp is not None:
                                    d.ellipse([jp[0] - 10, jp[1] - 10, jp[0] + 10, jp[1] + 10], outline=rc, width=3)

                d.rectangle([0, 0, W, 60], fill=(16, 18, 24))
                red = t >= ONSET
                bc_txt = (240, 75, 75) if red else (105, 220, 115)
                mode_s = {"straight": "STRAIGHT 1.0 m/s", "lateral": "LATERAL vy=0.5 m/s", "turn": "TURNING vx=0.5, wz=0.8"}[a.mode]
                d.text((16, 6), f"4-ROBOT FAIR RACE ({mode_s}): {a.fault.upper()} ({a.terrain} ground)", fill=bc_txt, font=FB)
                st_line = f"t = {t:.2f} s  |  FAULT ACTIVE (onset 2.0 s)  |  Left->Right: Nominal | Hou-7Head | HealthNet FullCov | Ours+FiLM" if red else \
                          f"t = {t:.2f} s  |  HEALTHY ({mode_s})  |  fault hits all 4 robots at t = 2.0 s"
                d.text((16, 36), st_line, fill=bc_txt, font=FS)
                plot_im = draw_telemetry_strip_4(hist, t, a.fault, leg_name, labels, fell_at, FS, FT)
                full = Image.new("RGB", (W, TOT_H))
                full.paste(im, (0, 0))
                full.paste(plot_im, (0, H))
                ff.stdin.write(full.tobytes())

        ff.stdin.close(); ff.wait()
        env.close()
    print(f"DONE: {out_mp4} | along={[round(x, 2) for x in along]} | fell_at={fell_at}", flush=True)


if __name__ == "__main__":
    main()
