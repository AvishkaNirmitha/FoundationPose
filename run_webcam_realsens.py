# Live FoundationPose inference using an Intel RealSense depth camera.
# Adapted from run_demo.py -- same registration/tracking logic, but frames
# come from a live RGB-D stream instead of a pre-recorded folder.
#
# Pipeline: click object -> SAM3 mask -> auto-rescale the (unit-scale) mesh to
# real metric size using the masked depth point cloud -> FoundationPose
# register() -> live track_one() loop. Press 'r' to re-select a (possibly
# different) object mid-session.
#
# Install the one extra dependency this needs:
#   uv pip install pyrealsense2
#
# Usage (one or more meshes -- when several are given you pick which one on
# each selection with number keys 1..N):
#   python run_webcam_realsens.py --mesh_file object_0.glb [object_1.glb ...]
#
# Controls:
#   Selection screen: click the object -> SAM3 previews a mask ->
#     ENTER/SPACE = accept,  1..N = choose which mesh applies,
#     'r' = re-click,  'q'/ESC = quit.
#   Live tracking:  'r' = re-select object,  'q'/ESC = quit.

from estimater import *   # brings in numpy(np), cv2, trimesh, dr, logging, o3d,
                           # FoundationPose, ScorePredictor, PoseRefinePredictor,
                           # draw_posed_3d_box, draw_xyz_axis, depth2xyzmap,
                           # toOpen3dCloud, set_logging_format, set_seed
import argparse
import pyrealsense2 as rs
import torch
from PIL import Image
from transformers import Sam3TrackerVideoModel, Sam3TrackerVideoProcessor


def normalize_mesh_material(mesh):
    """Flatten a loaded mesh to something FoundationPose's make_mesh_tensors()
    can consume. .glb files load as a Scene and/or with a PBRMaterial that has
    no `.image`, which crashes the renderer -- fix both here."""
    if isinstance(mesh, trimesh.Scene):
        mesh = mesh.dump(concatenate=True)

    if isinstance(mesh.visual, trimesh.visual.texture.TextureVisuals):
        mat = mesh.visual.material
        if not hasattr(mat, 'image') or mat.image is None:
            if getattr(mat, 'baseColorTexture', None) is not None and hasattr(mat, 'to_simple'):
                mesh.visual.material = mat.to_simple()  # carries texture into .image
                logging.info("Converted PBRMaterial -> SimpleMaterial (texture preserved)")
            else:
                base = getattr(mat, 'baseColorFactor', None)
                color = np.array([128, 128, 128], dtype=np.uint8) if base is None \
                    else (np.array(base[:3]) if np.max(base[:3]) > 1
                          else (np.array(base[:3]) * 255)).astype(np.uint8)
                mesh.visual = trimesh.visual.ColorVisuals(
                    mesh=mesh,
                    vertex_colors=np.tile(color.reshape(1, 3), (len(mesh.vertices), 1)))
                logging.info("Mesh has no texture image -- using flat vertex color")
    return mesh


def estimate_metric_scale(mask, depth, K, mesh, min_points=50):
    """Estimate the uniform scale factor that brings a unit/arbitrary-scale mesh
    to real metric size, by comparing the mesh's own bounding box to the
    real-world oriented bounding box of the masked depth point cloud.

    Returns (scale, real_extent) where real_extent is the OBB size in meters,
    or (None, None) if there aren't enough valid depth points to trust.
    """
    valid = mask & (depth > 0)
    if valid.sum() < min_points:
        return None, None

    xyz_map = depth2xyzmap(depth, K)
    pts = xyz_map[valid].reshape(-1, 3)

    pcd = toOpen3dCloud(pts)
    # Drop flying pixels / depth noise (common near mask edges).
    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
    if len(pcd.points) < min_points:
        return None, None

    try:
        obb = pcd.get_minimal_oriented_bounding_box()
        real_extent = np.asarray(obb.extent, dtype=float)      # meters, unordered axes
    except RuntimeError:
        # Near-planar / degenerate cloud (e.g. viewing one flat face) breaks the
        # convex-hull OBB. Fall back to the axis-aligned extent, which never fails.
        p = np.asarray(pcd.points)
        real_extent = p.max(axis=0) - p.min(axis=0)
    mesh_extent = np.asarray(mesh.extents, dtype=float)         # mesh units, unordered axes

    # Axes of the two boxes don't correspond directly, so match them by size:
    # sort both descending and take the mean per-axis ratio for a rigid,
    # uniform scale.
    r = np.sort(real_extent)[::-1]
    m = np.sort(mesh_extent)[::-1]
    good = m > 1e-9
    if not np.any(good):
        return None, None
    scale = float(np.mean(r[good] / m[good]))
    return scale, real_extent


def sam3_mask_from_click(processor, model, device, rgb, click_point):
    """Run SAM3 once on a single RGB frame and return a boolean (H, W) mask
    for the object under `click_point` = [x, y]."""
    session = processor.init_video_session(
        video=[Image.fromarray(rgb)],
        inference_device=device,
        processing_device="cpu",
        video_storage_device="cpu",
        dtype=torch.bfloat16,
    )
    processor.add_inputs_to_inference_session(
        inference_session=session,
        frame_idx=0,
        obj_ids=1,
        input_points=[[[click_point]]],
        input_labels=[[[1]]],
    )
    with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16):
        out = model(inference_session=session, frame_idx=0)
    masks = processor.post_process_masks(
        [out["pred_masks"]],
        original_sizes=[[rgb.shape[0], rgb.shape[1]]],
        binarize=True,
    )[0]
    m = masks[0].cpu().numpy().astype(bool)
    if m.ndim == 3:
        m = m[0]
    return m


def select_object(get_frame, sam_processor, sam_model, device, n_meshes):
    """Interactive selection: preview live feed, click object, run SAM3, let the
    user accept the mask and choose which mesh applies.

    Returns (mask, color, depth, mesh_index) or None if the user quit.
    """
    win = "Select object (click, ENTER to confirm)"
    cv2.namedWindow(win)
    clicked = [None]

    def _on_mouse(event, mx, my, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked[0] = [mx, my]

    cv2.setMouseCallback(win, _on_mouse)

    hint = "1-%d=mesh  ENTER=accept  r=re-click  q=quit" % n_meshes if n_meshes > 1 \
        else "ENTER=accept   r=re-click   q=quit"
    try:
        while True:
            # Live preview until the user clicks a point on the object.
            clicked[0] = None
            color_sel = depth_sel = None
            while clicked[0] is None:
                color_sel, depth_sel, _ = get_frame()
                disp = cv2.cvtColor(color_sel, cv2.COLOR_RGB2BGR)
                cv2.putText(disp, "Click on the object", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.imshow(win, disp)
                if (cv2.waitKey(1) & 0xFF) in (ord('q'), 27):
                    return None

            # Run SAM3 on this frozen frame and preview the mask.
            sam_mask = sam3_mask_from_click(sam_processor, sam_model, device,
                                            color_sel, clicked[0])
            base = cv2.cvtColor(color_sel, cv2.COLOR_RGB2BGR)
            ov = base.copy(); ov[sam_mask] = (0, 255, 0)
            disp = cv2.addWeighted(base, 0.6, ov, 0.4, 0)
            cv2.putText(disp, hint, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow(win, disp)

            mesh_index = 0
            while True:
                k = cv2.waitKey(0) & 0xFF
                if k in (13, 32):                     # ENTER / SPACE -> accept
                    return sam_mask, color_sel, depth_sel, mesh_index
                if k == ord('r'):                     # re-click
                    break
                if k in (ord('q'), 27):               # quit
                    return None
                if n_meshes > 1 and ord('1') <= k <= ord(str(min(n_meshes, 9))):
                    mesh_index = k - ord('1')
                    disp2 = disp.copy()
                    cv2.putText(disp2, f"mesh {mesh_index + 1} selected -- ENTER to confirm",
                                (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
                    cv2.imshow(win, disp2)
    finally:
        cv2.destroyWindow(win)


if __name__ == '__main__':
    code_dir = os.path.dirname(os.path.realpath(__file__))
    parser = argparse.ArgumentParser()
    parser.add_argument('--mesh_file', type=str, nargs='+', required=True,
                         help='One or more object meshes (.glb/.ply/.obj). With '
                              'several, pick which applies on each selection with keys 1..N.')
    parser.add_argument('--est_refine_iter', type=int, default=5,
                         help='Refinement iterations for the initial pose (register)')
    parser.add_argument('--track_refine_iter', type=int, default=2,
                         help='Refinement iterations per frame during live tracking')
    parser.add_argument('--no_auto_scale', action='store_true',
                         help='Skip depth-based metric rescaling (use the mesh as-is)')
    parser.add_argument('--debug', type=int, default=1)
    parser.add_argument('--debug_dir', type=str, default=f'{code_dir}/debug_webcam')
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--sam3_model', type=str, default='facebook/sam3',
                         help='HF id / path for the SAM3 tracker used to make selection masks')
    args = parser.parse_args()

    set_logging_format()
    set_seed(0)
    os.makedirs(args.debug_dir, exist_ok=True)

    # ---------- Load and sanity-check the raw (unit-scale) meshes ----------
    raw_meshes = []
    for mf in args.mesh_file:
        m = normalize_mesh_material(trimesh.load(mf))
        logging.info(f"Loaded {mf}: {len(m.vertices)} verts, extents(units)={np.round(m.extents,4).tolist()}")
        raw_meshes.append(m)

    # ---------- Set up FoundationPose (mesh gets set on first registration) ----------
    scorer = ScorePredictor()
    refiner = PoseRefinePredictor()
    glctx = dr.RasterizeCudaContext()
    est = None
    logging.info("FoundationPose predictors ready")

    # ---------- Set up RealSense ----------
    W, H, FPS = args.width, args.height, args.fps
    pipeline = rs.pipeline()
    rs_config = rs.config()
    rs_config.enable_stream(rs.stream.depth, W, H, rs.format.z16, FPS)
    rs_config.enable_stream(rs.stream.color, W, H, rs.format.bgr8, FPS)
    profile = pipeline.start(rs_config)

    align = rs.align(rs.stream.color)  # align depth to color frame
    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()  # meters/unit

    for _ in range(30):  # let auto-exposure settle
        pipeline.wait_for_frames()

    def get_frame():
        frames = pipeline.wait_for_frames()
        aligned = align.process(frames)
        depth_frame = aligned.get_depth_frame()
        color_frame = aligned.get_color_frame()
        depth = np.asanyarray(depth_frame.get_data()).astype(np.float32) * depth_scale  # meters
        color_bgr = np.asanyarray(color_frame.get_data())
        color = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
        return color, depth, color_frame

    # Grab first frame to read intrinsics (aligned depth uses color's intrinsics).
    _, _, color_frame0 = get_frame()
    intr = color_frame0.profile.as_video_stream_profile().intrinsics
    K = np.array([
        [intr.fx, 0, intr.ppx],
        [0, intr.fy, intr.ppy],
        [0, 0, 1],
    ])
    logging.info(f"Camera intrinsics K:\n{K}")

    # ---------- Load SAM3 (kept resident so re-selection stays responsive) ----------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    logging.info(f"Loading SAM3 tracker ({args.sam3_model}) on {device}...")
    sam_processor = Sam3TrackerVideoProcessor.from_pretrained(args.sam3_model)
    sam_model = Sam3TrackerVideoModel.from_pretrained(args.sam3_model).to(device, dtype=torch.bfloat16)
    logging.info("SAM3 loaded (kept in memory for mid-session re-selection)")

    print("\n>>> Click an object to segment + track it.  'r' re-selects, 'q' quits.\n")

    to_origin = bbox = None

    def register_new_object():
        """Run the full selection -> scale-correct -> register flow. Sets the
        module-level to_origin/bbox for visualization. Returns the frame-0 pose,
        or None if the user quit during selection."""
        global est, to_origin, bbox
        sel = select_object(get_frame, sam_processor, sam_model, device, len(raw_meshes))
        if sel is None:
            return None
        mask, color0, depth0, mesh_index = sel

        mask = mask & (depth0 > 0)
        if mask.sum() == 0:
            logging.warning("Empty mask after depth filtering -- object too close/far, "
                            "or click missed. Try again.")
            return register_new_object()

        # Fresh copy so re-selecting the same mesh always rescales from unit size.
        mesh = raw_meshes[mesh_index].copy()
        if not args.no_auto_scale:
            scale, real_extent = estimate_metric_scale(mask, depth0, K, mesh)
            if scale is None:
                logging.warning("Not enough valid depth to estimate scale -- using mesh as-is.")
            else:
                mesh.apply_scale(scale)
                logging.info(f"Auto-scaled mesh by {scale:.4f} -> extents(m)="
                             f"{np.round(mesh.extents,4).tolist()} "
                             f"(depth OBB={np.round(real_extent,4).tolist()})")

        to_origin, extents = trimesh.bounds.oriented_bounds(mesh)
        bbox = np.stack([-extents / 2, extents / 2], axis=0).reshape(2, 3)

        if est is None:
            est = FoundationPose(
                model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                scorer=scorer, refiner=refiner, debug_dir=args.debug_dir, debug=args.debug,
                glctx=glctx,
            )
        else:
            est.reset_object(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh)

        pose = est.register(K=K, rgb=color0, depth=depth0, ob_mask=mask,
                            iteration=args.est_refine_iter)
        logging.info("Registration done -- tracking. ('r' re-select, 'q' quit)")
        return pose

    # ---------- Main state machine: select -> track, 'r' to re-select ----------
    pose = register_new_object()
    if pose is None:
        pipeline.stop(); cv2.destroyAllWindows(); raise SystemExit

    try:
        frame_i = 0
        while True:
            color, depth, _ = get_frame()
            pose = est.track_one(rgb=color, depth=depth, K=K, iteration=args.track_refine_iter)

            # Emit the pose for downstream use (grasping etc.): translation in
            # meters (camera frame) + quaternion.
            t = pose[:3, 3]
            print(f"pose t(m)=[{t[0]:+.3f} {t[1]:+.3f} {t[2]:+.3f}]  "
                  f"R=\n{np.array2string(pose[:3,:3], precision=3, suppress_small=True)}",
                  flush=True)

            center_pose = pose @ np.linalg.inv(to_origin)
            vis = draw_posed_3d_box(K, img=color, ob_in_cam=center_pose, bbox=bbox)
            vis = draw_xyz_axis(color, ob_in_cam=center_pose, scale=0.1, K=K,
                                 thickness=3, transparency=0, is_input_rgb=True)
            cv2.putText(vis, "r=re-select  q=quit", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.imshow('FoundationPose Live (q to quit)', cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            if key == ord('r'):
                cv2.destroyWindow('FoundationPose Live (q to quit)')
                new_pose = register_new_object()
                if new_pose is None:
                    break
                pose = new_pose
                continue

            if args.debug >= 2:
                os.makedirs(f'{args.debug_dir}/track_vis', exist_ok=True)
                imageio.imwrite(f'{args.debug_dir}/track_vis/{frame_i:06d}.png', vis)
            frame_i += 1
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
